"""Pickle round-trip tests for conformal test martingales.

The base class caches the exposed betting/protection functions
(``b_n``, ``B_n``, ``B_n_inv``) as closures built by
``_update_exposed_functions``.  Those closures are unpicklable, so
``ConformalTestMartingale`` now implements ``__getstate__`` /
``__setstate__`` which drop the caches and mark them stale.  These tests
pin that contract:

1. A martingale can be pickled *immediately after* ``update()`` without
   ever touching ``b_n``/``B_n`` (the caches may hold live closures).
2. The round-tripped object has the exact same ``logM`` and continues the
   trajectory bit-identically to an untouched twin.
3. After unpickling, ``b_n``/``B_n`` are rebuilt lazily and agree with the
   twin's exposed functions.
"""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

from online_cp.martingale import (
    CompositeLegendreJumper,
    OptimisticFTRLBarrierLegendreMartingale,
    ProductLegendreJumper,
    SimpleLegendreJumper,
    VariationalLegendreJumper,
)


def _p_values(n: int = 25, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, n)


def _make_models():
    """Fresh (untrained) martingales covering every Legendre family."""
    return {
        "slj": lambda: SimpleLegendreJumper(order=2, J=0.1),
        "plj": lambda: ProductLegendreJumper(orders=[1, 2], J=0.1),
        "vlj": lambda: VariationalLegendreJumper(orders=[1, 2, 3], J=0.1),
        "oftrl": lambda: OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3]),
        "composite": lambda: CompositeLegendreJumper(
            base_class=VariationalLegendreJumper, J=[0.01, 0.1], orders=[1, 2, 3]
        ),
    }


CONSTRUCTORS = _make_models()
IDS = sorted(CONSTRUCTORS)


@pytest.mark.parametrize("name", IDS)
def test_pickle_after_update_without_touching_exposed_functions(name):
    """Pickle right after update() — caches may hold live closures."""
    factory = CONSTRUCTORS[name]
    p_values = _p_values()

    model = factory()
    for p in p_values:
        model.update(float(p))

    # No access to b_n/B_n here: the caches still hold the closures built by
    # the last _update_exposed_functions call (or the __init__ defaults).
    restored = pickle.loads(pickle.dumps(model))

    assert restored.logM == model.logM
    assert restored.n == model.n
    assert restored.log_martingale_values == model.log_martingale_values


@pytest.mark.parametrize("name", IDS)
def test_unpickled_trajectory_continues_bit_identically(name):
    """The restored object must continue the trajectory exactly."""
    factory = CONSTRUCTORS[name]
    p_values = _p_values()
    future = _p_values(20, seed=99)

    model = factory()
    for p in p_values:
        model.update(float(p))
    restored = pickle.loads(pickle.dumps(model))

    twin = factory()
    for p in p_values:
        twin.update(float(p))

    for p in future:
        restored.update(float(p))
        twin.update(float(p))
        assert restored.logM == twin.logM

    assert restored.log_martingale_values == twin.log_martingale_values


@pytest.mark.parametrize("name", IDS)
def test_unpickled_exposed_functions_rebuilt(name):
    """After unpickling, b_n/B_n are stale and rebuild to match the twin."""
    factory = CONSTRUCTORS[name]
    p_values = _p_values()

    model = factory()
    for p in p_values:
        model.update(float(p))
    restored = pickle.loads(pickle.dumps(model))

    grid = np.linspace(0.0, 1.0, 21)
    # The exposed functions are scalar callables in these models, so compare
    # pointwise rather than passing the whole array in one call.
    for u in grid:
        assert restored.b_n(float(u)) == pytest.approx(model.b_n(float(u)), rel=1e-12, abs=1e-12)
        assert restored.B_n(float(u)) == pytest.approx(model.B_n(float(u)), rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("name", IDS)
def test_deepcopy_after_update(name):
    """copy.deepcopy must work too (it honours __getstate__/__setstate__)."""
    factory = CONSTRUCTORS[name]
    p_values = _p_values()

    model = factory()
    for p in p_values:
        model.update(float(p))

    clone = copy.deepcopy(model)
    assert clone.logM == model.logM

    for p in _p_values(10, seed=42):
        clone.update(float(p))
        model.update(float(p))
        assert clone.logM == model.logM


def test_pickle_vlj_while_caches_are_live():
    """Explicit regression for the original defect.

    Before __getstate__ existed, pickling a VLJ whose b_n cache had been
    materialised (i.e. after touching b_n) raised PicklingError because the
    cached closure captured local solver state.
    """
    m = VariationalLegendreJumper(orders=[1, 2, 3], J=0.1)
    for p in _p_values(10):
        m.update(float(p))
    _ = m.b_n  # materialise the unpicklable closure cache
    restored = pickle.loads(pickle.dumps(m))
    assert restored.logM == m.logM
    # The restored cache is stale; touching it must rebuild, not reuse.
    assert restored._b_n_stale is True
