"""Universal conformal-test-martingale (CTM) invariant harness.

This is the *detector* for the martingale audit.  Rather than reading each class
and guessing, every public CTM is pushed through one shared table of invariants
that follow from the definition of a betting martingale (ALRW2 §8.1.2; Vovk 2020
§3): a process ``M`` with ``M_0 = 1`` and, for the exposed next-step betting
function ``b_n``,

    ``int_0^1 b_n(p) dp = 1``   and   ``M_n = M_{n-1} * b_{n-1}(p_n)``.

Everything below is either that identity or a consequence of it.

The invariant table
-------------------
U1  initial state: ``M == 1``, ``logM == 0``, ``log_martingale_values == [0.0]``, ``n == 0``
U2  ``0 < M < inf`` and ``logM`` finite on every step (no NaN/inf)
U3  bookkeeping sync: ``logM == log_martingale_values[-1]``, ``len == n+1``, ``M == exp(logM)``
U4  MULTIPLIER FAITHFULNESS: snapshot ``b = m.b_n`` *before* ``update(p)``; then
    ``M_n / M_{n-1} == b(p)``.  This ties the exposed API to the realised
    trajectory and fails loudly for any class whose ``_update_exposed_functions``
    is the inherited base no-op or is mis-scaled.
U5  fairness: ``int_0^1 b_n(p) dp == 1`` (checked at ``n = 0`` and after a prefix)
U6  ``b_n(p) >= 0`` on ``[0, 1]``
U7  protection = integral: ``B_n(0) == 0``, ``B_n(1) == 1``, ``B_n`` non-decreasing,
    ``B_n(p) == int_0^p b_n``
U8  ``B_n_inv`` round-trips: ``B_n_inv(B_n(p)) ~= p``
U17 cache purity: reading ``b_n``/``B_n`` twice is idempotent and does not move ``logM``
U18 exposed functions finite on the open interval ``(0, 1)``
U19 prefix stability: ``log_martingale_values[:k]`` is unchanged by continuing the stream

Numerics
--------
Integration uses the substitution ``p = exp(-u)`` so that

    ``int_0^a g(p) dp = int_{-log a}^{inf} g(exp(-u)) exp(-u) du``.

This is deliberate: naive ``quad`` over ``p`` mis-handles the ``p**(k-1)``
singularity at ``0`` that power/Legendre betting densities have, which produced
an earlier *false* audit verdict.  Tolerances are loose (the densities can be
spiky) and match the existing ``leancheck`` density tests.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from online_cp.betting import FixedStrategy
from online_cp.martingale import (
    CompositeJumper,
    CompositeLegendreJumper,
    IndependentTransitionProductLegendreJumper,
    MixtureMartingale,
    OptimisticFTRLBarrierLegendreMartingale,
    PluginMartingale,
    ProductLegendreJumper,
    SimpleJumper,
    SimpleLegendreJumper,
    SimpleMixtureMartingale,
    SleeperDrifter,
    SleeperStayer,
    VariationalLegendreJumper,
)

# --------------------------------------------------------------------------- #
# Known-failure ledger.                                                        #
#                                                                              #
# The harness is GREEN while the audit's open findings are listed here.  Each   #
# fix commit deletes exactly one entry, so this dict *is* the audit ledger: a   #
# new (class, invariant) failure that is not listed fails the suite loudly.     #
#                                                                              #
# Confirmed findings (2026-11 audit), each verified against the realised        #
# trajectory, not just the exposed API:                                         #
#   SimpleJumper_asym   U4  __init__ never exposes the n=0 bet; the uniform     #
#                          default is only correct for grids symmetric about 0, #
#                          so an asymmetric grid exposes b_n==1 while the       #
#                          realised first multiplier is (1 - J*mean(E)).         #
#   SimpleMixture       U5  b_n clips p at 1e-12 while B_n clips at 1e-300; the #
#                          density's heavy 1/(p log^2 p) tail means the clip    #
#                          discards B_n(1e-12) = 1/(12 ln 10) ~= 0.036 of the   #
#                          mass, so int b_n = 0.964 != 1.                       #
#   SleeperStayer       U4  exposed bet normalises over ACTIVE experts only,    #
#                          omitting the sleeping reserve that still contributes #
#                          a factor-1 bet to the realised multiplier.           #
#   SleeperDrifter      U4  same sleeping-reserve omission as SleeperStayer.    #
#   CompositeLegendre   U4  no _update_exposed_functions override at all, so it #
#                          inherits the base no-op: b_n == 1, B_n == identity.  #
#   MixtureMartingale   U4  exposed bet uses the FIXED weights sum(w_k b_k)     #
#                          instead of the capital-weighted sum(w_k M_k b_k) /   #
#                          sum(w_k M_k); it is a valid density but does not     #
#                          reproduce the realised mixture multiplier.           #
# --------------------------------------------------------------------------- #
EXPECTED_FAILURES: dict[str, set[str]] = {
    "SimpleJumper_asym": {"U4"},
    "SimpleMixtureMartingale": {"U5"},
    "SleeperStayer": {"U4"},
    "SleeperDrifter": {"U4"},
    "CompositeLegendreJumper": {"U4"},
    "MixtureMartingale": {"U4"},
}

# --------------------------------------------------------------------------- #
# Test p-value streams (all strictly inside (0, 1) so log(b) stays finite).    #
# --------------------------------------------------------------------------- #
SEQ_UNIFORM = [i / 41.0 for i in range(1, 41)]
SEQ_SMALL = [0.001, 0.005, 0.01, 0.02, 0.003, 0.008, 0.015, 0.002] * 5
SEQ_LARGE = [0.999, 0.99, 0.98, 0.95, 0.997, 0.992, 0.985, 0.998] * 5
SEQ_ALTERNATING = ([0.01, 0.99] * 20)
SEQ_MIXED = [j / 128.0 for j in range(1, 128, 3)]  # ascending, avoids p == 0

SEQUENCES: dict[str, list[float]] = {
    "uniform": SEQ_UNIFORM,
    "small": SEQ_SMALL,
    "large": SEQ_LARGE,
    "alternating": SEQ_ALTERNATING,
    "mixed": SEQ_MIXED,
}

# --------------------------------------------------------------------------- #
# Registry of public CTMs.  ``options`` tunes which invariants apply:          #
#   store_p_values_testable: U20-style neutrality check is meaningful          #
#   cheap_density: run the (slow) integral invariants U5/U7-integral           #
# --------------------------------------------------------------------------- #


def _mixture_of_jumpers():
    return MixtureMartingale([SimpleJumper(J=0.01), SimpleJumper(J=0.1)])


REGISTRY: dict[str, tuple[callable, dict]] = {
    "PluginMartingale_fixed": (
        lambda: PluginMartingale(betting_strategy=FixedStrategy(pdf=lambda x: 2 * (1 - x), check_integration=False)),
        {"cheap_density": True},
    ),
    "SimpleJumper": (lambda: SimpleJumper(J=0.1), {"cheap_density": True}),
    "SimpleJumper_asym": (
        lambda: SimpleJumper(J=0.1, E=[0.0, 0.25, 0.5, 0.75, 1.0]),
        {"cheap_density": True},
    ),
    "CompositeJumper": (lambda: CompositeJumper(J=[0.01, 0.1, 1.0]), {"cheap_density": False}),
    "SimpleMixtureMartingale": (lambda: SimpleMixtureMartingale(), {"cheap_density": True}),
    "SleeperStayer": (lambda: SleeperStayer(R=0.01, G=5), {"cheap_density": True}),
    "SleeperDrifter": (lambda: SleeperDrifter(R=0.01, G=5, M=3), {"cheap_density": False}),
    "SimpleLegendreJumper": (lambda: SimpleLegendreJumper(order=1, J=0.1), {"cheap_density": True}),
    "ProductLegendreJumper": (
        lambda: ProductLegendreJumper(orders=[1, 2], J=0.1),
        {"cheap_density": False},
    ),
    "ITPLJ": (
        lambda: IndependentTransitionProductLegendreJumper(orders=[1, 2], J=0.1),
        {"cheap_density": False},
    ),
    "VariationalLegendreJumper": (
        lambda: VariationalLegendreJumper(orders=[1, 2], J=0.1),
        {"cheap_density": False},
    ),
    "OptimisticFTRLBarrier": (
        lambda: OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2], eta=0.25),
        {"cheap_density": False},
    ),
    "CompositeLegendreJumper": (
        lambda: CompositeLegendreJumper(J=[0.01, 0.1, 1.0]),
        {"cheap_density": False},
    ),
    "MixtureMartingale": (_mixture_of_jumpers, {"cheap_density": False}),
}

# Classes whose exposed density is cheap enough to integrate exactly.
_CHEAP = {name for name, (_f, opt) in REGISTRY.items() if opt.get("cheap_density")}

# Tolerances (loose on purpose — spiky densities + quad).
_INT_TOL = 0.02
_MONO_TOL = 1e-6
_U4_RTOL = 1e-6
# A CDF built as a weighted sum of component CDFs hits B_n(1)=1 only up to
# float summation error (~1e-16), so the endpoint check is a tolerance, not an
# exact equality.  (Exact equality is a harness artifact, not a library bug.)
_ENDPOINT_TOL = 1e-9


# --------------------------------------------------------------------------- #
# Integration helper: int_0^a g(p) dp via p = exp(-u).                         #
# --------------------------------------------------------------------------- #
def _integral_0_to(fn, a: float) -> float:
    if a <= 0.0:
        return 0.0
    lo = 0.0 if a >= 1.0 else -math.log(a)

    def integrand(u):
        p = math.exp(-u)
        return float(fn(p)) * p

    val, _ = quad(integrand, lo, np.inf, limit=200)
    return val


_GRID = np.linspace(1e-3, 1.0 - 1e-3, 25)


# --------------------------------------------------------------------------- #
# The universal check.  Returns the set of violated invariant ids.             #
# --------------------------------------------------------------------------- #
def check_universal(factory, seq, *, cheap_density: bool = True, cheap_only: bool = False) -> set[str]:
    """Run the universal invariants over ``seq``; return the set violated.

    ``cheap_density`` gates the (slow) integral invariants U5 / U7-integral.
    ``cheap_only`` additionally skips every check that touches ``B_n`` or a
    quadrature (U5, U6, U7, U8, U18), leaving only the per-step invariants
    U1, U2, U3, U4, U17, U19.  That reduced set is what the ``leancheck`` layer
    runs over hundreds of generated streams (see ``test_ctm_cheap_invariants``).
    """
    failed: set[str] = set()
    m = factory()

    # ---- U1 initial state ------------------------------------------------- #
    if not (m.M == 1.0 and m.logM == 0.0 and m.log_martingale_values == [0.0] and m.n == 0):
        failed.add("U1")

    # ---- U17 cache purity at n = 0 ----------------------------------------- #
    logM_before = m.logM
    _ = m.b_n
    _ = m.b_n
    _ = m.B_n
    if m.logM != logM_before:
        failed.add("U17")

    # ---- U5 / U7 / U18 at n = 0 (before any update) ----------------------- #
    if cheap_density and not cheap_only:
        try:
            if abs(_integral_0_to(m.b_n, 1.0) - 1.0) > _INT_TOL:
                failed.add("U5")
        except Exception:
            failed.add("U5")
    if not cheap_only:
        try:
            if abs(m.B_n(0.0)) > _ENDPOINT_TOL or abs(m.B_n(1.0) - 1.0) > _ENDPOINT_TOL:
                failed.add("U7")
        except Exception:
            failed.add("U7")
        try:
            if not all(np.isfinite(m.b_n(float(x))) for x in _GRID):
                failed.add("U18")
        except Exception:
            failed.add("U18")

    # ---- stream invariants ------------------------------------------------ #
    prefix_snapshot: list[float] = []
    for i, p in enumerate(seq):
        b_snapshot = m.b_n  # triggers lazy recompute for THIS step's bet
        logM_prev = m.logM
        m.update(float(p))

        # U2 positivity / finiteness
        if not (np.isfinite(m.logM) and m.M > 0 and np.isfinite(m.M)):
            failed.add("U2")
            break  # further steps are meaningless once the process is corrupt

        # U3 bookkeeping sync
        if not (
            np.isclose(m.logM, m.log_martingale_values[-1], atol=1e-12)
            and len(m.log_martingale_values) == m.n + 1
            and np.isclose(m.M, math.exp(m.logM), rtol=1e-9)
        ):
            failed.add("U3")

        # U4 multiplier faithfulness
        try:
            realised = math.exp(m.logM - logM_prev)
            exposed = float(b_snapshot(float(p)))
            if exposed < 0.0:
                failed.add("U6")  # cheap non-negativity, reused from the U4 snapshot
            if exposed <= 0.0:
                if realised > 1e-9:
                    failed.add("U4")
            elif not math.isclose(realised, exposed, rel_tol=_U4_RTOL, abs_tol=1e-12):
                failed.add("U4")
        except Exception:
            failed.add("U4")

        # U19 prefix stability (snapshot at the halfway point)
        if i == len(seq) // 2:
            prefix_snapshot = list(m.log_martingale_values)
        elif prefix_snapshot and i > len(seq) // 2:
            if list(m.log_martingale_values[: len(prefix_snapshot)]) != prefix_snapshot:
                failed.add("U19")

    # ---- U5 / U6 / U7 / U8 after the prefix (quadrature / B_n heavy) ------ #
    if "U2" not in failed and not cheap_only:
        if cheap_density:
            try:
                if abs(_integral_0_to(m.b_n, 1.0) - 1.0) > _INT_TOL:
                    failed.add("U5")
            except Exception:
                failed.add("U5")

        try:
            if not all(float(m.b_n(float(x))) >= -1e-9 for x in _GRID):
                failed.add("U6")
        except Exception:
            failed.add("U6")

        try:
            bvals = [float(m.B_n(float(x))) for x in _GRID]
            if abs(m.B_n(0.0)) > _ENDPOINT_TOL or abs(m.B_n(1.0) - 1.0) > _ENDPOINT_TOL:
                failed.add("U7")
            elif any(bvals[j + 1] < bvals[j] - _MONO_TOL for j in range(len(bvals) - 1)):
                failed.add("U7")
            elif cheap_density:
                for x in (0.05, 0.25, 0.5, 0.9):
                    if abs(float(m.B_n(x)) - _integral_0_to(m.b_n, x)) > _INT_TOL:
                        failed.add("U7")
                        break
        except Exception:
            failed.add("U7")

        try:
            for x in (0.1, 0.5, 0.9):
                back = float(m.B_n_inv(float(m.B_n(x))))
                if not math.isclose(back, x, abs_tol=0.05):
                    failed.add("U8")
                    break
        except Exception:
            failed.add("U8")

    return failed


# --------------------------------------------------------------------------- #
# Parametrised driver.                                                         #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("seq_name", list(SEQUENCES))
@pytest.mark.parametrize("cls_name", list(REGISTRY))
def test_universal_invariants(cls_name, seq_name):
    factory, opt = REGISTRY[cls_name]
    seq = SEQUENCES[seq_name]
    failed = check_universal(factory, seq, cheap_density=opt.get("cheap_density", True))
    allowed = EXPECTED_FAILURES.get(cls_name, set())
    unexpected = failed - allowed
    assert not unexpected, (
        f"{cls_name} on {seq_name!r}: unexpected invariant violations "
        f"{sorted(unexpected)} (allowed={sorted(allowed)}, all_failed={sorted(failed)})"
    )


# --------------------------------------------------------------------------- #
# U20: store_p_values=False must not change the trajectory.                    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls_name", list(REGISTRY))
def test_store_p_values_neutrality(cls_name):
    factory, _opt = REGISTRY[cls_name]
    seq = SEQ_UNIFORM
    a = factory()
    a_seq = [a.logM]
    for p in seq:
        a.update(float(p))
        a_seq.append(a.logM)
        assert a.p_n == pytest.approx(float(p))

    b = factory()
    # Rebuild with store_p_values=False where the constructor supports it.
    b = _rebuild_no_store(factory)
    if b is None:
        pytest.skip(f"{cls_name} does not expose store_p_values cleanly")
    b_seq = [b.logM]
    for p in seq:
        b.update(float(p))
        b_seq.append(b.logM)
        assert b.p_n == pytest.approx(float(p))
        assert len(b.p_values) == 0

    assert np.allclose(a_seq, b_seq, rtol=1e-12, atol=1e-12), f"{cls_name}: store flag changed trajectory"


def _rebuild_no_store(factory):
    """Best-effort rebuild of ``factory()`` with ``store_p_values=False``."""
    # The registry factories are lambdas with no args; reconstruct by calling
    # the underlying class with store_p_values=False is not generic, so we
    # instead flip the flag on a fresh instance where the attribute exists.
    m = factory()
    if hasattr(m, "store_p_values"):
        m.store_p_values = False
        m.p_values = []
        return m
    return None


# --------------------------------------------------------------------------- #
# U12 / U13: mixture & composite closure — the composite capital must equal    #
# the (weighted) mean of the component capitals, step for step.                #
# --------------------------------------------------------------------------- #
def test_mixture_capital_closure():
    comps = [SimpleJumper(J=0.01), SimpleJumper(J=0.1), SimpleJumper(J=1.0)]
    weights = [0.2, 0.3, 0.5]
    mix = MixtureMartingale(list(comps), weights=weights)
    for p in SEQ_MIXED:
        # The mixture drives the shared component instances, so their capitals
        # advance for free; no explicit per-component update is needed here.
        mix.update(float(p))
        expected = sum(w * c.M for w, c in zip(weights, comps))
        assert mix.M == pytest.approx(expected, rel=1e-9)


def test_composite_jumper_capital_closure():
    cj = CompositeJumper(J=[0.01, 0.1, 1.0])
    for p in SEQ_MIXED:
        cj.update(float(p))
        expected = float(np.mean([j.M for j in cj.Jumpers.values()]))
        assert cj.M == pytest.approx(expected, rel=1e-9)


def test_composite_legendre_capital_closure():
    clj = CompositeLegendreJumper(J=[0.01, 0.1, 1.0])
    for p in SEQ_MIXED:
        clj.update(float(p))
        expected = float(np.mean([j.M for j in clj._jumpers]))
        assert clj.M == pytest.approx(expected, rel=1e-9)
