"""LeanCheck layer for the universal CTM invariants.

The deterministic harness (``test_martingale_invariants.py``) checks the
*integral* invariants U5 / U7 with quadrature over a handful of fixed streams.
This module adds the *enumerative* layer: ``leancheck`` generates hundreds of
short p-value streams and we run only the cheap per-step invariants

    U1, U2, U3, U4, U6, U17, U19

via ``check_universal(..., cheap_only=True)``, which skips every quadrature and
every ``B_n`` call so each generated stream costs a single ``O(n)`` pass.

Why a separate module: ``leancheck`` reads a property's *runtime* annotations to
pick generators, so this file must NOT use ``from __future__ import
annotations`` (which would turn ``list[PValue]`` into a string).  The harness
does use that future import, hence the split.

The same ``EXPECTED_FAILURES`` ledger applies.  The cheap layer can only surface
the U4-class findings; ``SimpleMixtureMartingale``'s U5 (integral) finding is
never produced in cheap mode, so it passes here and stays covered by the
deterministic harness.  ``leancheck``'s strength is the *minimal* counter-
example, so the U4 exposure bugs (which fire on the very first ``update``) are
found on one- or two-element streams.
"""

import leancheck
import pytest

from tests.test_martingale_invariants import EXPECTED_FAILURES, REGISTRY, check_universal

# Reuse the exact PValue domain type and budgets from the enumerative suite so
# the two layers agree on what a "p-value" is and how hard to push.
from tests.test_properties import _TESTS_MED, PValue

# Bound the generated stream length: the exposure bugs fire immediately, and the
# heavy Legendre classes run a per-step optimiser, so long streams only add cost.
_MAX_STREAM = 20


def _make_prop(cls_name):
    """Build a ``leancheck`` property that runs the cheap invariants on ``cls_name``."""

    def prop(pvs: list[PValue]) -> bool:
        leancheck.precondition(1 <= len(pvs) <= _MAX_STREAM)
        factory, _opt = REGISTRY[cls_name]
        failed = check_universal(factory, [float(p) for p in pvs], cheap_only=True)
        allowed = EXPECTED_FAILURES.get(cls_name, set())
        return not (failed - allowed)

    prop.__name__ = f"prop_ctm_cheap_{cls_name}"
    return prop


@pytest.mark.parametrize("cls_name", list(REGISTRY))
def test_ctm_cheap_invariants_leancheck(cls_name):
    prop = _make_prop(cls_name)
    assert leancheck.check(prop, max_tests=_TESTS_MED, silent=True)
