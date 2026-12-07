"""Layer 1 adversarial: LeanCheck falsification on degenerate inputs.

Each property *should* hold as a mathematical invariant.  The test is written
BEFORE the corresponding library fix so that LeanCheck can produce a minimal
counterexample.  After each fix the property turns green and becomes a
permanent regression guard.

Attacks implemented here
------------------------
A1  KNN regressor order-invariance on tie-rich data
    ``np.argpartition`` is documented as unstable on ties; with equidistant
    training points at the k-boundary, different insertion orders yield
    different neighbour selections and thus different prediction intervals.
    Fix: use ``np.lexsort((y, distances))`` as a canonical tie-break.

A4  CPD quantile lower-bound with duplicate training rows
    ``RidgePredictiveDistributionFunction._compute_quantile`` assumes that
    all interior C values are distinct ("from A*y+B formula").  Duplicate
    training rows produce tied C values; the closed-form formula then returns
    a quantile Q where Pi(Q, tau) < p, violating the quantile lower-bound.
    Fix: check the actual ``_cdf_bounds(C[j_at])`` before accepting j_at.

A5  ``VennPrediction.binary`` entries in [0, 1]
    No bounds check on p0, p1; ``binary(-0.5, 0.5)`` silently produces
    probability entries outside [0, 1].
    Fix: raise ``ValueError`` when p0 or p1 is outside [0, 1].

A6  ``log_loss_point`` output in [0, 1]
    No bounds check on p0, p1; ``log_loss_point(-0.5, -0.5) == -0.5``.
    Fix: raise ``ValueError`` when p0 or p1 is outside [0, 1].

A7  ``CrispCRPS`` energy-form identity on degenerate (tied/duplicate) CPDs
    ``CrispCRPS`` evaluates the crisp empirical CDF with a vectorised
    ``searchsorted``.  The identity  ``score == (1/n) * sum_i |C_i - y|
    - (1/n^2) * sum_i (2*i - 1 - n) * C_(i)``  (the closed-form CRPS of the
    crisp CDF) must hold for any CPD, including the degenerate
    tied-critical-point regime produced by duplicate training rows.

NOTE: do *not* add ``from __future__ import annotations`` — leancheck reads
``__annotations__`` and needs real type objects, not PEP-563 strings.
"""

import leancheck
import numpy as np

from online_cp import (
    ConformalLogisticRegression,
    ConformalNearestNeighboursRegressor,
    ConformalRidgeRegressor,
    CrispCRPS,
    MondrianTreePredictionMachine,
    OptimisticFTRLBarrierLegendreMartingale,
    RidgePredictionMachine,
    SimpleLegendreJumper,
    StandardScaler,
    VariationalLegendreJumper,
    VennPrediction,
)
from online_cp.venn import log_loss_point

_TESTS_SLOW = 360  # model-fitting or full streaming-pipeline properties
_TESTS_MED = 720  # sequence-loop / matrix-decomposition properties
_TESTS_FAST = 3600  # pure-arithmetic / data-structure properties


class UnitProb(float):
    """Probability or tau value in [0.0, 1.0]."""


class PValue(float):
    """P-value in the open interval (0, 1)."""


leancheck.Enumerator.register_choices(UnitProb, [i / 100.0 for i in range(101)])
leancheck.Enumerator.register_choices(PValue, [(i + 1) / 100.0 for i in range(99)])


def _perm_from_keys(keys: list[int], n: int) -> list[int]:
    """Map any ``list[int]`` to a permutation of ``range(n)`` via stable argsort."""
    pad = [keys[i] if i < len(keys) else 0 for i in range(n)]
    return [int(j) for j in np.argsort(np.array(pad), kind="stable")]


# ======================================================================= #
# A1 – KNN regressor order-invariance on tie-rich data                    #
#                                                                          #
# Dataset: 8 training points.  The first 4 are equidistant from the query #
# at d=1.0 and carry *distinct* y-values (0, 25, 50, 75).  The last 4 are #
# far away (d=10) and carry the same y-value so they cannot contribute to  #
# tie ambiguity.  With k=2 and epsilon=0.25 (needs ≥ 8 points), the two   #
# nearest neighbours for the test query are always drawn from the 4 tied   #
# equidistant points – but which two depends on argpartition tie-breaking. #
# ======================================================================= #

_TIE_N = 8
_TIE_X = np.array(
    [
        [1.0, 0.0],  # 0 – d=1.0 from origin, y=0
        [-1.0, 0.0],  # 1 – d=1.0 from origin, y=25
        [0.0, 1.0],  # 2 – d=1.0 from origin, y=50
        [0.0, -1.0],  # 3 – d=1.0 from origin, y=75
        [10.0, 0.0],  # 4 – far, y=37.5
        [-10.0, 0.0],  # 5 – far, y=37.5
        [0.0, 10.0],  # 6 – far, y=37.5
        [0.0, -10.0],  # 7 – far, y=37.5
    ],
    dtype=float,
)
_TIE_Y = np.array([0.0, 25.0, 50.0, 75.0, 37.5, 37.5, 37.5, 37.5])
_TIE_XQ = np.array([0.0, 0.0])
_TIE_K = 2
_TIE_EPS = 0.25  # needs ceil(2/0.25)=8 ≤ n_aug=9; n_aug=9 ≥ 2/0.25=8 ✓


def _fit_knn_reg_in_order(order: list[int]) -> ConformalNearestNeighboursRegressor:
    m = ConformalNearestNeighboursRegressor(k=_TIE_K, rnd_state=0)
    for i in order:
        m.learn_one(_TIE_X[i], float(_TIE_Y[i]))
    return m


def prop_knn_regressor_tie_order_invariant(keys: list[int]) -> bool:
    """Prediction interval must be identical regardless of insertion order.

    Different insertion orders produce permuted distance arrays; on tie-rich
    data ``np.argpartition`` selects different tied neighbours → different
    predictions → property falsifies BEFORE the lexsort fix.
    """
    ref = _fit_knn_reg_in_order(list(range(_TIE_N)))
    out = _fit_knn_reg_in_order(_perm_from_keys(keys, _TIE_N))
    iv_ref = ref.predict(_TIE_XQ, epsilon=_TIE_EPS, bounds="both")
    iv_out = out.predict(_TIE_XQ, epsilon=_TIE_EPS, bounds="both")
    return bool(np.isclose(iv_ref.lower, iv_out.lower) and np.isclose(iv_ref.upper, iv_out.upper))


def test_knn_regressor_tie_order_invariant():
    assert leancheck.check(prop_knn_regressor_tie_order_invariant, max_tests=_TESTS_SLOW, silent=True)


# ======================================================================= #
# A4 – CPD quantile lower-bound with duplicate training rows               #
#                                                                          #
# 4 identical training rows cause ``predict_cpd`` to produce              #
# C = [-inf, v, v, v, v, +inf] (all interior C values equal).             #
# The Ridge closed-form ``_compute_quantile`` assumes distinct C; it then  #
# may return Q where Pi(Q, tau) < p.                                       #
# ======================================================================= #

_CPD_N_DUPS = 4
_CPD_X_DUP = np.tile(np.array([[1.0, 0.0]]), (_CPD_N_DUPS, 1))
_CPD_Y_DUP = np.ones(_CPD_N_DUPS)
_CPD_XQ = np.array([0.5, 0.0])


def prop_cpd_quantile_lower_bound_with_dups(p: PValue, tau: UnitProb) -> bool:
    """F(Q(p, tau), tau) ≥ p must hold even when C has tied values.

    Before the _compute_quantile fix: with C=[-inf,v,v,v,v,+inf] and
    p=0.6, tau=0.5 the formula returns Q=v but Pi(v,0.5)=0.5 < 0.6.

    Degenerate tails (Q = ±inf) are skipped via precondition, matching P18.
    """
    m = RidgePredictionMachine(a=1.0, warnings=False)
    m.learn_initial_training_set(_CPD_X_DUP, _CPD_Y_DUP)
    cpd = m.predict_cpd(_CPD_XQ)
    Q = cpd.quantile(float(p), float(tau))
    leancheck.precondition(np.isfinite(Q))
    pi = cpd(Q, float(tau))
    return bool(pi >= float(p) - 1e-9)


def test_cpd_quantile_lower_bound_with_dups():
    assert leancheck.check(prop_cpd_quantile_lower_bound_with_dups, max_tests=_TESTS_MED, silent=True)


# ======================================================================= #
# A7 – CrispCRPS energy-form identity on degenerate (tied/duplicate) CPDs  #
#                                                                          #
# CrispCRPS evaluates the crisp empirical CDF Q_crisp(t) = (1/n) sum_i     #
# 1{C_i <= t} with a vectorised searchsorted.  The closed-form CRPS of a    #
# step CDF is the energy/identity                                          #
#     score == (1/n) * sum_i |C_i - y| - (1/n^2) * sum_i (2*i - 1 - n)*C_(i)#
# where C_(i) are the order statistics.  This must hold for ANY CPD,        #
# including degenerate ones with tied C values (duplicate training rows ->  #
# all interior C equal) and y coinciding with a critical point.  A          #
# regression that mis-handles ties in the searchsorted level selection      #
# would break this identity.                                                #
# ======================================================================= #


def _crisp_energy_reference(cpd, y) -> float:
    """Reference CRPS of the crisp empirical CDF via the closed form.

    CRPS(Q_crisp, y) = (1/n) * sum_i |C_i - y|
                      - (1/n^2) * sum_i (2*i - 1 - n) * C_(i),
    where C_(1) <= ... <= C_(n) are the order statistics of the finite
    critical points (ties allowed).
    """
    C = np.sort(cpd.Y[np.isfinite(cpd.Y)])
    n = len(C)
    if n < 1:
        return 0.0
    term1 = np.mean(np.abs(C - y))
    idx = np.arange(1, n + 1)
    term2 = np.sum((2 * idx - 1 - n) * C) / (n * n)
    return float(term1 - term2)


def _ridge_cpd_with_dups(rng_seed: int, n_dups: int):
    """Build a Ridge CPD from duplicated training rows (tied C values)."""
    X = np.tile(np.array([[1.0, 0.0]]), (n_dups, 1))
    Y = np.ones(n_dups)
    # perturb the test point deterministically from the seed so the outcome
    # varies across enumerated cases
    xq = np.array([0.5 + (rng_seed % 7) * 0.1, 0.0])
    y_true = float(1.0 + (rng_seed % 5) * 0.3)
    m = RidgePredictionMachine(a=1.0, warnings=False)
    m.learn_initial_training_set(X, Y)
    cpd = m.predict_cpd(xq)
    return cpd, y_true


def prop_crisp_crps_energy_identity_dups(seed: int, n_dups: int) -> bool:
    """CrispCRPS == closed-form energy/CRPS identity for tied CPDs.

    Also asserts the score is finite and non-negative.  n_dups is capped to a
    small range via abs-mod so the enumerated cases stay cheap; the tied-C
    regime is the degenerate corner the identity must survive.
    """
    n_dups = 2 + abs(seed) % 6  # 2..7 duplicate rows
    cpd, y = _ridge_cpd_with_dups(seed, n_dups)
    score = CrispCRPS()._score(y, cpd=cpd)
    if not (np.isfinite(score) and score >= 0.0):
        return False
    # independent closed-form reference (energy identity)
    ref = _crisp_energy_reference(cpd, y)
    return bool(np.isclose(score, ref, rtol=1e-9, atol=1e-12))


def test_crisp_crps_energy_identity_dups():
    assert leancheck.check(prop_crisp_crps_energy_identity_dups, max_tests=_TESTS_MED, silent=True)


# ======================================================================= #
# A5 – VennPrediction.binary: probability matrix entries in [0, 1]         #
#                                                                          #
# ``binary(p0, p1)`` builds [[1-p0, p0], [1-p1, p1]].  Without a bounds   #
# check, out-of-range p0 / p1 produce entries < 0 or > 1.                 #
# After fix: ValueError is raised for out-of-range inputs, which the       #
# property treats as "correctly rejected" (returns True).                  #
# ======================================================================= #

_P_VALS = [-0.5, 0.0, 0.1, 0.5, 0.9, 1.0, 1.5]  # includes out-of-range


def _pv(k: int) -> float:
    return _P_VALS[abs(k) % len(_P_VALS)]


def prop_venn_binary_entries_in_unit_interval(k0: int, k1: int) -> bool:
    """Probability matrix entries must lie in [0, 1] or a ValueError must be raised.

    Before fix: ``VennPrediction.binary(-0.5, 0.5)`` silently returns an
    entry of -0.5 → property falsifies.
    After fix: ValueError raised for out-of-range inputs → True.
    """
    p0, p1 = _pv(k0), _pv(k1)
    try:
        vp = VennPrediction.binary(p0, p1)
    except (ValueError, TypeError):
        return True  # out-of-range input correctly rejected
    return bool(np.all(vp.probs >= 0.0) and np.all(vp.probs <= 1.0))


def test_venn_binary_entries_in_unit_interval():
    assert leancheck.check(prop_venn_binary_entries_in_unit_interval, max_tests=_TESTS_FAST, silent=True)


# ======================================================================= #
# A6 – log_loss_point: output in [0, 1]                                   #
#                                                                          #
# ``log_loss_point(p0, p1) = p1 / (1 - p0 + p1)`` guards only denom==0.  #
# Out-of-range inputs (e.g. p0=p1=-0.5) produce negative outputs.         #
# After fix: ValueError raised for out-of-range inputs → True.            #
# ======================================================================= #


def prop_log_loss_point_in_unit_interval(k0: int, k1: int) -> bool:
    """Output must lie in [0, 1] or a ValueError must be raised.

    Before fix: ``log_loss_point(-0.5, -0.5) == -0.5`` → property
    falsifies immediately (k0=k1=0 hits p0=p1=-0.5).
    After fix: ValueError raised → True.
    """
    p0, p1 = _pv(k0), _pv(k1)
    try:
        result = log_loss_point(p0, p1)
    except (ValueError, TypeError):
        return True  # out-of-range input correctly rejected
    return bool(0.0 <= result <= 1.0)


def test_log_loss_point_in_unit_interval():
    assert leancheck.check(prop_log_loss_point_in_unit_interval, max_tests=_TESTS_FAST, silent=True)


# ======================================================================= #
# A8 – Bag pipeline order-invariance on degenerate / zero-variance data    #
#                                                                          #
# Scenario: one constant column (std=0 → clamped to 1 by scaler guard)    #
# and one tie-rich column (very small spread → nearly degenerate).         #
# The pipeline's p-value must be order-invariant even in this pathological  #
# case, confirming the exchangeability guarantee holds under the zero-var   #
# guard and tie-breaking paths.                                             #
# ======================================================================= #

_BAG_ADV_N = 10
_BAG_ADV_RNG = np.random.default_rng(99)
# Column 0: constant (zero variance) → bag scaler std=0 guard fires
# Column 1: tie-rich (very small spread, rounded to 2 dp)
_BAG_ADV_X = np.column_stack(
    [
        np.ones(_BAG_ADV_N),
        np.round(_BAG_ADV_RNG.normal(size=_BAG_ADV_N) * 0.01, 2),
    ]
)
_BAG_ADV_Y = _BAG_ADV_RNG.normal(size=_BAG_ADV_N)
_BAG_ADV_XQ = np.array([1.0, 0.0])
_BAG_ADV_YQ = float(_BAG_ADV_Y[0])


def _fit_bag_adv_in_order(order: list[int]):
    pipe = StandardScaler(mode="bag") | ConformalRidgeRegressor(a=1.0, warnings=False, rnd_state=0)
    for i in order:
        pipe.learn_one(_BAG_ADV_X[i], float(_BAG_ADV_Y[i]))
    return pipe


def prop_bag_pipeline_degenerate_order_invariant(keys: list[int]) -> bool:
    """P-value must be order-invariant even on degenerate (zero-variance) data.

    Column 0 is constant → bag scaler's zero-variance guard (std→1) fires.
    Column 1 is tie-rich → many identical scaled values.  In both cases the
    p-value must not depend on the training insertion order.
    """
    ref = _fit_bag_adv_in_order(list(range(_BAG_ADV_N)))
    out = _fit_bag_adv_in_order(_perm_from_keys(keys, _BAG_ADV_N))
    p_ref = ref.compute_p_value(_BAG_ADV_XQ, _BAG_ADV_YQ, tau=0.5)
    p_out = out.compute_p_value(_BAG_ADV_XQ, _BAG_ADV_YQ, tau=0.5)
    return bool(np.isclose(p_ref, p_out, atol=1e-10))


def test_bag_pipeline_degenerate_order_invariant():
    assert leancheck.check(prop_bag_pipeline_degenerate_order_invariant, max_tests=_TESTS_SLOW, silent=True)


# ======================================================================= #
# A7 – SimpleLegendreJumper betting density validity after any sequence   #
#                                                                          #
# Attack: feed any sequence of p-values (including near-boundary values)  #
# and assert that b_n integrates to 1 and M stays positive and finite.    #
# ======================================================================= #


def prop_slj_betting_density_valid(pvs: list[PValue]) -> bool:
    """b_n must integrate to 1 and M must be positive and finite after any sequence."""
    from scipy.integrate import quad

    leancheck.precondition(bool(pvs))
    slj = SimpleLegendreJumper(order=1, J=0.01)
    for p in pvs[:20]:
        slj.update(float(p))
    if not (np.isfinite(slj.logM) and slj.M > 0):
        return False
    integral, _ = quad(slj.b_n, 0.0, 1.0, limit=50)
    return bool(abs(integral - 1.0) < 0.02)


def test_slj_betting_density_valid():
    assert leancheck.check(prop_slj_betting_density_valid, max_tests=_TESTS_MED, silent=True)


# ======================================================================= #
# A8 – VariationalLegendreJumper logM sync and positivity                 #
#                                                                          #
# Attack: feed any mixed sequence and confirm logM == log_martingale_     #
# values[-1] (internal sync) and M remains positive.                      #
# ======================================================================= #


def prop_vlj_logM_synced_and_positive(pvs: list[PValue]) -> bool:
    """logM must equal log_martingale_values[-1] and M > 0 after any sequence."""
    leancheck.precondition(bool(pvs))
    vlj = VariationalLegendreJumper(orders=[1, 2], J=0.01)
    for p in pvs[:20]:
        vlj.update(float(p))
    if not (np.isfinite(vlj.logM) and vlj.M > 0):
        return False
    return bool(np.isclose(vlj.logM, vlj.log_martingale_values[-1], atol=1e-12))


def test_vlj_logM_synced_and_positive():
    assert leancheck.check(prop_vlj_logM_synced_and_positive, max_tests=_TESTS_MED, silent=True)


# ======================================================================= #
# A9 – OptimisticFTRLBarrierLegendreMartingale density validity           #
#                                                                          #
# Attack: random p-value sequences should keep eps in (-1,1), keep M      #
# finite/positive, and preserve normalization of b_n.                      #
# ======================================================================= #


def prop_oftrl_barrier_density_valid(pvs: list[PValue]) -> bool:
    """Exact OFTRL+Barrier martingale must preserve basic validity invariants."""
    from scipy.integrate import quad

    leancheck.precondition(bool(pvs))
    oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3], eta=0.25)
    for p in pvs[:20]:
        oftrl.update(float(p))

    if not (np.isfinite(oftrl.logM) and oftrl.M > 0):
        return False
    if np.max(np.abs(oftrl._eps)) >= 1.0:
        return False

    integral, _ = quad(oftrl.b_n, 0.0, 1.0, limit=50)
    if abs(integral - 1.0) >= 0.02:
        return False

    xs = np.linspace(0.0, 1.0, 30)
    return bool(all(oftrl.b_n(float(x)) >= -1e-10 for x in xs))


def test_oftrl_barrier_density_valid():
    assert leancheck.check(prop_oftrl_barrier_density_valid, max_tests=_TESTS_MED, silent=True)


# ======================================================================= #
# A10 – OptimisticFTRLBarrierLegendreMartingale null stability            #
#                                                                          #
# Attack: long uniform sequences should not break interior constraints.    #
# ======================================================================= #


def prop_oftrl_barrier_null_stability(pvs: list[PValue]) -> bool:
    """Uniform-like p-value streams should keep eps strictly in the interior."""
    leancheck.precondition(bool(pvs))
    oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3], eta=0.25)
    for p in pvs[:100]:
        oftrl.update(float(p))
    return bool(np.max(np.abs(oftrl._eps)) < 1.0)


def test_oftrl_barrier_null_stability():
    assert leancheck.check(prop_oftrl_barrier_null_stability, max_tests=_TESTS_MED, silent=True)


# ======================================================================= #
# A11 – High-degree OFTRL stability                                       #
#                                                                          #
# Attack: stress OFTRL with many Legendre orders and mixed p-values.      #
# ======================================================================= #


def prop_oftrl_barrier_high_degree_stability(pvs: list[PValue]) -> bool:
    """High-degree OFTRL should keep finite wealth and positive normalization."""
    leancheck.precondition(bool(pvs))
    oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=list(range(1, 10)), eta=0.25)
    for p in pvs[:30]:
        oftrl.update(float(p))
    Z, _ = oftrl._compute_Z_and_gradient(oftrl._eps)
    return bool(np.isfinite(oftrl.logM) and oftrl.M > 0 and np.isfinite(Z) and Z > 0)


def test_oftrl_barrier_high_degree_stability():
    assert leancheck.check(prop_oftrl_barrier_high_degree_stability, max_tests=_TESTS_MED, silent=True)


# A12 Mondrian tree classifier order-invariance on tie-rich data
#     The Mondrian partition is a bag function of X (permutation-invariant), so
#     the conformal p-values must not depend on training insertion order even
#     when integer-valued features produce many ties at split candidates.
#     Guard: seeded predictions are identical across any training-row permutation.

_A12_RNG = np.random.default_rng(0)
_A12_N = 12
_A12_X = _A12_RNG.integers(0, 3, size=(_A12_N, 2)).astype(float)
_A12_Y = (_A12_X[:, 0] > 1).astype(int)
_A12_XQ = np.array([1.0, 2.0])


def _fit_mtree_clf(order):
    from online_cp.classifiers import ConformalMondrianTreeClassifier

    clf = ConformalMondrianTreeClassifier(
        lifetime=2.0, rnd_state=0, label_space=np.array([0, 1])
    )
    clf.learn_initial_training_set(_A12_X[order], _A12_Y[order])
    return clf


def prop_mondrian_tree_clf_order_invariant_ties(keys: list[int]) -> bool:
    pad = [keys[i] if i < len(keys) else 0 for i in range(_A12_N)]
    perm = np.argsort(np.array(pad), kind="stable")
    ref = _fit_mtree_clf(list(range(_A12_N)))
    out = _fit_mtree_clf(perm)
    _, p_ref = ref.predict(_A12_XQ, epsilon=0.5, return_p_values=True)
    _, p_out = out.predict(_A12_XQ, epsilon=0.5, return_p_values=True)
    return all(bool(np.isclose(p_ref[k], p_out[k])) for k in p_ref)


def test_mondrian_tree_clf_order_invariant_ties():
    assert leancheck.check(
        prop_mondrian_tree_clf_order_invariant_ties, max_tests=_TESTS_SLOW, silent=True
    )


# A13 Mondrian CPS order-invariance with real-valued features
#     The Mondrian partition is a bag function of X (permutation-invariant), so
#     the conformal predictive distribution must not depend on training insertion
#     order. Guard: predictions are identical across any training-row permutation.

_A13_RNG = np.random.default_rng(0)
_A13_N = 15
_A13_X = _A13_RNG.normal(size=(_A13_N, 2))
_A13_Y = _A13_X @ np.array([1.0, -0.5]) + 0.1 * _A13_RNG.normal(size=_A13_N)
_A13_XQ = np.array([0.1, 0.2])


def _fit_mtree_cps(order):
    mps = MondrianTreePredictionMachine(lifetime=1.0, rnd_state=0)
    mps.learn_initial_training_set(_A13_X[order], _A13_Y[order])
    return mps


def prop_mondrian_cps_order_invariant_ties(keys: list[int]) -> bool:
    pad = [keys[i] if i < len(keys) else 0 for i in range(_A13_N)]
    perm = np.argsort(np.array(pad), kind="stable")
    ref = _fit_mtree_cps(list(range(_A13_N)))
    out = _fit_mtree_cps(perm)
    cpd_ref = ref.predict_cpd(_A13_XQ)
    cpd_out = out.predict_cpd(_A13_XQ)
    # Test CDF values at several quantile levels
    for p in [0.05, 0.25, 0.5, 0.75, 0.95]:
        q_ref = cpd_ref.quantile(p, tau=0.5)
        q_out = cpd_out.quantile(p, tau=0.5)
        if not np.isclose(q_ref, q_out):
            return False
    return True


def test_mondrian_cps_order_invariant_ties():
    assert leancheck.check(
        prop_mondrian_cps_order_invariant_ties, max_tests=_TESTS_SLOW, silent=True
    )


# ======================================================================= #
# A14 – Mondrian regressor p(y) quasi-convexity                          #
#                                                                          #
# The smoothed p-value function p(y) must be quasi-convex:               #
# - Piecewise linear with O(n) knot points                               #
# - Unimodal: increases to a single peak at y = B/A, then decreases      #
# - Superlevel sets {y: p(y) > ε} must be intervals (possibly empty)     #
# ======================================================================= #

_A14_RNG = np.random.default_rng(42)
_A14_N = 10
_A14_X = _A14_RNG.normal(size=(_A14_N, 2))
_A14_Y = _A14_X @ np.array([1.0, -0.5]) + 0.1 * _A14_RNG.normal(size=_A14_N)
_A14_XQ = np.array([0.3, -0.2])


def _fit_mtree_regr(order):
    from online_cp.regressors import ConformalMondrianTreeRegressor

    model = ConformalMondrianTreeRegressor(lifetime=1.0, rnd_state=0)
    model.learn_initial_training_set(_A14_X[order], _A14_Y[order])
    return model


def _fit_mforest_regr(order):
    from online_cp.regressors import ConformalMondrianForestRegressor

    model = ConformalMondrianForestRegressor(n_trees=5, lifetime=1.0, rnd_state=0)
    model.learn_initial_training_set(_A14_X[order], _A14_Y[order])
    return model


def prop_mtree_regressor_pvalue_quasi_convex(keys: list[int]) -> bool:
    """Mondrian tree: p(y) should be quasi-convex (superlevel sets are intervals).

    For quasi-convexity, the key property is that for any epsilon, the set
    {y: p(y) > epsilon} must be an interval (possibly empty or infinite).

    We fix tau to test the deterministic piecewise-linear p(y|tau) function.
    """
    pad = [keys[i] if i < len(keys) else 0 for i in range(_A14_N)]
    perm = np.argsort(np.array(pad), kind="stable")
    model_ref = _fit_mtree_regr(list(range(_A14_N)))
    model_perm = _fit_mtree_regr(perm)

    # Fix tau to test the deterministic p(y|tau) function
    # The smoothed p-value with fixed tau is piecewise linear and quasi-convex
    fixed_tau = 0.5

    # Evaluate p(y) on a dense grid using the same tau
    y_grid = np.linspace(-3, 3, 50)
    p_ref = np.array([model_ref.compute_p_value(_A14_XQ, y, tau=fixed_tau) for y in y_grid])
    p_perm = np.array([model_perm.compute_p_value(_A14_XQ, y, tau=fixed_tau) for y in y_grid])

    # Check p-values in [0, 1]
    if not (np.all(p_ref >= 0) and np.all(p_ref <= 1)):
        return False
    if not (np.all(p_perm >= 0) and np.all(p_perm <= 1)):
        return False

    # Check that both give identical results (permutation invariance)
    if not np.allclose(p_ref, p_perm):
        return False

    # Check quasi-convexity: superlevel sets should be intervals (at most 2 transitions)
    for epsilon in [0.1, 0.2, 0.3, 0.4]:
        above = p_ref > epsilon
        if not np.any(above):
            continue
        transitions = np.diff(above.astype(int))
        num_transitions = np.sum(np.abs(transitions))
        if num_transitions > 2:
            return False

    return True


def test_mtree_regressor_pvalue_quasi_convex():
    assert leancheck.check(
        prop_mtree_regressor_pvalue_quasi_convex, max_tests=_TESTS_SLOW, silent=True
    )


def prop_mforest_regressor_pvalue_quasi_convex(keys: list[int]) -> bool:
    """Mondrian forest: p(y) should be quasi-convex (superlevel sets are intervals).

    We fix tau to test the deterministic piecewise-linear p(y|tau) function.
    """
    pad = [keys[i] if i < len(keys) else 0 for i in range(_A14_N)]
    perm = np.argsort(np.array(pad), kind="stable")
    model_ref = _fit_mforest_regr(list(range(_A14_N)))
    model_perm = _fit_mforest_regr(perm)

    # Fix tau to test the deterministic p(y|tau) function
    fixed_tau = 0.5

    # Evaluate p(y) on a dense grid using the same tau
    y_grid = np.linspace(-3, 3, 50)
    p_ref = np.array([model_ref.compute_p_value(_A14_XQ, y, tau=fixed_tau) for y in y_grid])
    p_perm = np.array([model_perm.compute_p_value(_A14_XQ, y, tau=fixed_tau) for y in y_grid])

    # Check p-values in [0, 1]
    if not (np.all(p_ref >= 0) and np.all(p_ref <= 1)):
        return False
    if not (np.all(p_perm >= 0) and np.all(p_perm <= 1)):
        return False

    # Check that both give identical results (permutation invariance)
    if not np.allclose(p_ref, p_perm):
        return False

    # Check quasi-convexity: superlevel sets should be intervals
    for epsilon in [0.1, 0.2, 0.3, 0.4]:
        above = p_ref > epsilon
        if not np.any(above):
            continue
        # Find transitions
        transitions = np.diff(above.astype(int))
        num_transitions = np.sum(np.abs(transitions))
        if num_transitions > 2:
            return False

    return True


def test_mforest_regressor_pvalue_quasi_convex():
    assert leancheck.check(
        prop_mforest_regressor_pvalue_quasi_convex, max_tests=_TESTS_SLOW, silent=True
    )


# ======================================================================= #
# A15 – Mondrian forest exact-interval permutation invariance (goal 1, §2)  #
#                                                                          #
# The exact O(Mn log(Mn)) sweepline solver must be a bag function:          #
# re-ordering the training (x_i, y_i) pairs must not change the exact        #
# prediction-set intervals for a fixed test point, fixed tree seeds and      #
# fixed tau. (Permutation invariance of the *p-value* is already covered by  #
# A14; this guards the interval-extraction path itself.)                    #
# ======================================================================= #

_A15_RNG = np.random.default_rng(7)
_A15_N = 12
_A15_X = _A15_RNG.uniform(0, 1, size=(_A15_N, 2))
_A15_Y = _A15_RNG.uniform(0, 1, size=_A15_N)
_A15_XQ = np.array([0.4, 0.6])


def _forest_exact_intervals(order, seeds):
    from online_cp.mondrian._forest_solver import forest_sweepline_solver
    from online_cp.regressors import ConformalMondrianForestRegressor

    reg = ConformalMondrianForestRegressor(
        n_trees=3, lifetime=1.0, rnd_state=0
    )
    reg.learn_initial_training_set(_A15_X[order], _A15_Y[order])
    n = len(_A15_Y)
    X_aug = np.vstack([_A15_X[order], _A15_XQ.reshape(1, -1)])
    # Deterministic per-tree seeds so the partition is comparable across orders.
    summaries = reg._forest_summaries(X_aug, _A15_XQ, n, seeds=seeds)
    intervals, _ = forest_sweepline_solver(
        summaries, _A15_Y[order], 0.1, 0.5, n, 3, return_exact=True
    )
    return intervals


def prop_mforest_exact_intervals_perm_invariant(keys: list[int]) -> bool:
    pad = [keys[i] if i < len(keys) else 0 for i in range(_A15_N)]
    perm = np.argsort(np.array(pad), kind="stable")
    seeds = np.array([11, 12, 13])
    ref = _forest_exact_intervals(list(range(_A15_N)), seeds)
    out = _forest_exact_intervals(perm, seeds)
    if len(ref) != len(out):
        return False
    for (lo1, hi1), (lo2, hi2) in zip(ref, out):
        if not (np.isclose(lo1, lo2, atol=1e-9) and np.isclose(hi1, hi2, atol=1e-9)):
            return False
    return True


def test_mforest_exact_intervals_perm_invariant():
    assert leancheck.check(
        prop_mforest_exact_intervals_perm_invariant, max_tests=_TESTS_MED, silent=True
    )


# ======================================================================= #
# A16 – Logistic classifier on degenerate / tie-rich / rank-deficient data #
#                                                                          #
# The logistic MLE must remain well-defined (finite weights, p in [0,1])   #
# and order-invariant on pathological bags: exact score ties (duplicate    #
# rows), collinear features, rank-deficient Gram, and d=1.  A regression   #
# that mis-handles the tie count in the p-value, or that lets the Newton   #
# solver diverge on a degenerate bag, would falsify these.                 #
# ======================================================================= #

_LOG_ADV_RNG = np.random.default_rng(123)
_LOG_ADV_N = 12
_LOG_ADV_D = 2
# Duplicate rows (exact ties) + a couple of distinct points.
_LOG_ADV_X = np.vstack(
    [
        np.tile(np.array([[1.0, 0.0]]), (4, 1)),
        np.tile(np.array([[-1.0, 0.0]]), (4, 1)),
        _LOG_ADV_RNG.standard_normal((_LOG_ADV_N - 8, _LOG_ADV_D)),
    ]
)
_LOG_ADV_Y = np.array([0, 0, 0, 0, 1, 1, 1, 1] + [int(v) for v in _LOG_ADV_RNG.integers(0, 2, _LOG_ADV_N - 8)])
_LOG_ADV_XQ = np.array([0.0, 0.0])


def _fit_logistic_adv_in_order(order: list[int]) -> ConformalLogisticRegression:
    m = ConformalLogisticRegression(a=1.0, rnd_state=0)
    for i in order:
        m.learn_one(_LOG_ADV_X[i], int(_LOG_ADV_Y[i]))
    return m


def prop_logistic_tie_order_invariant(keys: list[int]) -> bool:
    """p-value must be order-invariant even with exact score ties."""
    ref = _fit_logistic_adv_in_order(list(range(_LOG_ADV_N)))
    out = _fit_logistic_adv_in_order(_perm_from_keys(keys, _LOG_ADV_N))
    p_ref = ref.compute_p_value(_LOG_ADV_XQ, 1)
    p_out = out.compute_p_value(_LOG_ADV_XQ, 1)
    return bool(abs(p_ref - p_out) < 1e-9 and 0.0 <= p_ref <= 1.0)


def test_logistic_tie_order_invariant():
    assert leancheck.check(prop_logistic_tie_order_invariant, max_tests=_TESTS_SLOW, silent=True)


def prop_logistic_p_in_unit_interval_on_ties(ks: list[int], tau: UnitProb) -> bool:
    """p-value must stay in [0,1] on tie-rich data (tie count must be exact)."""
    m = _fit_logistic_adv_in_order(list(range(_LOG_ADV_N)))
    p = m.compute_p_value(_LOG_ADV_XQ, int(ks[0] % 2) if ks else 0)
    return bool(-1e-9 <= p <= 1.0 + 1e-9)


def test_logistic_p_in_unit_interval_on_ties():
    assert leancheck.check(prop_logistic_p_in_unit_interval_on_ties, max_tests=_TESTS_MED, silent=True)


def test_logistic_collinear_features():
    """Collinear features (rank-deficient X) must not break the solver."""
    rng = np.random.default_rng(5)
    n = 20
    base = rng.standard_normal((n, 2))
    X = np.column_stack([base, base[:, 0] + 0.1 * base[:, 1]])  # col 2 = f(col 0,1)
    y = np.where(rng.random(n) > 0.5, 1, 0)
    m = ConformalLogisticRegression(a=1.0, rnd_state=0)
    m.learn_initial_training_set(X, y)
    p = m.compute_p_value(X[0], 1)
    assert 0.0 <= p <= 1.0


def test_logistic_d1():
    """A single feature (d=1) must work."""
    rng = np.random.default_rng(6)
    n = 20
    X = rng.standard_normal((n, 1))
    y = np.where(X[:, 0] > 0, 1, 0)
    m = ConformalLogisticRegression(a=1.0, rnd_state=0)
    m.learn_initial_training_set(X, y)
    p = m.compute_p_value(np.array([0.5]), 1)
    assert 0.0 <= p <= 1.0


def test_logistic_small_training_set():
    """A training set smaller than the usual minimum must still produce a
    valid (finite) p-value, not crash or return NaN."""
    rng = np.random.default_rng(7)
    X = rng.standard_normal((3, 2))
    y = np.array([0, 1, 0])
    m = ConformalLogisticRegression(a=1.0, rnd_state=0)
    m.learn_initial_training_set(X, y)
    p = m.compute_p_value(X[0], 1)
    assert np.isfinite(p) and 0.0 <= p <= 1.0


if __name__ == "__main__":
    leancheck.main(verbose=True, exit_on_failure=False)
