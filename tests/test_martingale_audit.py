"""Audit regression tests: trajectory faithfulness vs. reference algorithms,
the false '0.2 floor' claim, and J=1 analytic constants.

These tests pin the *exact* trajectory a deterministic sequence should
produce, using independent reference implementations of the published
algorithms (ALRW2 Algorithms 8.1, 9.4, 9.5; Legendre Jumper preprint
Algorithms 2, 3), plus analytic checks (J=1 constants, the ``Z`` normalizer,
and the epsilon-grid admissibility bounds).
"""

import itertools
from fractions import Fraction

import numpy as np
import pytest
from scipy.special import eval_legendre

from online_cp.martingale import (
    IndependentTransitionProductLegendreJumper,
    ProductLegendreJumper,
    SimpleJumper,
    SimpleLegendreJumper,
    SleeperStayer,
)
from online_cp.martingale.legendre import compute_normalization_Z

STANDARD_GRID = (-0.5, -0.25, 0.0, 0.25, 0.5)


def deterministic_seq_7bit(n_blocks=1):
    block = [int(format(j, "07b")[::-1], 2) / 127 for j in range(128)]
    return block * n_blocks


def _run(model, seq):
    vals = [1.0]
    for p in seq:
        model.update(float(p))
        vals.append(model.M)
    return vals[1:]


def ref_simple_jumper(p_seq, J=0.01, E=None):
    if E is None:
        E = [-1, -0.5, 0, 0.5, 1]
    C = {e: 1.0 / len(E) for e in E}
    C_total = 1.0
    out = []
    for p in p_seq:
        for e in E:
            C[e] = (1 - J) * C[e] + (J / len(E)) * C_total
        for e in E:
            C[e] = C[e] * (1 + e * (p - 0.5))
        out.append(C_total := sum(C.values()))
    return out


def ref_sleeper_stayer(p_seq, R=0.001, G=10):
    grid_vals = [i / G for i in range(1, G)]
    G_grid = [(a, b) for a in grid_vals for b in grid_vals]
    n = len(G_grid)
    S_active = {ab: 0.0 for ab in G_grid}
    S_sleep = 1.0
    out = []
    for p in p_seq:
        for (a, b) in G_grid:
            S_active[(a, b)] = S_active[(a, b)] * (b / a if p <= a else (1 - b) / (1 - a))
        out.append(S_sleep + sum(S_active.values()))
        for (a, b) in G_grid:
            S_active[(a, b)] = S_active[(a, b)] + R * S_sleep / n
        S_sleep = (1 - R) * S_sleep
    return out


def ref_SLJ(p_seq, order, J=0.01, E=None):
    if E is None:
        E = STANDARD_GRID
    C = {e: 1.0 / len(E) for e in E}
    C_total = 1.0
    out = []
    for p in p_seq:
        for e in E:
            C[e] = (1 - J) * C[e] + (J / len(E)) * C_total
        for e in E:
            C[e] = C[e] * (1 + e * eval_legendre(order, 2.0 * p - 1.0))
        out.append(C_total := sum(C.values()))
    return out


def ref_PLJ(p_seq, orders, J=0.01, E=None):
    if E is None:
        E = STANDARD_GRID
    states = np.array(list(itertools.product(E, repeat=len(orders))))
    Z = np.array([compute_normalization_Z(orders, s) for s in states])
    capital = np.full(len(states), 1.0 / len(states))
    out = []
    for p in p_seq:
        x = 2 * p - 1
        L = np.array([eval_legendre(k, x) for k in orders])
        bets = (1 + states * L).prod(axis=1) / Z
        total = capital.sum()
        capital = ((1 - J) * capital + (J / len(states)) * total) * bets
        out.append(capital.sum())
    return out


class TestTrajectoryFaithfulness:
    def test_simple_jumper_matches_algorithm_8_1(self):
        seq = deterministic_seq_7bit(1)
        vals = _run(SimpleJumper(J=0.1, store_p_values=False), seq)
        ref = ref_simple_jumper(seq, J=0.1)
        assert np.allclose(vals, ref, rtol=1e-12, atol=1e-12)

    def test_sleeper_stayer_matches_algorithm_9_4(self):
        seq = deterministic_seq_7bit(1)
        vals = _run(SleeperStayer(R=0.01, G=5, store_p_values=False), seq)
        ref = ref_sleeper_stayer(seq, R=0.01, G=5)
        assert np.allclose(vals, ref, rtol=1e-10, atol=1e-12)

    def test_simple_legendre_jumper_matches_algorithm_2(self):
        seq = deterministic_seq_7bit(1)
        vals = _run(SimpleLegendreJumper(order=2, J=0.01, store_p_values=False), seq)
        ref = ref_SLJ(seq, order=2, J=0.01)
        assert np.allclose(vals, ref, rtol=1e-12, atol=1e-12)

    def test_product_legendre_jumper_matches_algorithm_3(self):
        seq = deterministic_seq_7bit(1)
        vals = _run(ProductLegendreJumper(orders=[1, 2, 3], J=0.01, store_p_values=False), seq)
        ref = ref_PLJ(seq, orders=[1, 2, 3], J=0.01)
        assert np.allclose(vals, ref, rtol=1e-12, atol=1e-12)

    def test_itplj_j1_equals_plj_j1(self):
        seq = deterministic_seq_7bit(1)
        a = _run(IndependentTransitionProductLegendreJumper(orders=[1, 2], J=1.0, store_p_values=False), seq)
        b = _run(ProductLegendreJumper(orders=[1, 2], J=1.0, store_p_values=False), seq)
        assert np.allclose(a, b, rtol=1e-12, atol=1e-12)


class TestZeroPointTwoFloorClaim:
    """The Legendre Jumper preprint's '0.2 floor' claim is false for the
    normalized PLJ composite: running the per-rate PLJ components over the
    100-block (12,800-step) 7-bit-reversal sequence yields a composite mean
    capital of ~0.1973, not 0.2 (the referee's Appendix counterexample)."""

    def test_composite_mean_is_below_zero_two(self):
        rates = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]
        seq = np.array(deterministic_seq_7bit(n_blocks=100))
        comp = []
        for J in rates:
            m = ProductLegendreJumper(orders=[1, 2, 3], J=J, store_p_values=False)
            for p in seq:
                m.update(float(p))
            comp.append(m.M)
        assert np.isclose(np.mean(comp), 0.197326997687, rtol=1e-9)


class TestJ1AnalyticConstants:
    def test_J1_PLJ_a_constant(self):
        grid_fr = [Fraction(-1, 2), Fraction(-1, 4), Fraction(0, 1), Fraction(1, 4), Fraction(1, 2)]
        a_exact = sum(
            Fraction(1, 1) / (1 + Fraction(3, 35) * (e1 * e2 * e3))
            for e1 in grid_fr for e2 in grid_fr for e3 in grid_fr
        ) / 125
        assert abs(float(a_exact) - 1.000014350501523) < 1e-12

    def test_J1_PLJ_h_at_1(self):
        grid_fr = [Fraction(-1, 2), Fraction(-1, 4), Fraction(0, 1), Fraction(1, 4), Fraction(1, 2)]
        a_exact = sum(
            Fraction(1, 1) / (1 + Fraction(3, 35) * (e1 * e2 * e3))
            for e1 in grid_fr for e2 in grid_fr for e3 in grid_fr
        ) / 125
        h1 = float(a_exact) + (1 - float(a_exact)) / Fraction(3, 35)
        assert abs(h1 - 0.999846927983758) < 1e-9


class TestZCorrectness:
    def test_all_grid_states_K1234(self):
        orders = [1, 2, 3, 4]
        states = list(itertools.product(STANDARD_GRID, repeat=4))
        from scipy.integrate import quad

        max_err = 0.0
        for eps in states:
            Z = compute_normalization_Z(orders, eps)
            integral, _ = quad(
                lambda u, _e=eps, _o=orders, _Z=Z:
                float(np.prod([1.0 + e * eval_legendre(k, 2 * u - 1) for k, e in zip(_o, _e)])) / _Z,
                0, 1, limit=200,
            )
            max_err = max(max_err, abs(integral - 1.0))
        assert max_err < 1e-13


class TestEpsilonGridValidation:
    def test_default_grid_accepted(self):
        SimpleLegendreJumper(order=2)  # should not raise
        ProductLegendreJumper(orders=[1, 2, 3])
        IndependentTransitionProductLegendreJumper(orders=[1, 2, 3])

    def test_out_of_range_grid_rejected(self):
        bad = (-1.0, -0.5, 0.0, 0.5, 1.0)  # |eps| == 1 at the endpoints
        with pytest.raises(ValueError, match="admissible range"):
            SimpleLegendreJumper(order=2, epsilon_grid=bad)
        with pytest.raises(ValueError, match="admissible range"):
            ProductLegendreJumper(orders=[1, 2, 3], epsilon_grid=bad)
        with pytest.raises(ValueError, match="admissible range"):
            IndependentTransitionProductLegendreJumper(orders=[1, 2, 3], epsilon_grid=bad)


class TestEpsilonGridValidationOrderDependent:
    """The admissible range of ``epsilon_grid`` depends on the polynomial
    orders: it is the intersection over ``k in orders`` of
    ``(-1 / max_p P_k, -1 / min_p P_k)``.

    Shifted Legendre polynomials satisfy ``max_p P_k = +1`` always, so the
    lower bound is always ``-1``.  The upper bound is ``-1 / (min_p P_k)``
    for the order with the most-negative minimum: odd orders reach ``-1``
    (upper bound ``+1``), while even orders only reach an interior minimum of
    magnitude ``< 1`` (upper bound ``> 1``, e.g. ``+2.0`` for order 2).

    This pins down that the bound is *sharp and order-dependent*, not the
    coarser ``|eps| < 1`` (which would wrongly reject valid even-only grids
    with ``eps > 1``).
    """

    def test_default_grid_always_accepted(self):
        for orders in ([2], [1, 2], [2, 4], [1, 2, 3], [2, 4, 6]):
            ProductLegendreJumper(orders=orders)  # default grid, no raise

    def test_lower_bound_is_minus_one_independent_of_orders(self):
        # -1 is always rejected (max P_k = 1 everywhere -> 1 - 1*1 = 0 at p).
        bad = (-1.0, 0.0, 0.5)
        for orders in ([2], [4], [2, 4, 6], [1]):
            with pytest.raises(ValueError, match="admissible range"):
                ProductLegendreJumper(orders=orders, epsilon_grid=bad)

    def test_even_only_grid_allows_eps_above_one(self):
        # Order 2 has min_p P_2 = -0.5 -> upper bound +2.0.  So eps up to (but
        # not including) 2.0 is admissible; the old |eps| < 1 check would have
        # wrongly rejected these.
        ProductLegendreJumper(orders=[2], epsilon_grid=(0.0, 1.5, 1.9))
        with pytest.raises(ValueError, match="admissible range"):
            ProductLegendreJumper(orders=[2], epsilon_grid=(0.0, 2.0))  # boundary
        with pytest.raises(ValueError, match="admissible range"):
            ProductLegendreJumper(orders=[2], epsilon_grid=(0.0, 2.5))

    def test_order_two_upper_bound_is_exactly_two(self):
        # Boundary at eps = 2.0 (min P_2 = -1/2) is strictly excluded.
        with pytest.raises(ValueError, match="admissible range"):
            SimpleLegendreJumper(order=2, epsilon_grid=(1.999, 2.0))

    def test_odd_order_restores_unit_upper_bound(self):
        # Any odd order reaches -1, so the upper bound collapses to +1.  Even if
        # the set also contains even orders, the odd order is binding.
        with pytest.raises(ValueError, match="admissible range"):
            ProductLegendreJumper(orders=[1, 2], epsilon_grid=(0.0, 1.5))
        with pytest.raises(ValueError, match="admissible range"):
            ProductLegendreJumper(orders=[2, 3], epsilon_grid=(0.0, 1.01))
        ProductLegendreJumper(orders=[1, 2], epsilon_grid=(0.0, 0.99))

    def test_mixed_even_orders_bound_is_most_negative_minimum(self):
        # For [4, 6, 8], the binding minimum is order 4 (min P_4 = -3/7), giving
        # upper bound 7/3 ~ 2.333.  eps below that is admissible, above is not.
        ProductLegendreJumper(orders=[4, 6, 8], epsilon_grid=(0.0, 2.3))
        with pytest.raises(ValueError, match="admissible range"):
            ProductLegendreJumper(orders=[4, 6, 8], epsilon_grid=(0.0, 2.34))

    def test_empty_orders_is_trivially_valid(self):
        # An empty orders list imposes no constraint (no polynomial, no bound).
        from online_cp.martingale.legendre import _validate_epsilon_grid

        _validate_epsilon_grid([], [10.0])  # should not raise


class TestSimpleMixtureMartingale:
    """``SimpleMixtureMartingale`` is the canonical parameter-free exchangeability
    test martingale (Vovk 2013, eq. 7.5; Fedorova et al. 2012).

    It uniformly mixes the *power* betting functions
    ``f_eps(p) = eps * p**(eps - 1)`` over ``eps in [0, 1]``.  Each component
    is a valid martingale (its betting function integrates to 1), and a
    fixed-weight mixture of martingales is a martingale, so the simple mixture
    is a **true martingale**: ``E[M_n | F_{n-1}] == M_{n-1}``, ``M_0 = 1``, and
    the betting function satisfies ``int_0^1 b_n(p) dp = 1`` exactly (Fubini).

    The 2026-11-07 audit originally flagged this class as "not a valid
    martingale" because it tested the criterion naively with numerical
    quadrature that mishandled the ``p**(eps - 1)`` singularity at ``p = 0``;
    both the capital formula and the martingale property are in fact correct.
    The only real defect was the exposed CDF ``B_n``, which is now given in
    closed form (``B_n(p) = p * M_n(slp + log p) / M_n(slp)``) to avoid that
    singularity.  This test pins down the correct invariants.
    """

    def test_initial_capital_one(self):
        from online_cp.martingale import SimpleMixtureMartingale

        assert SimpleMixtureMartingale().M == 1.0

    def test_betting_function_integrates_to_one(self):
        """``B_n(1.0)`` (the integral of the betting function) must be 1.0
        exactly, which is the defining true-martingale property."""
        import numpy as np

        from online_cp.martingale import SimpleMixtureMartingale

        rng = np.random.default_rng(123)
        for start in [1, 2, 3, 5, 8]:
            m = SimpleMixtureMartingale()
            for _ in range(start):
                m.update(float(rng.uniform(0.05, 0.95)))
            assert abs(m.B_n(1.0) - 1.0) < 1e-12, (
                f"B_n(1) = {m.B_n(1.0)} != 1 after {start} steps "
                f"(betting function does not integrate to 1)"
            )

    def test_B_n_closed_form_matches_reference(self):
        """``B_n(p)`` must agree with the singularity-free wealth-weighted
        reference ``int_0^1 eps * p**eps * w(eps) d eps`` to high precision."""
        import math

        import numpy as np
        from scipy.integrate import quad

        from online_cp.martingale import SimpleMixtureMartingale

        def B_ref(p, b, n):
            den = quad(lambda t: t**n * math.exp(-b * t), 0, 1, limit=300)[0]
            num = quad(
                lambda eps: (eps**n * math.exp(-b * eps) / den) * p**eps,
                0, 1, limit=300,
            )[0]
            return num

        rng = np.random.default_rng(7)
        worst = 0.0
        for start in [1, 2, 4, 7]:
            m = SimpleMixtureMartingale()
            for _ in range(start):
                m.update(float(rng.uniform(0.05, 0.95)))
            b = -m.sum_log_p
            n = m.n
            for p in [0.01, 0.1, 0.3, 0.5, 0.7, 0.9]:
                worst = max(worst, abs(m.B_n(p) - B_ref(p, b, n)))
        assert worst < 1e-9, f"B_n closed form deviates from reference by {worst}"

    def test_B_n_is_valid_cdf(self):
        """``B_n`` must be a proper CDF: nonnegative, monotone, with
        ``B_n(0) = 0`` and ``B_n(1) = 1``."""
        import numpy as np

        from online_cp.martingale import SimpleMixtureMartingale

        rng = np.random.default_rng(2024)
        m = SimpleMixtureMartingale()
        for _ in range(6):
            m.update(float(rng.uniform(0.02, 0.98)))
        assert m.B_n(0.0) == 0.0
        assert abs(m.B_n(1.0) - 1.0) < 1e-12
        prev = 0.0
        for p in np.linspace(0.05, 0.95, 19):
            val = m.B_n(float(p))
            assert val >= prev - 1e-12, f"B_n not monotone at p={p}"
            prev = val

    def test_grows_on_small_p(self):
        from online_cp.martingale import SimpleMixtureMartingale

        m = SimpleMixtureMartingale()
        m.update(0.001)
        assert m.M > 1.0, (
            f"Simple mixture should grow on a small p-value, got M_1 = {m.M}"
        )

    def test_first_step_bet_is_vovk_wang_closed_form(self):
        r"""At $n = 0$ the exposed bet must be the *unconditional* mixture of the
        power betting functions,

        $$f(p) = \int_0^1 \kappa\,p^{\kappa - 1}\,d\kappa
               = \frac{1 - p + p \log p}{p\,(-\log p)^2},$$

        the closed form of Vovk & Wang ("E-values: calibration, combination and
        applications").  This is the $n = 0$ special case of the general bet
        $b_n(p) = M_{n + 1} / M_n$: with an empty product there is no shared
        $\kappa$ to couple the factors, so the capital ratio collapses to $f$.
        For $n \ge 1$ the bet depends on the accumulated
        $b = -\sum_i \log p_i$ and is *not* $f(p)$ (the integral does not
        distribute over the product).
        """
        import math

        import numpy as np

        from online_cp.martingale import SimpleMixtureMartingale

        def f(p):
            L = -math.log(p)
            return (1 - p + p * math.log(p)) / (p * L * L)

        # The bet must be exposed *at construction*, without an update() first.
        m = SimpleMixtureMartingale()
        assert m.n == 0
        for p in [1e-4, 1e-3, 0.01, 0.1, 0.3, 0.5, 0.9]:
            assert np.isclose(float(m.b_n(p)), f(p), rtol=1e-9), (
                f"b_n({p}) = {float(m.b_n(p))} != f({p}) = {f(p)} at n=0"
            )

        # M_1 must equal f(p_1) exactly (single observation, b = -log p).
        for p in [1e-4, 0.01, 0.1, 0.5, 0.9]:
            m1 = SimpleMixtureMartingale()
            m1.update(p)
            assert np.isclose(m1.M, f(p), rtol=1e-9), (
                f"M_1 = {m1.M} != f({p}) = {f(p)}"
            )

    def test_first_step_cdf_is_closed_form(self):
        r"""At $n = 0$ the exposed CDF must be $\int_0^p f = (1 - p) / (-\log p)$.

        Regression guard: ``_compute_logM`` used to short-circuit on ``n == 0``
        and return $\log M_0 = 0$.  That is right for the genuine $M_0 = 1$
        case ($b = 0$), but ``B_n`` evaluates $M_0$ at the *shifted* argument
        $\varnothing + \log p$, where $M_0 = (e^b - 1) / b \ne 1$.  The stale
        guard made ``B_n`` fall back to the identity $B_n(p) = p$.
        """
        import math

        import numpy as np

        from online_cp.martingale import SimpleMixtureMartingale

        m = SimpleMixtureMartingale()
        for p in [0.01, 0.1, 0.3, 0.5, 0.8, 0.95]:
            expected = (1 - p) / (-math.log(p))
            assert np.isclose(float(m.B_n(p)), expected, rtol=1e-9), (
                f"B_n({p}) = {float(m.B_n(p))} != (1-p)/(-log p) = {expected}"
            )
        assert m.B_n(0.0) == 0.0
        assert abs(m.B_n(1.0) - 1.0) < 1e-12

    def test_M0_shifted_argument_formula(self):
        r"""``_compute_logM(0, L)`` must give $\log((e^b - 1)/b)$, $b = -L$.

        $M_0$ is not the constant $1$ once its argument is shifted: $M_0(b) =
        \int_0^1 e^{-b\varepsilon}d\varepsilon = (1 - e^{-b})/b$, and the
        exposed $\exp(b)\,M_0(b_{-\log p}) / M_0(b)$ is what makes $B_n$ exact.
        """
        import math

        import numpy as np

        from online_cp.martingale import SimpleMixtureMartingale

        m = SimpleMixtureMartingale()
        # Genuine M_0 (no observations, unshifted) is 1.
        assert m._compute_logM(0, 0.0) == 0.0
        for b in [0.5, 2.0, 5.0, 20.0]:
            got = math.exp(m._compute_logM(0, -b))
            assert np.isclose(got, (math.exp(b) - 1) / b, rtol=1e-9), (
                f"M_0(b={b}) = {got} != (e^b - 1)/b = {(math.exp(b) - 1) / b}"
            )

    def test_mixture_does_not_factorise(self):
        r"""$\int_0^1 \prod_i f_\kappa(p_i)\,d\kappa \ne \prod_i \int_0^1
        f_\kappa(p_i)\,d\kappa$ for $n \ge 2$.

        Pins down *why* the Vovk--Wang $f(p)$ is only the $n = 0$ bet: the
        simple mixture draws a single shared $\kappa$ for the whole sequence,
        so the factors are coupled and the integral cannot be pulled through
        the product.  (The factored product $\prod_i f(p_i)$ is a *different*,
        also-valid martingale whose bet is memoryless.)
        """
        import math

        import numpy as np

        from online_cp.martingale import SimpleMixtureMartingale

        def f(p):
            L = -math.log(p)
            return (1 - p + p * math.log(p)) / (p * L * L)

        p1, p2 = 0.05, 0.3
        m = SimpleMixtureMartingale()
        m.update(p1)
        m.update(p2)
        assert not np.isclose(m.M, f(p1) * f(p2), rtol=1e-6), (
            "simple mixture wrongly factorises into the product of marginals"
        )
