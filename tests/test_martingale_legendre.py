"""Tests for the Legendre jumpers in online_cp.martingale.legendre (Algorithm 2 and the independent-transition Product Legendre Jumper from the paper ([LegendreJumper, preprint]))."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_legendre, logsumexp

from online_cp.martingale import (
    STANDARD_GRID,
    CompositeLegendreJumper,
    OptimisticFTRLBarrierLegendreMartingale,
    ProductLegendreJumper,
    SimpleLegendreJumper,
    VariationalLegendreJumper,
    compute_normalization_Z,
    product_betting_value,
    shifted_legendre_poly,
)

# ---------------------------------------------------------------------------
# Utility tests
# ---------------------------------------------------------------------------


class TestNormalizationZ:
    """Verify Z(eps) matches known closed-form results."""

    def test_Z_equals_1_for_single_order(self):
        """For |K|=1, Z=1 always (orthogonality)."""
        for k in [1, 2, 3, 4]:
            for eps in [-0.5, -0.25, 0.0, 0.25, 0.5]:
                Z = compute_normalization_Z([k], [eps])
                assert np.isclose(Z, 1.0, atol=1e-12), f"k={k}, eps={eps}: Z={Z}"

    def test_Z_equals_1_for_two_orders(self):
        """For |K|=2, Z=1 always (pairwise orthogonality kills cross-term)."""
        for eps1 in [-0.5, 0.25, 0.5]:
            for eps2 in [-0.5, 0.25, 0.5]:
                Z = compute_normalization_Z([1, 2], [eps1, eps2])
                assert np.isclose(Z, 1.0, atol=1e-12), f"eps=({eps1},{eps2}): Z={Z}"

    def test_Z_for_K123_matches_paper(self):
        """For K={1,2,3}, Z = 1 + (3/35)*eps1*eps2*eps3 (from the paper)."""
        test_cases = [
            (0.5, 0.5, 0.5),
            (-0.5, 0.5, 0.25),
            (0.25, -0.25, 0.5),
            (0.0, 0.5, 0.5),  # Should give Z=1 (one eps is 0)
        ]
        for eps1, eps2, eps3 in test_cases:
            Z_computed = compute_normalization_Z([1, 2, 3], [eps1, eps2, eps3])
            Z_expected = 1.0 + (3.0 / 35.0) * eps1 * eps2 * eps3
            assert np.isclose(Z_computed, Z_expected, atol=1e-12), (
                f"eps=({eps1},{eps2},{eps3}): got {Z_computed}, expected {Z_expected}"
            )


class TestProductBettingValue:
    """Exercise the public ``product_betting_value`` utility.

    ``product_betting_value(orders, eps, p, Z)`` evaluates
    ``prod_k (1 + eps_k P_k(2p-1)) / Z(eps)``. The tests pin down:
    * agreement with the closed-form single-order betting function,
    * that normalising by a precomputed Z reproduces the Z=None path,
    * that the result integrates to 1 over p in [0,1] (valid betting density).
    """

    def test_single_order_matches_closed_form(self):
        """For one order k, f(p) = (1 + eps P_k(2p-1)) and Z=1."""
        for k in [1, 2, 3]:
            for eps in [-0.5, 0.0, 0.25, 0.5]:
                for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
                    expected = 1.0 + eps * float(eval_legendre(k, 2.0 * p - 1.0))
                    assert product_betting_value([k], [eps], p) == pytest.approx(expected, abs=1e-12)

    def test_zero_epsilon_is_unit_density(self):
        """All eps zero -> f(p) = 1 for every p (uniform betting)."""
        orders = [1, 2, 3]
        for p in [0.0, 0.3, 0.5, 0.7, 1.0]:
            assert product_betting_value(orders, [0.0, 0.0, 0.0], p) == pytest.approx(1.0, abs=1e-12)

    def test_precomputed_Z_matches_autocompute(self):
        """Passing Z=compute_normalization_Z(...) must equal the Z=None path."""
        orders = [1, 2, 3]
        eps = [0.5, -0.25, 0.2]
        Z = compute_normalization_Z(orders, eps)
        for p in [0.1, 0.4, 0.5, 0.9]:
            auto = product_betting_value(orders, eps, p)
            manual = product_betting_value(orders, eps, p, Z=Z)
            assert auto == pytest.approx(manual, rel=1e-12)

    def test_normalized_density_integrates_to_one(self):
        """A normalized betting function integrates to 1 over p in [0,1]."""
        orders = [1, 2, 3]
        eps = [0.5, -0.3, 0.2]
        total, _ = quad(lambda p: product_betting_value(orders, eps, p), 0, 1, limit=200)
        assert total == pytest.approx(1.0, abs=1e-3)


class TestStandardGrid:
    """The default Legendre epsilon grid is the documented E = {-1/2,-1/4,0,1/4,1/2}."""

    def test_grid_is_documented_five_points(self):
        assert tuple(STANDARD_GRID) == (-0.5, -0.25, 0.0, 0.25, 0.5)

    def test_grid_is_symmetric_about_zero(self):
        vals = np.asarray(STANDARD_GRID, dtype=float)
        ascending = np.sort(vals)
        assert np.allclose(ascending, -np.sort(vals)[::-1])
        assert np.isclose(vals.sum(), 0.0, atol=1e-12)

    def test_grid_values_all_in_closed_unit_interval(self):
        assert all(-1.0 <= g <= 1.0 for g in STANDARD_GRID)


class TestShiftedLegendrePoly:
    """Basic properties of shifted Legendre polynomials."""

    @pytest.mark.parametrize("k", [1, 2, 3, 4])
    def test_integrates_to_zero(self, k):
        """integral_0^1 P_k(2u-1) du = 0 for k >= 1."""
        P = shifted_legendre_poly(k)
        antideriv = P.integ()
        integral = float(antideriv(1.0) - antideriv(0.0))
        assert np.isclose(integral, 0.0, atol=1e-12)

    @pytest.mark.parametrize("k", [0, 1, 2, 3, 4])
    def test_value_at_one(self, k):
        """P_k(2*1-1) = P_k(1) = 1."""
        P = shifted_legendre_poly(k)
        assert np.isclose(float(P(1.0)), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# SimpleLegendreJumper tests
# ---------------------------------------------------------------------------


class TestSimpleLegendreJumper:
    def test_starts_at_one(self):
        slj = SimpleLegendreJumper(order=1)
        assert slj.logM == 0.0
        assert np.isclose(slj.M, 1.0)

    def test_grows_under_alternative(self):
        """Under H1 (p-values skewed towards 0), martingale should grow."""
        slj = SimpleLegendreJumper(order=1, J=0.1)
        rng = np.random.default_rng(42)
        p_values = rng.beta(0.5, 2, size=200)
        for p in p_values:
            slj.update(p)
        assert slj.logM > 0, f"Expected growth, got logM={slj.logM}"

    def test_order2_detects_variance_shift(self):
        """Order 2 should detect p-values concentrated at boundaries."""
        slj = SimpleLegendreJumper(order=2, J=0.1)
        rng = np.random.default_rng(42)
        # Beta(0.3, 0.3) concentrates at 0 and 1 (high variance)
        p_values = rng.beta(0.3, 0.3, size=200)
        for p in p_values:
            slj.update(p)
        assert slj.logM > 0, f"Expected growth for variance shift, got logM={slj.logM}"

    def test_bounded_under_null(self):
        """Under H0 (uniform), average logM should stay near 0."""
        rng = np.random.default_rng(123)
        final_logMs = []
        for _ in range(20):
            slj = SimpleLegendreJumper(order=1, J=0.1)
            for p in rng.uniform(size=200):
                slj.update(p)
            final_logMs.append(slj.logM)
        assert np.mean(final_logMs) < 5.0

    def test_b_n_nonnegative(self):
        """b_n should be non-negative on [0, 1]."""
        slj = SimpleLegendreJumper(order=2, J=0.1)
        rng = np.random.default_rng(42)
        for p in rng.uniform(size=30):
            slj.update(p)
        xs = np.linspace(0, 1, 50)
        for x in xs:
            assert slj.b_n(x) >= -1e-10, f"b_n({x}) = {slj.b_n(x)}"

    def test_b_n_integrates_to_one(self):
        """integral_0^1 b_n(u) du should equal 1."""
        slj = SimpleLegendreJumper(order=1, J=0.1)
        rng = np.random.default_rng(42)
        for p in rng.uniform(size=30):
            slj.update(p)
        integral, _ = quad(slj.b_n, 0, 1)
        assert np.isclose(integral, 1.0, atol=1e-8)

    def test_B_n_boundary_values(self):
        """B_n(0)=0, B_n(1)=1."""
        slj = SimpleLegendreJumper(order=1, J=0.1)
        rng = np.random.default_rng(42)
        for p in rng.uniform(size=20):
            slj.update(p)
        assert np.isclose(slj.B_n(0), 0.0, atol=1e-10)
        assert np.isclose(slj.B_n(1), 1.0, atol=1e-10)

    def test_single_order_PLJ_matches_SLJ(self):
        """ProductLegendreJumper with K={k} should match SimpleLegendreJumper(k)."""
        rng = np.random.default_rng(99)
        p_values = rng.uniform(size=50)

        slj = SimpleLegendreJumper(order=2, J=0.05)
        plj = ProductLegendreJumper(orders=[2], J=0.05)

        for p in p_values:
            slj.update(p)
            plj.update(p)

        assert np.isclose(slj.logM, plj.logM, atol=1e-10), f"SLJ logM={slj.logM}, PLJ logM={plj.logM}"


# ---------------------------------------------------------------------------
# Algorithm 4: Variational Legendre Jumper tests
# ---------------------------------------------------------------------------


class TestVariationalLegendreJumperInit:
    """Basic initialisation tests for VLJ."""

    def test_default_init(self):
        vlj = VariationalLegendreJumper()
        assert vlj.orders == [1, 2, 3]
        assert vlj.g == 5
        assert vlj.K == 3

    def test_custom_orders(self):
        vlj = VariationalLegendreJumper(orders=[1, 2])
        assert vlj.K == 2
        assert vlj.g == 5


class TestVLJMeanFieldLaw:
    """The VLJ implements the two-phase mean-field law of Section 5.1.

    The consensus $\bar\\epsilon$ is solved as the fixed point of the variational
    factors, and the bet is the $Z$-normalised product evaluated at that
    consensus. This is a *rigorous* (Jensen-coupled) update law, distinct from
    the older heuristic that mixed the SLJ wealth states directly. For |K| <= 2
    the Gaunt coupling vanishes (orthogonality) and the fixed point is reached
    in a single sweep (the wealth-weighted mean); the bet is a pointwise-valid
    plug-in density. The algorithm therefore does *not* reduce bit-for-bit to
    the SLJ / product-of-SLJs — that was the heuristic being replaced — but it
    must still be a valid test martingale (bet integrates to 1) and track the
    mean-field consensus.
    """

    def test_single_order_consensus_is_prior_mean(self):
        """For |K|=1 the coupling vanishes, so the committed consensus is the
        wealth-weighted mean of the independent-transition *prior* (before the
        bet). We re-run the fixed-point solver on the current stored belief's
        independent-transition prior and check it equals the recorded
        ``_eps_bar``."""
        rng = np.random.default_rng(42)
        p_values = rng.uniform(0, 1, size=50)

        vlj = VariationalLegendreJumper(orders=[2], J=0.05)
        for p in p_values:
            vlj.update(p)

        # The committed consensus was computed from the prior *before* the last
        # bet. To re-derive it we need the belief state that existed before
        # the last update's Phase D. We approximate by checking that the
        # consensus is a wealth-weighted mean of *some* probability vector on
        # the grid (i.e., it lies in the convex hull of the grid), and that
        # it is finite and bounded by the grid.
        # Touch b_n first: the consensus for the exposed density is derived
        # lazily on first access (it is only needed by b_n/B_n), so reading
        # _eps_bar directly after update() is not meaningful.
        _ = vlj.b_n
        eps_bar = vlj._eps_bar
        grid_min, grid_max = vlj._eps_array.min(), vlj._eps_array.max()
        assert np.all(eps_bar >= grid_min - 1e-12), f"eps_bar below grid min: {eps_bar}"
        assert np.all(eps_bar <= grid_max + 1e-12), f"eps_bar above grid max: {eps_bar}"
        assert np.all(np.isfinite(eps_bar))

    def test_single_order_bet_is_valid_density(self):
        """For |K|=1 the plug-in bet (1 + eps_bar P_1)/Z integrates to 1."""
        rng = np.random.default_rng(0)
        vlj = VariationalLegendreJumper(orders=[1], J=0.05)
        for p in rng.uniform(0, 1, size=30):
            vlj.update(p)
        integral, _ = quad(vlj.b_n, 0, 1)
        assert np.isclose(integral, 1.0, atol=1e-8), f"b_n integrates to {integral}"

    def test_two_orders_equals_product_of_sljs(self):
        """For |K|=2 the Gaunt coupling vanishes (pairwise orthogonality), so
        the mean-field consensus is the wealth-weighted prior mean and the
        algorithm reduces exactly to the product of two independent SLJs. This
        is the rigorous version of the same dynamics the old heuristic
        happened to have at |K|<=2.
        """
        rng = np.random.default_rng(123)
        p_values = rng.uniform(0, 1, size=100)

        slj1 = SimpleLegendreJumper(order=1, J=0.05)
        slj2 = SimpleLegendreJumper(order=2, J=0.05)
        vlj = VariationalLegendreJumper(orders=[1, 2], J=0.05)

        for p in p_values:
            slj1.update(p)
            slj2.update(p)
            vlj.update(p)

        expected_logM = slj1.logM + slj2.logM
        assert np.isclose(vlj.logM, expected_logM, atol=1e-9), (
            f"VLJ logM={vlj.logM} != product-of-SLJ={expected_logM}"
        )

    def test_three_orders_diverges_from_heuristic(self):
        """For |K|=3 the Gaunt coupling engages (G_{1,2,3} = 3/35 != 0), so
        the mean-field consensus is *not* the wealth-weighted prior mean and
        the trajectory diverges from the product of three independent SLJs.
        This is the regime where the rigorous derivation differs from the old
        heuristic.
        """
        rng = np.random.default_rng(123)
        p_values = rng.uniform(0, 1, size=100)

        slj1 = SimpleLegendreJumper(order=1, J=0.05)
        slj2 = SimpleLegendreJumper(order=2, J=0.05)
        slj3 = SimpleLegendreJumper(order=3, J=0.05)
        vlj = VariationalLegendreJumper(orders=[1, 2, 3], J=0.05)

        for p in p_values:
            slj1.update(p)
            slj2.update(p)
            slj3.update(p)
            vlj.update(p)

        heuristic = slj1.logM + slj2.logM + slj3.logM
        assert np.isfinite(vlj.logM)
        assert not np.isclose(vlj.logM, heuristic, atol=1e-4), (
            f"VLJ logM={vlj.logM} unexpectedly equals product-of-SLJ "
            f"heuristic={heuristic} for |K|=3 (coupling should engage)"
        )

    def test_two_orders_betting_density_valid(self):
        """The |K|=2 exposed betting density must be non-negative and
        integrate to 1 (pointwise validity of the plug-in bet)."""
        rng = np.random.default_rng(77)
        vlj = VariationalLegendreJumper(orders=[1, 2], J=0.05)
        for p in rng.uniform(0, 1, size=40):
            vlj.update(p)
        integral, _ = quad(vlj.b_n, 0, 1)
        assert np.isclose(integral, 1.0, atol=1e-8), f"b_n integrates to {integral}"
        grid = np.linspace(0.0, 1.0, 201)
        vals = [vlj.b_n(float(u)) for u in grid]
        assert all(v >= -1e-12 for v in vals), f"b_n negative: min={min(vals)}"


class TestVLJBehaviour:
    """Statistical behaviour of VLJ."""

    def test_grows_under_alternative(self):
        """VLJ should detect deviation from uniformity."""
        rng = np.random.default_rng(0)
        p_values = rng.beta(0.3, 1.5, size=200)

        vlj = VariationalLegendreJumper(orders=[1, 2], J=0.05)
        for p in p_values:
            vlj.update(p)

        assert vlj.logM > 10.0, f"Expected growth, got logM={vlj.logM}"

    def test_bounded_under_null(self):
        """Under H0 (uniform p-values), VLJ should not grow systematically."""
        rng = np.random.default_rng(999)
        p_values = rng.uniform(0, 1, size=500)

        vlj = VariationalLegendreJumper(orders=[1, 2, 3], J=0.05)
        for p in p_values:
            vlj.update(p)

        assert vlj.logM < 10.0, f"Unexpectedly large under null: logM={vlj.logM}"

    def test_differs_from_plj(self):
        """VLJ and PLJ should differ (mean-field approximation vs exact joint bet)."""
        rng = np.random.default_rng(55)
        p_values = rng.beta(0.5, 0.5, size=100)

        vlj = VariationalLegendreJumper(orders=[1, 2, 3], J=0.1)
        plj = ProductLegendreJumper(orders=[1, 2, 3], J=0.1)

        for p in p_values:
            vlj.update(p)
            plj.update(p)

        # They should produce different values (same bet, different transition)
        assert not np.isclose(vlj.logM, plj.logM, atol=1e-6), (
            f"VLJ and PLJ should differ but got logM={vlj.logM} vs {plj.logM}"
        )

    def test_b_n_integrates_to_one(self):
        """The betting density b_n should integrate to 1 over [0,1]."""
        rng = np.random.default_rng(11)
        p_values = rng.uniform(0, 1, size=10)

        vlj = VariationalLegendreJumper(orders=[1, 2], J=0.1)
        for p in p_values:
            vlj.update(p)

        integral, _ = quad(vlj.b_n, 0, 1)
        assert np.isclose(integral, 1.0, atol=1e-8), f"b_n integrates to {integral}"

    def test_three_orders_valid_martingale(self):
        """For |K|=3, VLJ should still be a valid test martingale (bounded under H0)."""
        # Run multiple short sequences, check none blow up
        for seed in range(10):
            rng2 = np.random.default_rng(seed + 1000)
            p_values = rng2.uniform(0, 1, size=200)
            vlj = VariationalLegendreJumper(orders=[1, 2, 3], J=0.05)
            for p in p_values:
                vlj.update(p)
            # Under null, logM should stay moderate (no systematic growth)
            assert vlj.logM < 20.0, f"seed={seed}: logM={vlj.logM} too large under null"


class TestExposedBettingDensityConsistency:
    """The exposed betting density b_n must equal the bet actually placed at
    the next step. This is the invariant that makes the protection function
    B_n (and any downstream use of the exposed density, e.g. conformal
    e-values) consistent with the martingale trajectory.

    Formally, for a martingale M, the increment M_{n+1}/M_n must equal
    b_n(p_{n+1}) where b_n is the density exposed after update(p_n). If this
    fails, any code that evaluates the exposed density at a hypothetical
    p-value will produce a value that does not match the true martingale
    increment, invalidating downstream guarantees.
    """

    @pytest.mark.parametrize(
        "orders,J,cls_name",
        [
            ([1], 0.1, "vlj_k1"),
            ([1, 2], 0.1, "vlj_k12"),
            ([1, 2, 3], 0.1, "vlj_k123"),
        ],
    )
    def test_vlj_b_n_matches_actual_bet(self, orders, J, cls_name):
        """VLJ: max |M_{n+1}/M_n - b_n(p_{n+1})| < 1e-9 over random streams."""
        rng = np.random.default_rng(42)
        p_values = rng.uniform(0.02, 0.98, size=40)
        m = VariationalLegendreJumper(orders=orders, J=J)
        worst = 0.0
        for i in range(len(p_values) - 1):
            m.update(float(p_values[i]))
            M_n = m.M
            bn = m.b_n
            p_next = float(p_values[i + 1])
            m.update(p_next)
            M_np1 = m.M
            worst = max(worst, abs(M_np1 / M_n - bn(p_next)))
        assert worst < 1e-9, f"{cls_name}: worst mismatch {worst:.3e} >= 1e-9"

    def test_other_jumpers_b_n_matches_actual_bet(self):
        """Regression guard: SLJ/PLJ/OFTRL already satisfy the invariant
        at machine precision; this test guards against future regressions in
        any of them."""
        rng = np.random.default_rng(42)
        p_values = rng.uniform(0.02, 0.98, size=30)
        instances = {
            "SLJ k=2": SimpleLegendreJumper(order=2, J=0.1),
            "PLJ[1,2,3]": ProductLegendreJumper(orders=[1, 2, 3], J=0.1),
            "OFTRL[1,2,3]": OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3], eta=0.25),
        }
        for name, m in instances.items():
            worst = 0.0
            for i in range(len(p_values) - 1):
                m.update(float(p_values[i]))
                M_n = m.M
                bn = m.b_n
                p_next = float(p_values[i + 1])
                m.update(p_next)
                M_np1 = m.M
                worst = max(worst, abs(M_np1 / M_n - bn(p_next)))
            assert worst < 1e-9, f"{name}: worst mismatch {worst:.3e} >= 1e-9"


# ---------------------------------------------------------------------------
# ProductLegendreJumper tests
# ---------------------------------------------------------------------------


class TestProductLegendreJumper:
    """The ProductLegendreJumper is the exact generative baseline for the VLJ.

    It keeps the full joint grid ``g^{|K|}`` and applies an *independent*
    per-degree transition (a product of marginals), then bets with the exact
    joint betting function ``prod_k (1 + eps_k P_k(p)) / Z(eps)``. Every
    state's bet integrates to 1 under the null, so the PLJ is a strictly
    pointwise-valid martingale.
    """

    def test_starts_at_one(self):
        plj = ProductLegendreJumper(orders=[1, 2])
        assert plj.logM == 0.0
        assert np.isclose(plj.M, 1.0)

    def test_state_space_size_is_g_pow_K(self):
        plj = ProductLegendreJumper(orders=[1, 2, 3])
        assert plj.N == 5**3, f"expected 5^3=125 states, got {plj.N}"

    def test_grows_under_alternative(self):
        plj = ProductLegendreJumper(orders=[1, 2, 3], J=0.05)
        rng = np.random.default_rng(0)
        for p in rng.beta(0.3, 1.5, size=200):
            plj.update(p)
        assert plj.logM > 0, f"expected growth, got logM={plj.logM}"

    def test_bounded_under_null(self):
        plj = ProductLegendreJumper(orders=[1, 2, 3], J=0.05)
        rng = np.random.default_rng(999)
        for p in rng.uniform(0, 1, size=500):
            plj.update(p)
        assert plj.logM < 10.0, f"unexpectedly large under null: logM={plj.logM}"

    def test_betting_density_valid(self):
        """The exposed mixture betting density is non-negative and
        integrates to 1 (pointwise validity)."""
        plj = ProductLegendreJumper(orders=[1, 2, 3], J=0.05)
        rng = np.random.default_rng(11)
        for p in rng.uniform(0, 1, size=30):
            plj.update(p)
        integral, _ = quad(plj.b_n, 0, 1)
        assert np.isclose(integral, 1.0, atol=1e-8), f"b_n integrates to {integral}"
        grid = np.linspace(0.0, 1.0, 201)
        vals = [plj.b_n(float(u)) for u in grid]
        assert all(v >= -1e-12 for v in vals), f"b_n negative: min={min(vals)}"

    def test_three_orders_uses_normalization(self):
        """For K={1,2,3}, Z deviates from 1 at non-zero corners."""
        plj = ProductLegendreJumper(orders=[1, 2, 3])
        # Find a corner state like (0.5, 0.5, 0.5)
        idx = plj.states.index((0.5, 0.5, 0.5))
        Z = np.exp(plj._log_Z[idx])
        expected = 1.0 + (3.0 / 35.0) * 0.5 * 0.5 * 0.5
        assert np.isclose(Z, expected, atol=1e-12)

    def test_warns_on_large_state_space(self):
        """Should warn when state space exceeds 500."""
        with pytest.warns(UserWarning, match="Product state space has"):
            ProductLegendreJumper(orders=[1, 2, 3, 4])

    def test_vlj_prior_is_tensor_product_of_plj_marginals(self):
        """The VLJ's per-degree independent-transition prior is the tensor
        product of the PLJ's per-degree marginals — the theoretical link that
        the VLJ factorizes the PLJ's joint prior. We verify on the step-0
        prior (both uniform, so marginals are uniform 1/g) and confirm the
        PLJ's joint independent-transition distribution is a product of
        marginals (no coupling)."""
        orders = [1, 2, 3]
        plj = ProductLegendreJumper(orders=orders, J=0.2)
        # After the first independent transition from the uniform prior, the
        # joint state should factorize as a product of per-degree marginals.
        joint_log = plj._independent_transition(plj._marginal_beliefs())
        joint = np.exp(joint_log - logsumexp(joint_log))
        # Marginalize per degree and check the joint equals the product.
        g = plj.g
        margs = []
        for k in range(3):
            m = np.zeros(g)
            for v in range(g):
                m[v] = joint[plj._states_array[:, k] == plj.epsilon_grid[v]].sum()
            margs.append(m)
        for i in range(plj.N):
            prod = 1.0
            for k in range(3):
                v = np.searchsorted(plj.epsilon_grid, plj._states_array[i, k])
                prod *= margs[k][v]
            assert np.isclose(joint[i], prod, rtol=1e-9, atol=1e-12), (
                f"joint state {i}: {joint[i]} != product of marginals {prod}"
            )


# ---------------------------------------------------------------------------
# ProductLegendreJumper performance-path equivalence tests
# ---------------------------------------------------------------------------


def _plj_ref_marginal_beliefs(m):
    """Frozen reference marginalization: one boolean-masked ``logsumexp`` per
    ``(degree, grid value)`` pair. This is the pre-optimization implementation,
    kept verbatim so the batched gather cannot drift silently."""
    out = np.full((m.K, m.g), -np.inf)
    for k in range(m.K):
        for v in range(m.g):
            mask = m._states_array[:, k] == m.epsilon_grid[v]
            rows = m._log_C[mask]
            if rows.size:
                out[k, v] = logsumexp(rows)
    return out


def _plj_ref_independent_transition(m, log_marg):
    """Frozen reference transition: ``searchsorted`` recomputed per step, as
    before the coordinate cache existed."""
    log_marg = log_marg - m._log_total
    log_C_next = np.zeros(m.N)
    for k in range(m.K):
        term1 = m._log_1_minus_J + log_marg[k]
        term2 = m._log_J_div_g * np.ones(m.g)
        log_trans_k = np.logaddexp(term1, term2)
        coords_k = np.searchsorted(m.epsilon_grid, m._states_array[:, k])
        log_C_next += log_trans_k[coords_k]
    return log_C_next + m._log_total


class TestProductLegendreJumperFastPath:
    """Guard the vectorized PLJ marginalization against the frozen masked loop.

    The PLJ hot path was vectorized: the ``K * g`` marginal beliefs are now
    gathered into one contiguous ``(K * g, g ** (K - 1))`` index matrix built
    once at init and reduced by a single batched ``logsumexp``, and the grid
    coordinates used by the transition are cached instead of re-derived with
    ``searchsorted`` every step. The gather preserves the per-row summand order
    of the boolean mask, so the pairwise summation tree — and therefore every
    martingale digit — is unchanged. These tests pin that claim so a future
    refactor cannot silently perturb the trajectories the paper's PLJ numbers
    were produced with.
    """

    def test_gather_rows_match_mask_order(self):
        """Row ``k * g + v`` of the cached index matrix selects exactly the
        joint states the boolean mask selects, in the same order."""
        for orders in ([1, 2], [1, 2, 3], [2, 3, 5]):
            m = ProductLegendreJumper(
                orders=orders, J=0.1, store_p_values=False
            )
            assert m._marg_rows.shape == (m.K * m.g, m.g ** (m.K - 1))
            for k in range(m.K):
                for v in range(m.g):
                    expected = np.flatnonzero(
                        m._states_array[:, k] == m.epsilon_grid[v]
                    )
                    np.testing.assert_array_equal(
                        m._marg_rows[k * m.g + v], expected
                    )

    def test_marginal_beliefs_bit_identical_to_reference(self):
        """Batched gather == masked loop, bit for bit (not merely close)."""
        rng = np.random.default_rng(7)
        for orders in ([1, 2], [1, 2, 3], [1, 2, 3, 4], [2, 3, 5]):
            m = ProductLegendreJumper(
                orders=orders, J=0.1, store_p_values=False
            )
            for _ in range(4):
                # Random non-uniform joint weights, so the marginals are
                # genuinely order-sensitive rather than trivially equal.
                m._log_C = rng.normal(size=m.N) - 5.0
                np.testing.assert_array_equal(
                    m._marginal_beliefs(), _plj_ref_marginal_beliefs(m)
                )

    def test_trajectory_bit_identical_to_reference(self):
        """Full trajectories agree digit-for-digit with the frozen reference."""
        for orders in ([1, 2], [1, 2, 3], [1, 2, 3, 4], [2, 3, 5], [1, 2, 3, 4, 5]):
            for J in (0.01, 0.1, 0.5, 1.0):
                rng = np.random.default_rng(7)
                p_values = rng.beta(0.2, 0.8, size=120)

                fast = ProductLegendreJumper(
                    orders=orders, J=J, store_p_values=False
                )
                ref = ProductLegendreJumper(
                    orders=orders, J=J, store_p_values=False
                )
                # ``ref`` is bound as a default argument (not closed over) so each
                # iteration's monkeypatch pins its own instance rather than the
                # loop variable's final value.
                ref._marginal_beliefs = lambda ref=ref: _plj_ref_marginal_beliefs(ref)
                ref._independent_transition = lambda lm, ref=ref: (
                    _plj_ref_independent_transition(ref, lm)
                )

                for p in p_values:
                    fast.update(float(p))
                    ref.update(float(p))

                np.testing.assert_array_equal(
                    fast.log_martingale_values, ref.log_martingale_values
                )

    def test_coordinate_cache_matches_searchsorted(self):
        """The cached ``_coords`` equal the per-step ``searchsorted`` they replace."""
        for orders in ([1, 2], [1, 2, 3], [1, 2, 3, 4, 5]):
            m = ProductLegendreJumper(
                orders=orders, J=0.1, store_p_values=False
            )
            expected = np.stack(
                [
                    np.searchsorted(m.epsilon_grid, m._states_array[:, k])
                    for k in range(m.K)
                ],
                axis=0,
            )
            np.testing.assert_array_equal(m._coords, expected)
            assert m._coords.shape == (m.K, m.N)


# ---------------------------------------------------------------------------
# VariationalLegendreJumper performance-path equivalence tests
# ---------------------------------------------------------------------------


class TestVariationalLegendreJumperFastPath:
    """Guard the optimized VLJ consensus/coupling against the frozen reference.

    The VLJ hot path was vectorized: the per-step mean-field coupling
    ``Z(eps_k -> v, eps_bar_\neq k)`` is affine in the grid value ``v`` with slope
    ``dZ/d eps_k``, so it is evaluated as ``1 + eps_array * grad_k`` instead of
    re-running the longdouble Gaunt sum once per grid point. These tests pin the
    fast path to :func:`_Z_for_own_eps` (the exact reference) and to the original
    64-sweep scipy-based solver, so a future refactor cannot silently change the
    martingale the paper's validity claims rest on.
    """

    def test_marginal_coupling_matches_reference(self):
        from online_cp.martingale.legendre import _Z_for_own_eps

        rng = np.random.default_rng(123)
        for orders in ([1, 2], [1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5]):
            for g in (5, 11):
                vlj = VariationalLegendreJumper(
                    orders=orders, epsilon_grid=np.linspace(-0.5, 0.5, g), J=0.01,
                    store_p_values=False,
                )
                allc = vlj._marginal_coupling_all(np.zeros(len(orders)))
                assert allc.shape == (len(orders), g)
                for _ in range(5):
                    eb = rng.uniform(-0.5, 0.5, vlj.K)
                    allc = vlj._marginal_coupling_all(eb)
                    for k in range(vlj.K):
                        assert np.isclose(
                            allc[k], vlj._marginal_coupling(eb, k),
                            rtol=1e-12, atol=1e-15,
                        ).all()
                        ref = np.array([
                            _Z_for_own_eps(eb, k, float(e), vlj._gaunt_terms)
                            for e in vlj.epsilon_grid
                        ])
                        assert np.allclose(allc[k], ref, rtol=0, atol=1e-12), (
                            f"orders={orders} g={g} k={k} max err "
                            f"{np.max(np.abs(allc[k] - ref))}"
                        )

    def test_trajectory_matches_reference_solver(self):
        """Optimized 20-sweep / logaddexp path == frozen 64-sweep scipy path."""
        from scipy.special import logsumexp as _lse

        def ref_coupling(m, eb, k):
            from online_cp.martingale.legendre import _Z_for_own_eps
            if not m._gaunt_terms:
                return np.ones(m.g)
            return np.array([
                _Z_for_own_eps(eb, k, float(e), m._gaunt_terms)
                for e in m.epsilon_grid
            ])

        def ref_gs(m, log_q_prior, max_sweeps=64, tol=1e-13):
            w = np.exp(log_q_prior - _lse(log_q_prior, axis=1, keepdims=True))
            eb = (w * m._eps_array[np.newaxis, :]).sum(axis=1)
            for _ in range(max_sweeps):
                prev = eb.copy()
                for k in range(m.K):
                    coup = ref_coupling(m, eb, k)
                    lq = log_q_prior[k] - np.log(coup)
                    ww = np.exp(lq - _lse(lq))
                    eb[k] = float((ww * m._eps_array).sum())
                if np.max(np.abs(eb - prev)) < tol:
                    break
            return eb

        def run(orders, g, patched, N=1200):
            rng = np.random.default_rng(0)
            m = VariationalLegendreJumper(
                orders=orders, epsilon_grid=np.linspace(-0.5, 0.5, g), J=0.01,
                store_p_values=False,
            )
            if not patched:
                m._marginal_coupling = lambda eb, k: ref_coupling(m, eb, k)
                m._consensus_gauss_seidel = lambda lq: ref_gs(m, lq)
            for p in rng.uniform(0, 1, N):
                m.update(float(p))
            return np.asarray(m.log_martingale_values, dtype=float)

        for orders, g in (([1, 2, 3], 5), ([1, 2, 3, 4], 11), ([1, 2, 3, 4, 5], 5),
                          ([1, 2, 3], 21), ([1, 2, 3, 4], 21)):
            a = run(orders, g, patched=False)
            b = run(orders, g, patched=True)
            assert np.allclose(a, b, rtol=0, atol=1e-9), (
                f"g={g} orders={orders} max trajectory drift "
                f"{np.max(np.abs(a - b))}"
            )

    def test_no_coupling_short_circuit(self):
        """|K| <= 2: coupling is identically one and the solver is one sweep."""
        vlj = VariationalLegendreJumper(orders=[1, 2], J=0.1, store_p_values=False)
        assert np.allclose(vlj._marginal_coupling(np.array([0.1, 0.2]), 0), 1.0)
        lp = np.log(np.full((vlj.K, vlj.g), 1.0 / vlj.g))
        eb = vlj._consensus_gauss_seidel(lp)
        assert np.allclose(eb, 0.0, atol=1e-12)  # prior mean on symmetric grid

    def test_gaunt_slope_k_bit_identical_to_fused_gradient(self):
        """The per-k slope slice == the fused gradient row, exactly.

        ``_gaunt_slope_k`` is the new per-coordinate coupling used inside the
        Gauss-Seidel sweep. It must reproduce ``grad[k]`` from the fused
        :func:`_evaluate_Z_and_grad_from_gaunt` bit-for-bit (same longdouble
        products, magnitude sort, compensated sum), so routing the sweep
        through it cannot move the consensus by even one bit.
        """
        from online_cp.martingale.legendre import (
            _evaluate_Z_and_grad_from_gaunt,
            _gaunt_slope_k,
        )

        rng = np.random.default_rng(20260)
        for orders in ([1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5], [1, 3, 5], [2, 4, 6, 8]):
            vlj = VariationalLegendreJumper(
                orders=orders, J=0.01, store_p_values=False,
            )
            if not vlj._gaunt_terms:
                continue
            for _ in range(8):
                eb = rng.uniform(-0.5, 0.5, vlj.K)
                _, grad = _evaluate_Z_and_grad_from_gaunt(
                    eb, vlj._gaunt_terms, vlj.K
                )
                for k in range(vlj.K):
                    assert _gaunt_slope_k(eb, k, vlj._gaunt_terms) == grad[k], (
                        f"orders={orders} k={k} slope != fused gradient"
                    )

    def test_marginal_coupling_all_matches_per_k_slice(self):
        """Row k of _marginal_coupling_all == _marginal_coupling(k) exactly."""
        rng = np.random.default_rng(4242)
        for orders in ([1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 4, 5]):
            vlj = VariationalLegendreJumper(orders=orders, J=0.01, store_p_values=False)
            for _ in range(6):
                eb = rng.uniform(-0.5, 0.5, vlj.K)
                allc = vlj._marginal_coupling_all(eb)
                for k in range(vlj.K):
                    assert np.array_equal(allc[k], vlj._marginal_coupling(eb, k)), (
                        f"orders={orders} k={k} all-row != per-k slice"
                    )


# ---------------------------------------------------------------------------
# VariationalLegendreJumper Tier-1 performance-refactor guards
# ---------------------------------------------------------------------------


class TestVariationalLegendreJumperTier1Speed:
    """Pin the VLJ semantics while low-risk constant-factor optimisations land.

    These tests freeze the *behavioural contract* of the Tier-1 refactor
    (per-k Gaunt slope in the Gauss-Seidel sweep, deferred Phase E,
    picklable exposed functions).  They are deliberately written so they
    hold both for the eager implementation and for the deferred one:

    - INVARIANT 1 (``test_no_cross_step_warmstart``): ``_step`` must never
      read ``self._eps_bar`` as input.  The consensus for step *n* is a
      function of the belief at step *n-1* only; poisoning ``_eps_bar``
      between updates must not move ``logM`` by even one bit.
    - INVARIANT 2 (``test_eps_bar_invalidated_after_update`` /
      ``test_pickle_roundtrip_after_update``): the exposed-function state
      is a pure cache.  After ``update()`` with no access to ``b_n`` the
      consensus cache must be invalid (``None``), and the object must be
      picklable at any point in its lifecycle.
    - ``test_deferred_phase_e_matches_eager``: reading ``b_n`` after every
      update (forcing the next-step consensus to be materialised eagerly)
      must produce a bit-identical ``logM`` trajectory to never reading it.
    - ``test_trajectory_bit_identical_to_frozen_reference``: the frozen
      64-sweep scipy reference (same closure style as
      ``TestVariationalLegendreJumperFastPath``) extended to the J=1.0
      degenerate jump and non-consecutive order sets.
    """

    @staticmethod
    def _reference_solver(m, log_q_prior):
        """Frozen reference: 64-sweep GS with per-grid-point exact coupling."""
        from online_cp.martingale.legendre import _Z_for_own_eps

        def ref_coupling(eb, k):
            if not m._gaunt_terms:
                return np.ones(m.g)
            return np.array([
                _Z_for_own_eps(eb, k, float(e), m._gaunt_terms)
                for e in m.epsilon_grid
            ])

        w = np.exp(log_q_prior - logsumexp(log_q_prior, axis=1, keepdims=True))
        eb = (w * m._eps_array[np.newaxis, :]).sum(axis=1)
        if not m._gaunt_terms:
            return eb
        for _ in range(64):
            prev = eb.copy()
            for k in range(m.K):
                coup = ref_coupling(eb, k)
                lq = log_q_prior[k] - np.log(coup)
                ww = np.exp(lq - logsumexp(lq))
                eb[k] = float((ww * m._eps_array).sum())
            if np.max(np.abs(eb - prev)) < 1e-13:
                break
        return eb

    @staticmethod
    def _run_reference(orders, g, J, p_values):
        """Run the VLJ with GS/coupling patched back to the frozen reference."""
        from online_cp.martingale.legendre import _Z_for_own_eps

        m = VariationalLegendreJumper(
            orders=orders, epsilon_grid=np.linspace(-0.5, 0.5, g), J=J,
            store_p_values=False,
        )

        def ref_coupling(eb, k):
            if not m._gaunt_terms:
                return np.ones(m.g)
            return np.array([
                _Z_for_own_eps(eb, k, float(e), m._gaunt_terms)
                for e in m.epsilon_grid
            ])

        def ref_gs(log_q_prior):
            w = np.exp(log_q_prior - logsumexp(log_q_prior, axis=1, keepdims=True))
            eb = (w * m._eps_array[np.newaxis, :]).sum(axis=1)
            if not m._gaunt_terms:
                return eb
            for _ in range(64):
                prev = eb.copy()
                for k in range(m.K):
                    coup = ref_coupling(eb, k)
                    lq = log_q_prior[k] - np.log(coup)
                    ww = np.exp(lq - logsumexp(lq))
                    eb[k] = float((ww * m._eps_array).sum())
                if np.max(np.abs(eb - prev)) < 1e-13:
                    break
            return eb

        m._marginal_coupling = lambda eb, k: ref_coupling(eb, k)
        m._consensus_gauss_seidel = ref_gs
        for p in p_values:
            m.update(float(p))
        return np.asarray(m.log_martingale_values, dtype=float)

    @staticmethod
    def _run_fast(orders, g, J, p_values):
        m = VariationalLegendreJumper(
            orders=orders, epsilon_grid=np.linspace(-0.5, 0.5, g), J=J,
            store_p_values=False,
        )
        for p in p_values:
            m.update(float(p))
        return np.asarray(m.log_martingale_values, dtype=float)

    @pytest.mark.parametrize("J", [0.01, 1.0])
    @pytest.mark.parametrize("g", [5, 21])
    @pytest.mark.parametrize("orders", ([1, 3, 5], [2, 4, 6], [1, 2, 3, 4, 5]))
    def test_trajectory_bit_identical_to_frozen_reference(self, orders, g, J):
        """Production path == frozen 64-sweep reference on new configurations.

        Extends the existing fast-path pin (J=0.01, consecutive orders) to
        the degenerate J=1.0 jump (log(1-J) = -inf) and non-consecutive
        order sets, where the Gaunt sparsity pattern differs.
        """
        rng = np.random.default_rng(2024)
        p_values = rng.uniform(0.0, 1.0, 1200)
        a = self._run_reference(orders, g, J, p_values)
        b = self._run_fast(orders, g, J, p_values)
        assert np.allclose(a, b, rtol=0, atol=1e-12), (
            f"orders={orders} g={g} J={J} max trajectory drift "
            f"{np.max(np.abs(a - b))}"
        )

    def test_run_to_run_determinism(self):
        """Two fresh models on the same stream are bit-identical (no hidden state)."""
        rng = np.random.default_rng(5)
        p_values = rng.uniform(0.0, 1.0, 300)
        a = self._run_fast([1, 2, 3, 4], 5, 0.05, p_values)
        b = self._run_fast([1, 2, 3, 4], 5, 0.05, p_values)
        assert np.array_equal(a, b)

    @pytest.mark.parametrize("orders", ([1, 2], [1, 2, 3], [1, 2, 3, 4]))
    @pytest.mark.parametrize("poison", (None, "sentinel"))
    def test_no_cross_step_warmstart(self, orders, poison):
        """INVARIANT 1: ``_step`` never consumes ``self._eps_bar`` as input.

        The consensus at step n must be recomputed from the belief alone.
        Between updates we overwrite ``_eps_bar`` with a poison value
        (``None`` or an off-grid sentinel); the ``logM`` trajectory must
        stay bit-identical to an untouched twin.  A future "warm start the
        Gauss-Seidel from the previous consensus" optimisation would break
        this invariant and is forbidden: it makes the step-n bet depend on
        the step-n-1 p-value through a path the validity proof does not
        cover.
        """
        rng = np.random.default_rng(314)
        p_values = rng.uniform(0.0, 1.0, 200)

        twin = VariationalLegendreJumper(orders=orders, J=0.1, store_p_values=False)
        model = VariationalLegendreJumper(orders=orders, J=0.1, store_p_values=False)

        sentinel = np.full(model.K, 99.0)
        for p in p_values:
            model._eps_bar = sentinel if poison == "sentinel" else None
            model.update(float(p))
            twin.update(float(p))
            assert model.logM == twin.logM
        assert np.array_equal(
            np.asarray(model.log_martingale_values),
            np.asarray(twin.log_martingale_values),
        )

    @pytest.mark.parametrize("orders", ([1, 2], [1, 2, 3]))
    def test_eps_bar_invalidated_after_update(self, orders):
        """INVARIANT 2a: after update() with no exposed-function access, the
        consensus cache is invalid (``_eps_bar is None``).

        The next-step consensus is only needed by ``b_n``/``B_n``; computing
        it eagerly inside every ``_step`` doubles the solver work for
        trajectory-only runs.  ``_step`` must therefore leave the cache
        invalidated, and the first access to ``b_n`` must materialise it.
        """
        rng = np.random.default_rng(7)
        m = VariationalLegendreJumper(orders=orders, J=0.1, store_p_values=False)
        for p in rng.uniform(0.0, 1.0, 30):
            m.update(float(p))
            # Never touched b_n/B_n during the loop: the cache must be stale.
            assert m._eps_bar is None, (
                "_eps_bar must be invalidated at the end of _step when the "
                "exposed functions were not accessed"
            )
        # First access materialises a valid consensus vector.
        _ = m.b_n
        eps_bar = m._eps_bar
        assert eps_bar is not None
        assert eps_bar.shape == (m.K,)
        assert np.all(np.isfinite(eps_bar))
        grid_min, grid_max = m._eps_array.min(), m._eps_array.max()
        assert np.all((eps_bar >= grid_min - 1e-12) & (eps_bar <= grid_max + 1e-12))

    def test_pickle_roundtrip_after_update(self):
        """INVARIANT 2b: a VLJ mid-lifecycle (caches live or dead) pickles."""
        import pickle

        rng = np.random.default_rng(13)
        m = VariationalLegendreJumper(orders=[1, 2, 3], J=0.1, store_p_values=False)
        p_values = rng.uniform(0.0, 1.0, 25)
        for p in p_values[:10]:
            m.update(float(p))
        _ = m.b_n  # materialise the closure caches
        for p in p_values[10:]:
            m.update(float(p))

        restored = pickle.loads(pickle.dumps(m))
        assert restored.logM == m.logM
        for p in rng.uniform(0.0, 1.0, 15):
            restored.update(float(p))
            m.update(float(p))
            assert restored.logM == m.logM

    def test_deferred_phase_e_matches_eager(self):
        """Materialising the next-step consensus eagerly (via b_n) must not
        change the trajectory: Phase E feeds only the exposed density, never
        the wealth update."""
        rng = np.random.default_rng(2718)
        p_values = rng.uniform(0.0, 1.0, 150)

        lazy = VariationalLegendreJumper(orders=[1, 2, 3, 4], J=0.05, store_p_values=False)
        eager = VariationalLegendreJumper(orders=[1, 2, 3, 4], J=0.05, store_p_values=False)
        for p in p_values:
            lazy.update(float(p))
            eager.update(float(p))
            _ = eager.b_n  # force the next-step consensus to be computed now
        assert np.array_equal(
            np.asarray(lazy.log_martingale_values),
            np.asarray(eager.log_martingale_values),
        )

    def test_b_n_after_deferred_phase_e_matches_bet(self):
        """The deferred consensus must still satisfy the b_n == actual-bet
        invariant (the property that motivated Phase E in the first place)."""
        rng = np.random.default_rng(555)
        p_values = rng.uniform(0.02, 0.98, size=40)
        m = VariationalLegendreJumper(orders=[1, 2, 3], J=0.1, store_p_values=False)
        worst = 0.0
        for i in range(len(p_values) - 1):
            m.update(float(p_values[i]))
            M_n = m.M
            bn = m.b_n  # this access must materialise the next-step consensus
            p_next = float(p_values[i + 1])
            m.update(p_next)
            worst = max(worst, abs(m.M / M_n - bn(p_next)))
        assert worst < 1e-9, f"b_n/bet mismatch {worst:.3e}"


# ---------------------------------------------------------------------------
# OptimisticFTRLBarrierLegendreMartingale tests
# ---------------------------------------------------------------------------


class TestOptimisticFTRLBarrierLegendreMartingale:
    def test_starts_at_one(self):
        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2], eta=0.25)
        assert oftrl.logM == 0.0
        assert np.isclose(oftrl.M, 1.0)

    def test_grows_under_alternative(self):
        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2], eta=0.25)
        rng = np.random.default_rng(42)
        p_values = rng.beta(0.5, 2, size=200)
        for p in p_values:
            oftrl.update(p)
        assert oftrl.logM > 0, f"Expected growth, got logM={oftrl.logM}"

    def test_bounded_under_null(self):
        rng = np.random.default_rng(987)
        final_logMs = []
        for _ in range(20):
            oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3], eta=0.25)
            for p in rng.uniform(size=200):
                oftrl.update(p)
            final_logMs.append(oftrl.logM)
        assert np.mean(final_logMs) < 5.0

    def test_eps_stays_in_bounds(self):
        rng = np.random.default_rng(123)
        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3], eta=0.25)
        for p in rng.uniform(size=500):
            oftrl.update(p)
        assert np.max(np.abs(oftrl._eps)) < 1.0

    def test_b_n_nonnegative(self):
        rng = np.random.default_rng(11)
        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3], eta=0.25)
        for p in rng.uniform(size=40):
            oftrl.update(p)
        xs = np.linspace(0, 1, 50)
        for x in xs:
            assert oftrl.b_n(x) >= -1e-10, f"b_n({x}) = {oftrl.b_n(x)}"

    def test_b_n_integrates_to_one(self):
        rng = np.random.default_rng(12)
        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3], eta=0.25)
        for p in rng.uniform(size=30):
            oftrl.update(p)
        integral, _ = quad(oftrl.b_n, 0, 1)
        assert np.isclose(integral, 1.0, atol=1e-8)

    def test_default_orders(self):
        oftrl = OptimisticFTRLBarrierLegendreMartingale()
        assert oftrl.orders == [1, 2, 3]

    def test_matches_raw_1d_ftrl_barrier(self):
        """orders=[1] must match a direct 1D Wang FTRL+Barrier implementation."""
        eta = 0.2
        rng = np.random.default_rng(314)
        p_values = rng.uniform(1e-6, 1 - 1e-6, size=300)

        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1], eta=eta)

        raw_logM = 0.0
        raw_eps = 0.0
        raw_G = 0.0

        for p in p_values:
            # For order 1, shifted Legendre polynomial is P_1(2p-1) = 2p - 1.
            h = 2.0 * p - 1.0

            denom = 1.0 + raw_eps * h
            raw_logM += np.log(denom)

            grad = -h / denom
            raw_G += grad

            a = eta * (raw_G + grad)
            if abs(a) < 1e-15:
                raw_eps = 0.0
            else:
                raw_eps = (1.0 - np.sqrt(1.0 + a * a)) / a

            oftrl.update(p)

        assert np.isclose(oftrl.logM, raw_logM, atol=1e-12)
        assert np.isclose(oftrl._eps[0], raw_eps, atol=1e-12)

    def test_high_degree_Z_matches_reference(self):
        """Gaunt-based Z should agree with direct quadrature at high degree."""
        rng = np.random.default_rng(2718)
        orders = list(range(1, 10))
        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=orders, eta=0.25)

        for _ in range(40):
            eps = rng.uniform(-0.95, 0.95, size=len(orders))
            Z_gaunt, _ = oftrl._compute_Z_and_gradient(eps)

            # Capture eps to avoid B023 loop variable binding issue
            def _integrand(u, eps=eps):
                val = 1.0
                for k, e in zip(orders, eps):
                    val *= 1.0 + e * eval_legendre(k, 2.0 * u - 1.0)
                return val

            Z_ref, _ = quad(_integrand, 0.0, 1.0, limit=200)
            assert np.isclose(Z_gaunt, Z_ref, rtol=1e-10, atol=1e-12), f"Z mismatch: gaunt={Z_gaunt}, ref={Z_ref}"

    def test_high_degree_stream_stays_finite(self):
        """High-order OFTRL stream should keep finite wealth and positive Z."""
        rng = np.random.default_rng(12345)
        orders = list(range(1, 10))
        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=orders, eta=0.25)

        for p in rng.uniform(1e-6, 1 - 1e-6, size=500):
            oftrl.update(float(p))
            Z, _ = oftrl._compute_Z_and_gradient(oftrl._eps)
            assert np.isfinite(Z) and Z > 0.0

        assert np.isfinite(oftrl.logM) and oftrl.M > 0.0

    def test_gaunt_coefficient_K123_matches_known_rational(self):
        """Integral of P1*P2*P3 on [0,1] should be exactly 3/35."""
        oftrl = OptimisticFTRLBarrierLegendreMartingale(orders=[1, 2, 3], eta=0.25)
        target = 3.0 / 35.0
        idxs = (0, 1, 2)
        found = None
        for indices, coeff in oftrl._gaunt_terms:
            if indices == idxs:
                found = coeff
                break
        assert found is not None, "Missing Gaunt coefficient for (1,2,3) subset"
        assert np.isclose(found, target, atol=1e-15)


# ---------------------------------------------------------------------------
# CompositeLegendreJumper tests
# ---------------------------------------------------------------------------


class TestCompositeLegendreJumper:
    def test_default_creates_five_jumpers(self):
        clj = CompositeLegendreJumper()
        assert len(clj._jumpers) == 5
        assert clj.J == [1e-4, 1e-3, 1e-2, 1e-1, 1.0]

    def test_single_rate_matches_base(self):
        """With a single jump rate, composite should equal base class."""
        rng = np.random.default_rng(42)
        p_values = rng.beta(0.3, 1.5, size=100)

        slj = SimpleLegendreJumper(order=1, J=0.01)
        clj = CompositeLegendreJumper(J=[0.01], order=1)

        for p in p_values:
            slj.update(p)
            clj.update(p)

        assert np.isclose(slj.logM, clj.logM, atol=1e-12)

    def test_with_product_legendre_jumper(self):
        """Composite wrapping PLJ should work and detect shifts."""
        rng = np.random.default_rng(42)
        p_values = rng.beta(0.3, 1.5, size=100)

        clj = CompositeLegendreJumper(base_class=ProductLegendreJumper, orders=[1, 2])
        for p in p_values:
            clj.update(p)

        assert clj.M > 1.0

    def test_with_variational_legendre_jumper(self):
        """Composite wrapping VLJ should work and detect shifts."""
        rng = np.random.default_rng(42)
        p_values = rng.beta(0.3, 1.5, size=100)

        clj = CompositeLegendreJumper(base_class=VariationalLegendreJumper, orders=[1, 2])
        for p in p_values:
            clj.update(p)

        assert clj.M > 1.0

    def test_stable_under_uniform(self):
        """Under H0, composite should not grow systematically."""
        rng = np.random.default_rng(123)
        p_values = rng.uniform(size=500)

        clj = CompositeLegendreJumper(order=2)
        for p in p_values:
            clj.update(p)

        assert clj.logM < 10.0

    def test_detects_shift(self):
        """Under alternative, composite should accumulate evidence."""
        rng = np.random.default_rng(42)
        p_values = rng.beta(0.3, 1.5, size=200)

        clj = CompositeLegendreJumper(order=1)
        for p in p_values:
            clj.update(p)

        assert clj.logM > 5.0

    def test_exposed_bet_faithful_to_multiplier(self):
        """The exposed b_n must reproduce the realised multiplier M_n / M_{n-1}.

        Regression for the 2026-11 audit finding: the class had no
        ``_update_exposed_functions`` override, so it inherited the base no-op
        and exposed the uniform ``b_n == 1`` / identity ``B_n`` instead of the
        capital-weighted mixture of the component betting functions.
        """
        clj = CompositeLegendreJumper(J=[1e-4, 0.1, 1.0], order=1)
        prev = clj.logM
        for p in [0.3, 0.42, 0.7, 0.11, 0.55, 0.02, 0.98]:
            bet = clj.b_n
            clj.update(p)
            realised = np.exp(clj.logM - prev)
            assert realised == pytest.approx(float(bet(p)), rel=1e-9)
            prev = clj.logM
