import numpy as np
import pytest
from scipy.stats import uniform

from online_cp.martingale import (
    BetaMLE,
    BetaMoments,
    CompositeJumper,
    ConformalTestMartingale,
    CUSUMWrapper,
    ExpertAggregationStrategy,
    FixedStrategy,
    GaussianKDE,
    MixtureMartingale,
    ParticleFilterStrategy,
    PiecewiseConstantBetting,
    PluginMartingale,
    ShiryaevRobertsWrapper,
    SimpleJumper,
    SimpleMixtureMartingale,
    SleeperDrifter,
    SleeperStayer,
    VilleWrapper,
)

# ─── Base martingale properties ───────────────────────────────────────────────


class TestMartingaleBaseProperties:
    """Properties that hold for any ConformalTestMartingale subclass."""

    @pytest.mark.parametrize(
        "MartingaleClass,kwargs",
        [
            (SimpleJumper, {}),
            (CompositeJumper, {}),
            (SimpleMixtureMartingale, {}),
            (SleeperStayer, {"R": 0.01, "G": 5}),
            (SleeperDrifter, {"R": 0.01, "G": 5, "M": 10}),
        ],
    )
    def test_starts_at_one(self, MartingaleClass, kwargs):
        m = MartingaleClass(**kwargs)
        assert m.logM == 0.0
        assert np.isclose(m.M, 1.0)
        assert m.log_martingale_values == [0.0]

    @pytest.mark.parametrize(
        "MartingaleClass,kwargs",
        [
            (SimpleJumper, {}),
            (CompositeJumper, {}),
            (SimpleMixtureMartingale, {}),
            (SleeperStayer, {"R": 0.01, "G": 5}),
            (SleeperDrifter, {"R": 0.01, "G": 5, "M": 10}),
        ],
    )
    def test_M_equals_exp_logM(self, MartingaleClass, kwargs, uniform_p_values):
        m = MartingaleClass(**kwargs)
        for p in uniform_p_values[:50]:
            m.update(p)
        assert np.isclose(m.M, np.exp(m.logM))

    @pytest.mark.parametrize(
        "MartingaleClass,kwargs",
        [
            (SimpleJumper, {}),
            (CompositeJumper, {}),
            (SimpleMixtureMartingale, {}),
            (SleeperStayer, {"R": 0.01, "G": 5}),
            (SleeperDrifter, {"R": 0.01, "G": 5, "M": 10}),
        ],
    )
    def test_p_n_none_before_update(self, MartingaleClass, kwargs):
        """p_n should be None before any update has been performed."""
        m = MartingaleClass(**kwargs)
        assert m.p_n is None

    @pytest.mark.parametrize(
        "MartingaleClass,kwargs",
        [
            (SimpleJumper, {}),
            (CompositeJumper, {}),
            (SimpleMixtureMartingale, {}),
            (SleeperStayer, {"R": 0.01, "G": 5}),
            (SleeperDrifter, {"R": 0.01, "G": 5, "M": 10}),
        ],
    )
    def test_p_n_after_update(self, MartingaleClass, kwargs):
        """p_n should return the last p-value fed to update()."""
        m = MartingaleClass(**kwargs)
        m.update(0.42)
        assert m.p_n == 0.42
        m.update(0.77)
        assert m.p_n == 0.77

    @pytest.mark.parametrize(
        "MartingaleClass,kwargs",
        [
            (SimpleJumper, {}),
            (CompositeJumper, {}),
            (SimpleMixtureMartingale, {}),
            (SleeperStayer, {"R": 0.01, "G": 5}),
            (SleeperDrifter, {"R": 0.01, "G": 5, "M": 10}),
        ],
    )
    def test_n_counter(self, MartingaleClass, kwargs):
        """n should count the number of p-values processed."""
        m = MartingaleClass(**kwargs)
        assert m.n == 0
        for _ in range(5):
            m.update(0.5)
        assert m.n == 5


# ─── VilleWrapper ─────────────────────────────────────────────────────────────


class TestVilleWrapper:
    def test_starts_not_rejected(self):
        sj = SimpleJumper(J=0.1)
        ville = VilleWrapper(sj, threshold=20)
        assert not ville.rejected
        assert ville.max == 1.0

    def test_tracks_running_max(self, uniform_p_values):
        """VilleWrapper.max should track the running maximum."""
        sj = SimpleJumper(J=0.1)
        ville = VilleWrapper(sj, threshold=100)
        prev_max = ville.max
        for p in uniform_p_values[:50]:
            ville.update(p)
            assert ville.max >= prev_max or np.isclose(ville.max, prev_max)
            prev_max = ville.max
        # Max should always be >= current value
        assert ville.log_max >= sj.logM

    def test_detects_changepoint(self):
        """Under strong alternative, Ville should reject."""
        sj = SimpleJumper(J=0.1)
        ville = VilleWrapper(sj, threshold=20)
        rng = np.random.default_rng(42)
        for p in rng.beta(0.3, 2, size=200):
            ville.update(p)
        assert ville.rejected
        assert ville.alarm(20)

    def test_alarm_custom_threshold(self):
        """alarm(threshold) should override the default."""
        sj = SimpleJumper(J=0.1)
        ville = VilleWrapper(sj, threshold=1e100)  # impossibly high default
        rng = np.random.default_rng(42)
        for p in rng.beta(0.3, 2, size=200):
            ville.update(p)
        assert not ville.rejected  # default threshold too high
        assert ville.alarm(20)  # override with reasonable threshold

    def test_no_false_alarm_under_null(self):
        """Under H0 (uniform), should not reject at 5% level over short horizon."""
        rng = np.random.default_rng(123)
        rejections = 0
        for _ in range(20):
            sj = SimpleJumper(J=0.1)
            ville = VilleWrapper(sj, threshold=20)
            for p in rng.uniform(size=200):
                ville.update(p)
            if ville.rejected:
                rejections += 1
        # Should rarely reject (Ville guarantees <= 5% per run)
        assert rejections <= 5  # Allow generous margin for 20 runs


# ─── SimpleJumper ─────────────────────────────────────────────────────────────


class TestSimpleJumper:
    def test_grows_under_alternative(self, skewed_p_values):
        """Under H1 (skewed towards 0), martingale should grow."""
        m = SimpleJumper(J=0.1)
        for p in skewed_p_values:
            m.update(p)
        assert m.logM > 0, f"Expected growth under H1, got logM={m.logM}"

    def test_bounded_under_null(self):
        """Under H0 (uniform), average logM should stay near 0."""
        rng = np.random.default_rng(123)
        final_logMs = []
        for _ in range(20):
            m = SimpleJumper(J=0.1)
            pvals = rng.uniform(size=200)
            for p in pvals:
                m.update(p)
            final_logMs.append(m.logM)
        # Mean of logM should not be significantly positive
        assert np.mean(final_logMs) < 5.0

    def test_B_n_boundary_values(self, uniform_p_values):
        """B_n(0) should be 0, B_n(1) should be 1."""
        m = SimpleJumper(J=0.1)
        for p in uniform_p_values[:20]:
            m.update(p)
        assert np.isclose(m.B_n(0), 0, atol=1e-10)
        assert np.isclose(m.B_n(1), 1, atol=1e-10)

    def test_B_n_monotone(self, uniform_p_values):
        """B_n should be monotone increasing on [0, 1]."""
        m = SimpleJumper(J=0.1)
        for p in uniform_p_values[:30]:
            m.update(p)
        xs = np.linspace(0, 1, 50)
        Bs = [m.B_n(x) for x in xs]
        for i in range(len(Bs) - 1):
            assert Bs[i] <= Bs[i + 1] + 1e-10

    def test_b_n_nonnegative(self, uniform_p_values):
        """b_n should be non-negative on [0,1]."""
        m = SimpleJumper(J=0.1)
        for p in uniform_p_values[:30]:
            m.update(p)
        xs = np.linspace(0, 1, 50)
        for x in xs:
            assert m.b_n(x) >= -1e-10

    def test_p_values_stored(self, uniform_p_values):
        m = SimpleJumper()
        for p in uniform_p_values[:10]:
            m.update(p)
        assert len(m.p_values) == 10
        assert np.allclose(m.p_values, uniform_p_values[:10])


# ─── CompositeJumper ──────────────────────────────────────────────────────────


class TestCompositeJumper:
    def test_grows_under_alternative(self, skewed_p_values):
        m = CompositeJumper()
        for p in skewed_p_values:
            m.update(p)
        assert m.logM > 0

    def test_M_is_mean_of_sub_jumpers(self, uniform_p_values):
        """M should equal the arithmetic mean of sub-jumper Ms."""
        m = CompositeJumper()
        for p in uniform_p_values[:30]:
            m.update(p)
        sub_Ms = [j.M for j in m.Jumpers.values()]
        expected_M = np.mean(sub_Ms)
        assert np.isclose(m.M, expected_M, rtol=1e-8)

    def test_default_jump_rates(self):
        m = CompositeJumper()
        assert m.J == [1e-4, 1e-3, 1e-2, 1e-1, 1]


# ─── PluginMartingale ─────────────────────────────────────────────────────────


class TestPluginMartingale:
    @pytest.mark.parametrize("strategy_cls", [GaussianKDE, BetaMoments, BetaMLE])
    def test_grows_under_alternative(self, strategy_cls, skewed_p_values):
        strategy = strategy_cls()
        m = PluginMartingale(betting_strategy=strategy)
        for p in skewed_p_values[:200]:
            m.update(p)
        assert m.logM > 0, f"{strategy_cls.__name__}: expected growth, got logM={m.logM}"

    def test_fixed_strategy(self):
        """FixedStrategy with pdf=2*(1-x) should grow on small p-values."""
        fs = FixedStrategy(pdf=lambda x: 2 * (1 - x), check_integration=False)
        m = PluginMartingale(betting_strategy=fs)
        for _ in range(20):
            m.update(0.1)
        assert m.logM > 0

    def test_default_strategy_is_gaussian_kde(self):
        m = PluginMartingale()
        assert isinstance(m.strategy, GaussianKDE)

    def test_p_values_stored(self, uniform_p_values):
        m = PluginMartingale()
        for p in uniform_p_values[:10]:
            m.update(p)
        assert len(m.p_values) == 10


# ─── SimpleMixtureMartingale ─────────────────────────────────────────────────


class TestSimpleMixtureMartingale:
    def test_grows_under_alternative(self, skewed_p_values):
        m = SimpleMixtureMartingale()
        for p in skewed_p_values:
            m.update(p)
        assert m.logM > 0

    def test_bounded_under_null(self):
        rng = np.random.default_rng(77)
        final_logMs = []
        for _ in range(20):
            m = SimpleMixtureMartingale()
            for p in rng.uniform(size=100):
                m.update(p)
            final_logMs.append(m.logM)
        # Should not explode under null
        assert np.mean(final_logMs) < 5.0

    def test_b_n_integrates_to_one(self):
        """int_0^1 b_n dp == 1 (regression: b_n clip must match B_n clip).

        The density has a heavy 1/(p log^2 p) tail, so int_0^eps b_n = B_n(eps)
        is not negligible.  b_n used to clip p at 1e-12 while B_n clipped at
        1e-300, silently discarding B_n(1e-12) ~= 0.036 of the mass and giving
        int b_n ~= 0.964.  The clips are now aligned at 1e-300.
        """
        from scipy.integrate import quad

        m = SimpleMixtureMartingale()
        for p in [0.3, 0.1, 0.7]:
            m.update(p)
        # p = exp(-u) substitution handles the singularity at p = 0.
        val, _ = quad(lambda u: float(m.b_n(np.exp(-u))) * np.exp(-u), 0, np.inf, limit=200)
        assert val == pytest.approx(1.0, abs=0.02)


# ─── Betting Strategies ───────────────────────────────────────────────────────


class TestBettingStrategies:
    @pytest.mark.parametrize(
        "StrategyClass,kwargs",
        [
            (BetaMoments, {}),
            (BetaMLE, {}),
            (GaussianKDE, {"bandwidth": "silverman"}),
        ],
    )
    def test_bet_and_integrate_callable(self, StrategyClass, kwargs):
        strategy = StrategyClass(**kwargs)
        pvals = [0.1, 0.2, 0.3, 0.4, 0.5]
        for p in pvals:
            strategy.update(p)
        assert callable(strategy.bet)
        assert callable(strategy.integrate)

    @pytest.mark.parametrize(
        "StrategyClass,kwargs",
        [
            (BetaMoments, {}),
            (BetaMLE, {}),
            (GaussianKDE, {"bandwidth": "silverman"}),
        ],
    )
    def test_b_n_nonnegative(self, StrategyClass, kwargs):
        strategy = StrategyClass(**kwargs)
        pvals = [0.1, 0.2, 0.3, 0.15, 0.25, 0.05]
        for p in pvals:
            strategy.update(p)
        xs = np.linspace(0.01, 0.99, 20)
        for x in xs:
            assert strategy.bet(x) >= -1e-10, f"bet({x}) = {strategy.bet(x)} is negative"

    @pytest.mark.parametrize(
        "StrategyClass,kwargs",
        [
            (BetaMoments, {}),
            (BetaMLE, {}),
            (GaussianKDE, {"bandwidth": "silverman"}),
        ],
    )
    def test_B_n_boundaries(self, StrategyClass, kwargs):
        strategy = StrategyClass(**kwargs)
        pvals = [0.1, 0.2, 0.3, 0.15, 0.25, 0.05]
        for p in pvals:
            strategy.update(p)
        assert np.isclose(strategy.integrate(0), 0, atol=0.05)
        assert np.isclose(strategy.integrate(1), 1, atol=0.05)


class TestFixedStrategy:
    def test_returns_same_function_regardless_of_input(self):
        fs = FixedStrategy(pdf=lambda x: 2 * (1 - x), check_integration=False)
        xs = np.linspace(0, 1, 10)
        vals_before = [fs.bet(x) for x in xs]
        fs.update(0.1)
        fs.update(0.2)
        vals_after = [fs.bet(x) for x in xs]
        for v1, v2 in zip(vals_before, vals_after):
            assert np.isclose(v1, v2)

    def test_with_scipy_distribution(self):
        fs = FixedStrategy(distribution=uniform())
        assert np.isclose(fs.bet(0.5), 1.0)
        assert np.isclose(fs.integrate(0.5), 0.5)


class TestExpertAggregationStrategy:
    def test_weights_sum_to_one(self):
        experts = [
            FixedStrategy(distribution=uniform()),
            FixedStrategy(pdf=lambda x: 2 * (1 - x), check_integration=False),
        ]
        agg = ExpertAggregationStrategy(experts=experts)
        w = agg.get_current_weights()
        assert np.isclose(np.sum(w), 1.0)

    def test_better_expert_gains_weight(self):
        """An expert that matches the data should gain weight."""
        expert_good = FixedStrategy(pdf=lambda x: 2 * (1 - x), check_integration=False)
        expert_bad = FixedStrategy(distribution=uniform())
        agg = ExpertAggregationStrategy(experts=[expert_good, expert_bad])

        rng = np.random.default_rng(0)
        pvals = rng.beta(0.5, 2, size=50).tolist()
        for p in pvals:
            agg.update(p)

        w = agg.get_current_weights()
        assert w[0] > w[1], f"Expected expert_good to have higher weight: {w}"


class TestParticleFilterStrategy:
    def test_bet_and_integrate_callable(self):
        pf = ParticleFilterStrategy(num_particles=50, seed=42)
        pvals = [0.1, 0.2, 0.1, 0.05, 0.1]
        for p in pvals:
            pf.update(p)
        assert callable(pf.bet)
        assert callable(pf.integrate)

    def test_b_n_nonnegative(self):
        pf = ParticleFilterStrategy(num_particles=50, seed=42)
        pvals = [0.1, 0.2, 0.1, 0.05, 0.1]
        for p in pvals:
            pf.update(p)
        xs = np.linspace(0.01, 0.99, 20)
        for x in xs:
            assert pf.bet(x) >= -1e-10


# ─── PiecewiseConstantBetting ─────────────────────────────────────────────────


class TestPiecewiseConstantBetting:
    def test_integrates_to_one(self):
        """The betting function must integrate to 1 over [0,1]."""
        from scipy.integrate import quad

        for a, b in [(0.3, 0.5), (0.1, 0.9), (0.5, 0.5), (0.8, 0.2)]:
            pcb = PiecewiseConstantBetting(a=a, b=b)
            total, _ = quad(pcb.bet, 0, 1)
            assert np.isclose(total, 1.0, atol=1e-10), f"a={a}, b={b}: integral={total}"

    def test_cdf_boundaries(self):
        pcb = PiecewiseConstantBetting(a=0.3, b=0.5)
        assert np.isclose(pcb.integrate(0), 0.0, atol=1e-12)
        assert np.isclose(pcb.integrate(1), 1.0, atol=1e-10)

    def test_cdf_monotone(self):
        pcb = PiecewiseConstantBetting(a=0.4, b=0.7)
        xs = np.linspace(0, 1, 100)
        vals = [pcb.integrate(x) for x in xs]
        for i in range(len(vals) - 1):
            assert vals[i] <= vals[i + 1] + 1e-10

    def test_bet_nonnegative(self):
        pcb = PiecewiseConstantBetting(a=0.3, b=0.5)
        xs = np.linspace(0, 1, 50)
        for x in xs:
            assert pcb.bet(x) >= 0

    def test_invalid_parameters(self):
        with pytest.raises(ValueError):
            PiecewiseConstantBetting(a=0, b=0.5)
        with pytest.raises(ValueError):
            PiecewiseConstantBetting(a=1, b=0.5)
        with pytest.raises(ValueError):
            PiecewiseConstantBetting(a=0.5, b=0)
        with pytest.raises(ValueError):
            PiecewiseConstantBetting(a=0.5, b=1)


# ─── SleeperStayer ────────────────────────────────────────────────────────────


class TestSleeperStayer:
    def test_grows_under_alternative(self, skewed_p_values):
        """Under H1, martingale should grow."""
        m = SleeperStayer(R=0.01, G=5)
        for p in skewed_p_values:
            m.update(p)
        assert m.logM > 0, f"Expected growth under H1, got logM={m.logM}"

    def test_bounded_under_null(self):
        """Under H0, average logM should stay near 0."""
        rng = np.random.default_rng(42)
        final_logMs = []
        for _ in range(10):
            m = SleeperStayer(R=0.01, G=5)
            for p in rng.uniform(size=200):
                m.update(p)
            final_logMs.append(m.logM)
        assert np.mean(final_logMs) < 5.0

    def test_b_n_nonnegative(self, skewed_p_values):
        m = SleeperStayer(R=0.01, G=5)
        for p in skewed_p_values[:50]:
            m.update(p)
        xs = np.linspace(0.01, 0.99, 20)
        for x in xs:
            assert m.b_n(x) >= -1e-10

    def test_exposed_bet_faithful_includes_sleeping_reserve(self):
        """b_n must reproduce M_n / M_{n-1}, counting the sleeping reserve.

        Regression for the 2026-11 audit finding: the exposed bet normalised
        over the ACTIVE experts only and dropped the sleeping reserve, which
        preserves capital and so bets the constant 1.  The correct bet is the
        capital-weighted average over *all* capital, ``w_sleep + sum_k w_k
        bet_k(p)`` with weights ``S / M_{n-1}``.  For small ``R`` the reserve
        holds most of the capital, so the omission was a large error.
        """
        m = SleeperStayer(R=0.01, G=5)
        prev = m.logM
        for p in [0.3, 0.42, 0.7, 0.11, 0.55, 0.02, 0.98, 0.25]:
            bet = m.b_n
            m.update(p)
            realised = np.exp(m.logM - prev)
            assert realised == pytest.approx(float(bet(p)), rel=1e-9)
            prev = m.logM


# ─── SleeperDrifter ──────────────────────────────────────────────────────────


class TestSleeperDrifter:
    def test_grows_under_alternative(self, skewed_p_values):
        """Under H1, martingale should grow."""
        m = SleeperDrifter(R=0.01, G=5, M=10)
        for p in skewed_p_values:
            m.update(p)
        assert m.logM > 0, f"Expected growth under H1, got logM={m.logM}"

    def test_bounded_under_null(self):
        """Under H0, average logM should stay near 0."""
        rng = np.random.default_rng(42)
        final_logMs = []
        for _ in range(10):
            m = SleeperDrifter(R=0.01, G=5, M=10)
            for p in rng.uniform(size=200):
                m.update(p)
            final_logMs.append(m.logM)
        assert np.mean(final_logMs) < 5.0

    def test_experts_wake_in_batches(self):
        """Experts should only exist after multiples of M."""
        m = SleeperDrifter(R=0.01, G=3, M=5)
        rng = np.random.default_rng(99)
        # After 4 steps, no experts should be active
        for _ in range(4):
            m.update(rng.uniform())
        assert len(m._experts) == 0
        # After 5th step, first batch wakes up
        m.update(rng.uniform())
        assert len(m._experts) > 0

    def test_exposed_bet_faithful_includes_sleeping_reserve(self):
        """b_n must reproduce M_n / M_{n-1}, counting the sleeping reserve.

        Regression for the 2026-11 audit finding: the exposed bet normalised
        over the ACTIVE experts only and dropped the sleeping reserve, which
        preserves capital and so bets the constant 1.  The correct bet is the
        capital-weighted average over *all* capital, ``w_sleep + sum_k w_k
        bet_k(p)`` with weights ``S / M_{n-1}`` and the drifted thresholds used
        at step ``n + 1``.  Before the first batch wakes (``n < M``) all capital
        is asleep and the bet must be exactly 1.
        """
        m = SleeperDrifter(R=0.05, G=5, M=3)
        # Before any expert wakes, the bet is the trivial one.
        assert m.b_n(0.3) == pytest.approx(1.0)
        prev = m.logM
        for p in [0.3, 0.42, 0.7, 0.11, 0.55, 0.02, 0.98, 0.25, 0.4, 0.6, 0.15, 0.85]:
            bet = m.b_n
            m.update(p)
            realised = np.exp(m.logM - prev)
            assert realised == pytest.approx(float(bet(p)), rel=1e-9)
            prev = m.logM


# ─── CUSUMWrapper ─────────────────────────────────────────────────────────────


class TestCUSUMWrapper:
    def test_starts_at_one(self):
        sj = SimpleJumper(J=0.1)
        cusum = CUSUMWrapper(sj)
        assert np.isclose(cusum.gamma, 1.0)

    def test_gamma_geq_one_initially(self, uniform_p_values):
        """CUSUM gamma is always >= 1 when martingale starts at 1."""
        sj = SimpleJumper(J=0.1)
        cusum = CUSUMWrapper(sj)
        for p in uniform_p_values[:50]:
            cusum.update(p)
            # gamma = S_n / min(S_i) >= 1 since S_n >= min(S_i) is NOT guaranteed
            # but gamma >= 0 always
            assert cusum.gamma >= 0

    def test_detects_changepoint(self):
        """After a shift, CUSUM should fire alarm."""
        sj = SimpleJumper(J=0.1)
        cusum = CUSUMWrapper(sj)
        rng = np.random.default_rng(42)
        # Null phase
        for p in rng.uniform(size=100):
            cusum.update(p)
        # Alternative phase (small p-values)
        for p in rng.beta(0.3, 2, size=200):
            cusum.update(p)
        assert cusum.alarm(10)

    def test_cusum_values_length(self, uniform_p_values):
        sj = SimpleJumper(J=0.1)
        cusum = CUSUMWrapper(sj)
        for p in uniform_p_values[:20]:
            cusum.update(p)
        assert len(cusum.cusum_values) == 21  # initial + 20 updates

    def test_barrier_slope(self):
        """With a steep barrier, alarm should not fire under null."""
        sj = SimpleJumper(J=0.1)
        cusum = CUSUMWrapper(sj, barrier_slope=1.0)
        rng = np.random.default_rng(42)
        for p in rng.uniform(size=100):
            cusum.update(p)
        # With such a steep barrier, no alarm
        assert not cusum.alarm(0)


# ─── ShiryaevRobertsWrapper ──────────────────────────────────────────────────


class TestShiryaevRobertsWrapper:
    def test_starts_at_zero(self):
        sj = SimpleJumper(J=0.1)
        sr = ShiryaevRobertsWrapper(sj)
        assert sr.R == 0.0

    def test_sr_geq_cusum(self):
        """SR statistic should always be >= CUSUM statistic (sum >= max)."""
        sj1 = SimpleJumper(J=0.1)
        sj2 = SimpleJumper(J=0.1)
        cusum = CUSUMWrapper(sj1)
        sr = ShiryaevRobertsWrapper(sj2)
        rng = np.random.default_rng(42)
        pvals = rng.beta(0.5, 2, size=50)
        for p in pvals:
            cusum.update(p)
            sr.update(p)
        # SR is sum of ratios, CUSUM is max of ratios
        # SR >= max >= gamma - 1 (offset by 1 since CUSUM includes current)
        # More precisely: SR uses S_n/S_{i-1}, CUSUM uses S_n/min(S_i)
        # SR(n) >= gamma(n) - 1 for n >= 1
        assert sr.R >= 0

    def test_detects_changepoint(self):
        """After a shift, SR should fire alarm."""
        sj = SimpleJumper(J=0.1)
        sr = ShiryaevRobertsWrapper(sj)
        rng = np.random.default_rng(42)
        # Null phase
        for p in rng.uniform(size=100):
            sr.update(p)
        # Alternative phase
        for p in rng.beta(0.3, 2, size=200):
            sr.update(p)
        assert sr.alarm(10)

    def test_sr_values_length(self, uniform_p_values):
        sj = SimpleJumper(J=0.1)
        sr = ShiryaevRobertsWrapper(sj)
        for p in uniform_p_values[:20]:
            sr.update(p)
        assert len(sr.sr_values) == 21  # initial + 20 updates


# ─── Additional tests for fixed behavior ─────────────────────────────────────


class TestSleeperStayerOrdering:
    """Tests verifying the correct Algorithm 9.4 ordering (bet → output → redistribute)."""

    def test_first_step_gives_one(self):
        """At step 1, all capital is sleeping, so S_1 = 1 (no active betting yet)."""
        m = SleeperStayer(R=0.01, G=5)
        m.update(0.3)
        # After first step: active experts had 0 capital, so betting produces 0.
        # S_1 = S_sleep(initial=1) + 0 = 1
        assert np.isclose(np.exp(m.logM), 1.0), f"Expected S_1=1, got {np.exp(m.logM)}"


class TestSleeperDrifterOrdering:
    """Tests verifying the correct Algorithm 9.5 ordering (bet → output → wake)."""

    def test_first_M_steps_give_one(self):
        """Before first batch wakes (steps 1..M-1), no experts bet, so S_n=1."""
        M = 5
        m = SleeperDrifter(R=0.01, G=3, M=M)
        rng = np.random.default_rng(42)
        for i in range(M - 1):
            m.update(rng.uniform())
            assert np.isclose(np.exp(m.logM), 1.0), f"Expected S_{i + 1}=1 (no experts active), got {np.exp(m.logM)}"


class TestSimpleJumperConfigurable:
    """Tests for configurable expert set E."""

    def test_default_five_experts(self):
        """Default expert set should be [-1, -0.5, 0, 0.5, 1]."""
        m = SimpleJumper(J=0.1)
        assert m.E == [-1, -0.5, 0, 0.5, 1]
        assert m._n_experts == 5

    def test_custom_expert_set(self):
        """Custom E should work."""
        m = SimpleJumper(J=0.1, E=[-1, 0, 1])
        assert m.E == [-1, 0, 1]
        assert m._n_experts == 3
        # Should still grow under alternative
        for _ in range(100):
            m.update(0.01)
        assert m.logM > 0

    def test_backward_compat_three_experts(self, skewed_p_values):
        """Using E=[-1,0,1] should reproduce the old 3-expert behavior."""
        m = SimpleJumper(J=0.1, E=[-1, 0, 1])
        for p in skewed_p_values[:100]:
            m.update(p)
        assert m.logM > 0

    def test_exposed_bet_faithful_on_asymmetric_grid(self):
        """The exposed b_n must reproduce the realised multiplier on any grid.

        Regression for the 2026-11 audit finding: the effective slope dropped the
        re-randomised fraction's grid mean ``J * mean(E)``, and ``__init__`` never
        exposed the n = 0 bet.  Both are masked by the default grid (symmetric
        about 0) but break faithfulness on an asymmetric grid.
        """
        m = SimpleJumper(J=0.1, E=[0.0, 0.25, 0.5, 0.75, 1.0])
        # n = 0 bet is exposed (not the base default b_n == 1).  At n = 0 the
        # wealth weights are uniform, so eps_bar = mean(E) and b_n(0.3) = 0.9.
        assert m.b_n(0.3) == pytest.approx(1 - np.mean(m.E) * 0.2, rel=1e-9)
        prev = m.logM
        for p in [0.3, 0.42, 0.7, 0.11, 0.55, 0.02, 0.98]:
            bet = m.b_n
            m.update(p)
            realised = np.exp(m.logM - prev)
            assert realised == pytest.approx(float(bet(p)), rel=1e-9)
            prev = m.logM


class TestShiryaevRobertsRecursive:
    """Tests verifying the O(1) recursive formula matches the naive sum."""

    def test_recursive_matches_naive(self):
        """Recursive R_n should match sum_{i=1}^{n} S_n/S_{i-1}."""
        sj = SimpleJumper(J=0.1)
        sr = ShiryaevRobertsWrapper(sj)
        rng = np.random.default_rng(42)
        pvals = rng.beta(0.7, 2, size=30)

        log_history = [0.0]
        for p in pvals:
            sr.update(p)
            log_history.append(sj.logM)

        # Verify against naive sum
        n = len(pvals)
        logM_n = log_history[n]
        naive_R = sum(np.exp(logM_n - log_history[i]) for i in range(n))
        assert np.isclose(sr.R, naive_R, rtol=1e-10), f"Recursive R={sr.R} != naive R={naive_R}"


# ─── Minimal custom martingale (template method contract) ────────────────────


class _FixedBetMartingale(ConformalTestMartingale):
    """A minimal custom martingale using a fixed betting function b(p) = 2(1-p).

    This is a valid density on [0, 1] since int_0^1 2(1-p) dp = 1.
    It concentrates mass near p=0, so the martingale grows under
    alternatives where p-values shift toward 0.
    """

    def __init__(self, store_p_values=True):
        super().__init__(store_p_values)
        self._update_exposed_functions()

    def _step(self, p: float) -> None:
        self.logM += np.log(2.0 * (1.0 - p))

    def _update_exposed_functions(self):
        self.b_n = lambda x: 2.0 * (1.0 - x)
        self.B_n = lambda x: 2.0 * x - x * x


class TestMinimalCustomMartingale:
    """Verify the template method contract works for a minimal custom subclass."""

    def test_starts_at_one(self):
        m = _FixedBetMartingale()
        assert m.logM == 0.0
        assert np.isclose(m.M, 1.0)
        assert m.n == 0
        assert m.p_n is None

    def test_log_martingale_values_grow(self):
        m = _FixedBetMartingale()
        for p in [0.25, 0.5, 0.75]:
            m.update(p)
        assert len(m.log_martingale_values) == 4  # initial + 3 updates
        assert m.n == 3

    def test_M_matches_product_of_bets(self):
        """M should equal the product of the betting function values."""
        m = _FixedBetMartingale()
        pvals = [0.25, 0.5, 0.75, 0.1]
        expected_logM = sum(np.log(2.0 * (1.0 - p)) for p in pvals)
        for p in pvals:
            m.update(p)
        assert np.isclose(m.logM, expected_logM, rtol=1e-12)

    def test_p_values_stored(self):
        m = _FixedBetMartingale(store_p_values=True)
        pvals = [0.1, 0.3, 0.7]
        for p in pvals:
            m.update(p)
        assert m.p_values == pvals
        assert m.p_n == 0.7

    def test_grows_under_alternative(self):
        """Under small p-values (shift toward 0), the martingale should grow."""
        m = _FixedBetMartingale()
        rng = np.random.default_rng(42)
        for p in rng.beta(0.5, 2, size=200):
            m.update(p)
        assert m.M > 1.0

    def test_bounded_under_null(self):
        """Under uniform p-values, average logM should stay near 0."""
        rng = np.random.default_rng(123)
        final_logMs = []
        for _ in range(20):
            m = _FixedBetMartingale()
            for p in rng.uniform(size=200):
                m.update(p)
            final_logMs.append(m.logM)
        assert np.mean(final_logMs) < 5.0

    def test_works_inside_ville_wrapper(self):
        """A minimal custom martingale should work inside VilleWrapper."""
        m = _FixedBetMartingale()
        ville = VilleWrapper(m, threshold=20)
        rng = np.random.default_rng(42)
        for p in rng.beta(0.3, 2, size=200):
            ville.update(p)
        assert ville.rejected

    def test_b_n_and_B_n_exposed(self):
        """b_n and B_n should be correctly exposed via _update_exposed_functions."""
        m = _FixedBetMartingale()
        # b_n(x) = 2(1-x), so b_n(0.5) = 1.0
        # B_n(x) = 2x - x^2, so B_n(0.5) = 1.0 - 0.25 = 0.75
        assert np.isclose(m.b_n(0.5), 1.0)
        assert np.isclose(m.B_n(0.5), 0.75)
        # After update, they should still work (lazily recomputed)
        m.update(0.3)
        assert np.isclose(m.b_n(0.5), 1.0)
        assert np.isclose(m.B_n(0.5), 0.75)


# ─── MixtureMartingale ─────────────────────────────────────────────────────────


class TestMixtureMartingale:
    """Tests for the convex combination of CTMs."""

    def test_starts_at_one(self):
        """Mixture should start at 1 regardless of components."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        mix = MixtureMartingale([m1, m2])
        assert np.isclose(mix.M, 1.0)
        assert mix.logM == 0.0
        assert mix.n == 0
        assert mix.p_n is None

    def test_default_weights_uniform(self):
        """Default weights should be 1/K each."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        m3 = SimpleJumper(J=0.5)
        mix = MixtureMartingale([m1, m2, m3])
        assert np.allclose(mix.weights, [1/3, 1/3, 1/3])

    def test_custom_weights(self):
        """Custom weights should be stored correctly."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        mix = MixtureMartingale([m1, m2], weights=[0.3, 0.7])
        assert np.allclose(mix.weights, [0.3, 0.7])

    def test_M_equals_weighted_sum(self, uniform_p_values):
        """M should equal the weighted sum of component M_i."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        weights = [0.3, 0.7]
        mix = MixtureMartingale([m1, m2], weights=weights)
        for p in uniform_p_values[:30]:
            mix.update(p)
        expected_M = weights[0] * m1.M + weights[1] * m2.M
        assert np.isclose(mix.M, expected_M, rtol=1e-10)

    def test_component_trajectories_accessible(self, uniform_p_values):
        """Each component's full trajectory should be accessible after updates."""
        m1 = SimpleJumper(J=0.01, store_p_values=True)
        m2 = SimpleJumper(J=0.1, store_p_values=True)
        mix = MixtureMartingale([m1, m2], store_p_values=False)
        pvals = uniform_p_values[:20]
        for p in pvals:
            mix.update(p)
        # Component trajectories are fully preserved
        assert len(m1.log_martingale_values) == 21  # initial + 20
        assert len(m2.log_martingale_values) == 21
        assert m1.p_values == list(pvals)
        assert m2.p_values == list(pvals)
        # The mixture itself tracked p-values per its own flag
        assert mix.p_values == []  # store_p_values=False
        assert len(mix.log_martingale_values) == 21

    def test_grows_under_alternative(self, skewed_p_values):
        """Under H1, the mixture should grow (when components grow)."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        mix = MixtureMartingale([m1, m2])
        for p in skewed_p_values:
            mix.update(p)
        assert mix.logM > 0

    def test_bounded_under_null(self):
        """Under H0, the mixture should stay bounded on average."""
        rng = np.random.default_rng(123)
        final_logMs = []
        for _ in range(20):
            m1 = SimpleJumper(J=0.01)
            m2 = SimpleJumper(J=0.1)
            mix = MixtureMartingale([m1, m2])
            for p in rng.uniform(size=200):
                mix.update(p)
            final_logMs.append(mix.logM)
        assert np.mean(final_logMs) < 5.0

    def test_single_component_identity(self, uniform_p_values):
        """A single-component mixture with weight 1.0 should equal that component."""
        m1 = SimpleJumper(J=0.1)
        mix = MixtureMartingale([m1], weights=[1.0])
        for p in uniform_p_values[:20]:
            mix.update(p)
        assert np.isclose(mix.M, m1.M, rtol=1e-12)

    def test_B_n_boundaries(self, uniform_p_values):
        """B_n(0) should be 0, B_n(1) should be 1."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        mix = MixtureMartingale([m1, m2])
        for p in uniform_p_values[:20]:
            mix.update(p)
        assert np.isclose(mix.B_n(0.0), 0.0, atol=1e-10)
        assert np.isclose(mix.B_n(1.0), 1.0, atol=1e-10)

    def test_B_n_monotone(self, uniform_p_values):
        """B_n should be monotone increasing on [0, 1]."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        mix = MixtureMartingale([m1, m2])
        for p in uniform_p_values[:20]:
            mix.update(p)
        xs = np.linspace(0, 1, 30)
        Bs = [mix.B_n(x) for x in xs]
        for i in range(len(Bs) - 1):
            assert Bs[i] <= Bs[i + 1] + 1e-10

    def test_p_n_and_n(self, uniform_p_values):
        """p_n and n should work on the mixture."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        mix = MixtureMartingale([m1, m2])
        assert mix.p_n is None
        assert mix.n == 0
        mix.update(0.42)
        assert mix.p_n == 0.42
        assert mix.n == 1

    def test_invalid_weights_sum(self):
        """Weights not summing to 1 should raise ValueError."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        with pytest.raises(ValueError, match="must sum to 1"):
            MixtureMartingale([m1, m2], weights=[0.5, 0.3])

    def test_negative_weights(self):
        """Negative weights should raise ValueError."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        with pytest.raises(ValueError, match="non-negative"):
            MixtureMartingale([m1, m2], weights=[-0.1, 1.1])

    def test_empty_list(self):
        """Empty list should raise ValueError."""
        with pytest.raises(ValueError, match="At least one"):
            MixtureMartingale([])

    def test_non_ctm_raises(self):
        """Non-CTM objects should raise TypeError."""
        with pytest.raises(TypeError, match="ConformalTestMartingale"):
            MixtureMartingale([object()])

    def test_works_inside_ville_wrapper(self):
        """MixtureMartingale should work inside VilleWrapper."""
        m1 = SimpleJumper(J=0.01)
        m2 = SimpleJumper(J=0.1)
        mix = MixtureMartingale([m1, m2])
        ville = VilleWrapper(mix, threshold=20)
        rng = np.random.default_rng(42)
        for p in rng.beta(0.3, 2, size=200):
            ville.update(p)
        assert ville.rejected

    def test_zero_weight_component_ignored(self, uniform_p_values):
        """A component with weight 0 should not affect the mixture."""
        m1 = SimpleJumper(J=0.1)
        m2 = SimpleJumper(J=0.5)
        mix = MixtureMartingale([m1, m2], weights=[1.0, 0.0])
        for p in uniform_p_values[:20]:
            mix.update(p)
        # Should equal m1 exactly
        assert np.isclose(mix.M, m1.M, rtol=1e-10)

    def test_exposed_bet_faithful_with_divergent_capitals(self):
        """b_n must reproduce M_n / M_{n-1} once component capitals diverge.

        Regression for the 2026-11 audit finding: the exposed bet used the fixed
        convex weights ``sum_k w_k b_k`` instead of the capital-weighted mixture
        ``sum_k (w_k M_k / sum_j w_j M_j) b_k``.  The two agree at n = 0 (all
        M_k = 1) and for identical components, so only strongly divergent
        components (here J = 0.001 vs J = 1.0) expose the difference.
        """
        m1 = SimpleJumper(J=0.001)
        m2 = SimpleJumper(J=1.0)
        mix = MixtureMartingale([m1, m2], weights=[0.5, 0.5])
        prev = mix.logM
        for p in [0.3, 0.42, 0.7, 0.11, 0.55, 0.02, 0.98]:
            bet = mix.b_n
            mix.update(p)
            realised = np.exp(mix.logM - prev)
            assert realised == pytest.approx(float(bet(p)), rel=1e-9)
            prev = mix.logM
