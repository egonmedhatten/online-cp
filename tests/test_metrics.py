import numpy as np
import pytest

from online_cp.classifiers import DiscretePredictionSet
from online_cp.metrics import (
    BrierScore,
    CrispCRPS,
    ErrorRate,
    IntervalWidth,
    LogLoss,
    Metrics,
    ObservedExcess,
    ObservedFuzziness,
    SetSize,
    Width,
    WinklerScore,
)
from online_cp.regressors import ContinuousPredictionSet
from online_cp.venn import VennPrediction


class TestErrorRate:
    def test_no_error_when_y_in_gamma(self):
        m = ErrorRate()
        Gamma = DiscretePredictionSet(np.array([0, 1, 2]), epsilon=0.1)
        result = m.update(y=1, Gamma=Gamma)
        assert result == 0.0

    def test_error_when_y_not_in_gamma(self):
        m = ErrorRate()
        Gamma = DiscretePredictionSet(np.array([0, 2]), epsilon=0.1)
        result = m.update(y=1, Gamma=Gamma)
        assert result == 1.0

    def test_running_mean(self):
        m = ErrorRate()
        Gamma_hit = DiscretePredictionSet(np.array([1]), epsilon=0.1)
        Gamma_miss = DiscretePredictionSet(np.array([0]), epsilon=0.1)
        m.update(y=1, Gamma=Gamma_hit)
        m.update(y=1, Gamma=Gamma_miss)
        m.update(y=1, Gamma=Gamma_hit)
        assert np.isclose(m.get(), 1 / 3)

    def test_values_history(self):
        m = ErrorRate()
        Gamma_hit = DiscretePredictionSet(np.array([1]), epsilon=0.1)
        Gamma_miss = DiscretePredictionSet(np.array([0]), epsilon=0.1)
        m.update(y=1, Gamma=Gamma_hit)
        m.update(y=1, Gamma=Gamma_miss)
        m.update(y=1, Gamma=Gamma_hit)
        np.testing.assert_array_equal(m.values, [0, 1, 0])

    def test_works_with_intervals(self):
        m = ErrorRate()
        Gamma = ContinuousPredictionSet([(0.0, 2.0)], 0.1)
        assert m.update(y=1.0, Gamma=Gamma) == 0.0
        assert m.update(y=5.0, Gamma=Gamma) == 1.0


class TestObservedExcess:
    def test_no_excess_when_singleton(self):
        m = ObservedExcess()
        Gamma = DiscretePredictionSet(np.array([1]), epsilon=0.1)
        assert m.update(y=1, Gamma=Gamma) == 0.0

    def test_excess_when_multiple_labels(self):
        m = ObservedExcess()
        Gamma = DiscretePredictionSet(np.array([0, 1, 2]), epsilon=0.1)
        assert m.update(y=1, Gamma=Gamma) == 2.0

    def test_excess_when_y_not_in_gamma(self):
        m = ObservedExcess()
        Gamma = DiscretePredictionSet(np.array([0, 2]), epsilon=0.1)
        assert m.update(y=1, Gamma=Gamma) == 2.0


class TestObservedFuzziness:
    def test_fuzziness(self):
        m = ObservedFuzziness()
        p_values = {0: 0.3, 1: 0.8, 2: 0.1}
        result = m.update(y=1, p_values=p_values)
        assert np.isclose(result, 0.4)

    def test_zero_fuzziness_when_only_true_label(self):
        m = ObservedFuzziness()
        p_values = {1: 0.9}
        result = m.update(y=1, p_values=p_values)
        assert result == 0.0

    def test_raises_without_p_values(self):
        m = ObservedFuzziness()
        Gamma = DiscretePredictionSet(np.array([1]), epsilon=0.1)
        with pytest.raises(ValueError):
            m.update(y=1, Gamma=Gamma)


class TestSetSize:
    def test_size(self):
        m = SetSize()
        Gamma = DiscretePredictionSet(np.array([0, 1, 2]), epsilon=0.1)
        assert m.update(y=1, Gamma=Gamma) == 3.0

    def test_empty_set(self):
        m = SetSize()
        Gamma = DiscretePredictionSet(np.array([]), epsilon=0.1)
        assert m.update(y=1, Gamma=Gamma) == 0.0


class TestIntervalWidth:
    def test_finite_interval(self):
        m = IntervalWidth()
        Gamma = ContinuousPredictionSet([(1.0, 3.0)], 0.1)
        assert np.isclose(m.update(y=2.0, Gamma=Gamma), 2.0)

    def test_zero_width(self):
        m = IntervalWidth()
        Gamma = ContinuousPredictionSet([(5.0, 5.0)], 0.1)
        assert m.update(y=5.0, Gamma=Gamma) == 0.0


class TestWinklerScore:
    def test_no_penalty_when_covered(self):
        m = WinklerScore()
        Gamma = ContinuousPredictionSet([(0.0, 2.0)], 0.1)
        result = m.update(y=1.0, Gamma=Gamma, epsilon=0.1)
        assert np.isclose(result, 2.0)

    def test_penalty_below(self):
        m = WinklerScore()
        Gamma = ContinuousPredictionSet([(2.0, 4.0)], 0.1)
        result = m.update(y=1.0, Gamma=Gamma, epsilon=0.1)
        expected = 2.0 + (2.0 / 0.1) * (2.0 - 1.0)
        assert np.isclose(result, expected)

    def test_penalty_above(self):
        m = WinklerScore()
        Gamma = ContinuousPredictionSet([(0.0, 2.0)], 0.1)
        result = m.update(y=5.0, Gamma=Gamma, epsilon=0.1)
        expected = 2.0 + (2.0 / 0.1) * (5.0 - 2.0)
        assert np.isclose(result, expected)

    def test_uses_gamma_epsilon_if_not_provided(self):
        m = WinklerScore()
        Gamma = ContinuousPredictionSet([(0.0, 2.0)], 0.1)
        result = m.update(y=1.0, Gamma=Gamma)
        assert np.isclose(result, 2.0)


class TestMetrics:
    def test_composition_via_add(self):
        m = ErrorRate() + IntervalWidth()
        assert isinstance(m, Metrics)
        assert len(m) == 2

    def test_triple_composition(self):
        m = ErrorRate() + IntervalWidth() + WinklerScore()
        assert len(m) == 3

    def test_update_all(self):
        m = ErrorRate() + IntervalWidth()
        Gamma = ContinuousPredictionSet([(0.0, 2.0)], 0.1)
        m.update(y=1.0, Gamma=Gamma)
        result = m.get()
        assert result["ErrorRate"] == 0.0
        assert np.isclose(result["IntervalWidth"], 2.0)

    def test_getitem_by_name(self):
        m = ErrorRate() + IntervalWidth()
        assert m["ErrorRate"].name == "ErrorRate"

    def test_getitem_by_index(self):
        m = ErrorRate() + IntervalWidth()
        assert m[0].name == "ErrorRate"

    def test_repr(self):
        m = ErrorRate()
        Gamma = DiscretePredictionSet(np.array([1]), epsilon=0.1)
        m.update(y=1, Gamma=Gamma)
        assert "ErrorRate" in repr(m)

    def test_reset(self):
        m = ErrorRate()
        Gamma = DiscretePredictionSet(np.array([0]), epsilon=0.1)
        m.update(y=1, Gamma=Gamma)
        m.reset()
        assert m.get() == 0.0
        assert len(m.values) == 0

    def test_cumulative_mean(self):
        m = ErrorRate()
        Gamma_hit = DiscretePredictionSet(np.array([1]), epsilon=0.1)
        Gamma_miss = DiscretePredictionSet(np.array([0]), epsilon=0.1)
        m.update(y=1, Gamma=Gamma_hit)
        m.update(y=1, Gamma=Gamma_miss)
        m.update(y=1, Gamma=Gamma_hit)
        expected = np.array([0.0, 0.5, 1 / 3])
        np.testing.assert_allclose(m.cumulative_mean(), expected)


# ---------------------------------------------------------------------------
# Venn prediction metrics
# ---------------------------------------------------------------------------


class TestBrierScore:
    def test_perfect_binary_prediction(self):
        # Predict y=1 with certainty: point = [0, 1]
        venn = VennPrediction.binary(1.0, 1.0)
        m = BrierScore()
        result = m.update(y=1, venn=venn)
        assert np.isclose(result, 0.0)

    def test_worst_binary_prediction(self):
        # Predict y=0 with certainty when y=1: point = [1, 0]
        venn = VennPrediction.binary(0.0, 0.0)
        m = BrierScore()
        result = m.update(y=1, venn=venn)
        # Brier = (0-1)^2 + (1-0)^2 = 2.0
        assert np.isclose(result, 2.0)

    def test_uniform_binary(self):
        # p0=0.5, p1=0.5 → point = [0.5, 0.5]
        venn = VennPrediction.binary(0.5, 0.5)
        m = BrierScore()
        result = m.update(y=1, venn=venn)
        # Brier = (0.5-0)^2 + (0.5-1)^2 = 0.25 + 0.25 = 0.5
        assert np.isclose(result, 0.5)

    def test_multiclass(self):
        # 3-class, hypothesis rows all predict [0.2, 0.3, 0.5]
        probs = np.array([[0.2, 0.3, 0.5]] * 3)
        venn = VennPrediction(probs, np.array([0, 1, 2]))
        m = BrierScore()
        result = m.update(y=2, venn=venn)
        # point = [0.2, 0.3, 0.5], indicator = [0, 0, 1]
        # Brier = (0.2)^2 + (0.3)^2 + (0.5-1)^2 = 0.04 + 0.09 + 0.25 = 0.38
        assert np.isclose(result, 0.38)

    def test_requires_venn_kwarg(self):
        m = BrierScore()
        with pytest.raises(ValueError, match="requires venn"):
            m.update(y=1)


class TestLogLoss:
    def test_perfect_prediction(self):
        venn = VennPrediction.binary(1.0, 1.0)
        m = LogLoss()
        result = m.update(y=1, venn=venn)
        # With no upper clip, -log(1.0) = 0.0 exactly
        assert result == 0.0

    def test_uniform_binary(self):
        venn = VennPrediction.binary(0.5, 0.5)
        m = LogLoss()
        result = m.update(y=1, venn=venn)
        assert np.isclose(result, np.log(2))

    def test_near_zero_clips(self):
        # Predicts p(y=1) ≈ 0 when y=1 → should not be inf
        venn = VennPrediction.binary(0.0, 0.0)
        m = LogLoss()
        result = m.update(y=1, venn=venn)
        assert np.isfinite(result)
        assert result > 30  # -log(1e-15) ≈ 34.5

    def test_multiclass(self):
        probs = np.array([[0.2, 0.3, 0.5]] * 3)
        venn = VennPrediction(probs, np.array([0, 1, 2]))
        m = LogLoss()
        result = m.update(y=2, venn=venn)
        # point = [0.2, 0.3, 0.5], -log(0.5) = log(2)
        assert np.isclose(result, np.log(2))

    def test_requires_venn_kwarg(self):
        m = LogLoss()
        with pytest.raises(ValueError, match="requires venn"):
            m.update(y=0)


class TestWidth:
    def test_binary_sharp(self):
        # p0 = p1 = 0.7 → width = 0
        venn = VennPrediction.binary(0.7, 0.7)
        m = Width()
        result = m.update(y=1, venn=venn)
        assert np.isclose(result, 0.0)

    def test_binary_wide(self):
        # p0=0.2, p1=0.9 → probs = [[0.8, 0.2], [0.1, 0.9]]
        # col 0: max=0.8, min=0.1, width=0.7
        # col 1: max=0.9, min=0.2, width=0.7
        # mean = 0.7
        venn = VennPrediction.binary(0.2, 0.9)
        m = Width()
        result = m.update(y=1, venn=venn)
        assert np.isclose(result, 0.7)

    def test_multiclass(self):
        probs = np.array(
            [
                [0.5, 0.3, 0.2],
                [0.1, 0.6, 0.3],
                [0.2, 0.2, 0.6],
            ]
        )
        venn = VennPrediction(probs, np.array([0, 1, 2]))
        m = Width()
        result = m.update(y=0, venn=venn)
        # col 0: max=0.5, min=0.1 → 0.4
        # col 1: max=0.6, min=0.2 → 0.4
        # col 2: max=0.6, min=0.2 → 0.4
        # mean = 0.4
        assert np.isclose(result, 0.4)

    def test_requires_venn_kwarg(self):
        m = Width()
        with pytest.raises(ValueError, match="requires venn"):
            m.update(y=0)

    def test_composable_with_other_venn_metrics(self):
        venn = VennPrediction.binary(0.3, 0.8)
        metric = BrierScore() + LogLoss() + Width()
        metric.update(y=1, venn=venn)
        result = metric.get()
        assert "BrierScore" in result
        assert "LogLoss" in result
        assert "Width" in result


# ---------------------------------------------------------------------------
# CPD scoring metrics
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_cpd():
    """Build a Ridge CPD from synthetic data."""
    from online_cp.CPS import RidgePredictionMachine

    rng = np.random.default_rng(789)
    N = 50
    X = rng.normal(size=(N, 2))
    beta = np.array([1.0, -0.5])
    Y = X @ beta + rng.normal(scale=0.5, size=N)
    cps = RidgePredictionMachine(a=1.0, warnings=False)
    cps.learn_initial_training_set(X[:40], Y[:40])
    return cps.predict_cpd(X[40]), Y[40]



class TestCrispCRPS:
    def test_nonnegative(self, simple_cpd):
        cpd, y = simple_cpd
        m = CrispCRPS()
        score = m.update(y=y, cpd=cpd)
        assert score >= 0.0

    def test_finite(self, simple_cpd):
        cpd, y = simple_cpd
        m = CrispCRPS()
        score = m.update(y=y, cpd=cpd, tau=0.5)
        assert np.isfinite(score)

    def test_requires_cpd(self, simple_cpd):
        cpd, y = simple_cpd
        m = CrispCRPS()
        with pytest.raises(ValueError, match="cpd"):
            m.update(y=y)

    def test_zero_at_perfect_prediction(self):
        """If y equals a critical point that is the top of the crisp CDF
        (i.e. Q_crisp(y)=1) the score is small; a degenerate 1-point CPD with
        y == C_1 gives exactly 0."""
        from online_cp.CPS import NearestNeighboursPredictiveDistributionFunction

        # Single finite critical point C_1=0.0; Q_crisp(t) = 1{t >= 0}.
        # With y = 0.0, Q_crisp(y) = 1 and the integral over [C_1, inf) is
        # (1-1)^2 * width = 0 on the support; below C_1 the CDF is 0 and the
        # Heaviside is 0, so the whole score is 0.
        cpd = NearestNeighboursPredictiveDistributionFunction(
            np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([0.0, np.inf])
        )
        assert CrispCRPS()._score(0.0, cpd=cpd) == 0.0

    def test_analytical_energy_formula(self, simple_cpd):
        """CrispCRPS must equal the closed-form energy/CRPS identity for the
        crisp empirical CDF:

            CRPS(Q_crisp, y) = (1/n) * sum_i |C_i - y|
                                - (1/n^2) * sum_i (2*i - 1 - n) * C_(i)

        where C_(i) are the order statistics of the finite critical points.
        """
        cpd, y = simple_cpd
        C = np.sort(cpd.Y[np.isfinite(cpd.Y)])
        n = len(C)
        # Term 1: (1/n) * sum |C_i - y|
        term1 = np.mean(np.abs(C - y))
        # Term 2: (1/n^2) * sum (2*i - 1 - n) * C_(i), with i = 1..n
        idx = np.arange(1, n + 1)
        term2 = np.sum((2 * idx - 1 - n) * C) / (n * n)
        expected = term1 - term2
        score = CrispCRPS()._score(y, cpd=cpd)
        assert np.isclose(score, expected, rtol=1e-10, atol=1e-12)

    def test_single_point_returns_abs(self):
        """For n = 1 the crisp CDF is 1{t >= C_1} and the score is |C_1 - y|."""
        from online_cp.CPS import NearestNeighboursPredictiveDistributionFunction

        cpd = NearestNeighboursPredictiveDistributionFunction(
            np.array([0.0, 1.0]), np.array([0.0, 1.0]), np.array([3.0, np.inf])
        )
        assert np.isclose(CrispCRPS()._score(1.0, cpd=cpd), abs(3.0 - 1.0), rtol=1e-12)

    def test_tied_critical_points(self):
        """Duplicate critical points must not crash and must match the
        closed-form energy formula (which is defined for tied order
        statistics as well)."""
        from online_cp.CPS import NearestNeighboursPredictiveDistributionFunction

        # C = [1, 1, 2] (two ties at 1.0), L/U consistent with a 3-level CPD.
        cpd = NearestNeighboursPredictiveDistributionFunction(
            np.array([0.0, 1.0 / 3, 2.0 / 3, 1.0 - 1.0 / 3]),
            np.array([1.0 / 3, 2.0 / 3, 1.0 / 3 + 1.0 / 3, 1.0]),
            np.array([-np.inf, 1.0, 1.0, 2.0, np.inf]),
        )
        y = 1.5
        C = np.sort(cpd.Y[np.isfinite(cpd.Y)])
        assert np.array_equal(C, np.array([1.0, 1.0, 2.0]))
        n = len(C)
        idx = np.arange(1, n + 1)
        expected = np.mean(np.abs(C - y)) - np.sum((2 * idx - 1 - n) * C) / (n * n)
        assert np.isclose(CrispCRPS()._score(y, cpd=cpd), expected, rtol=1e-10, atol=1e-12)

    def test_y_outside_support(self):
        """Outcomes far below / above [C_1, C_n] must be finite and
        non-negative (the crisp CDF saturates at 0 and 1 on the tails)."""
        cpd, y0 = _make_ridge_cpd(np.random.default_rng(99), 20)
        C = cpd.Y[np.isfinite(cpd.Y)]
        for y in (C[0] - 100.0, C[-1] + 100.0, y0):
            score = CrispCRPS()._score(y, cpd=cpd)
            assert np.isfinite(score) and score >= 0.0

    def test_tau_invariance(self, simple_cpd):
        """The score is independent of tau (accepted but ignored)."""
        cpd, y = simple_cpd
        base = CrispCRPS()._score(y, cpd=cpd)
        for tau in (0.0, 0.25, 0.5, 0.75, 1.0):
            assert np.isclose(CrispCRPS()._score(y, cpd=cpd, tau=tau), base, rtol=1e-12)

    def test_running_mean_accumulates(self, simple_cpd):
        cpd, y = simple_cpd
        m = CrispCRPS()
        s1 = m.update(y=y, cpd=cpd)
        s2 = m.update(y=y, cpd=cpd)
        assert np.isclose(m.get(), 0.5 * (s1 + s2))
        assert len(m.values) == 2


def _make_ridge_cpd(rng, n_train, a=1.0):
    """Build a Ridge CPD and return (cpd, y_true) with a fresh test point."""
    from online_cp.CPS import RidgePredictionMachine

    N = n_train + 1
    X = rng.normal(size=(N, 2))
    Y = X @ rng.normal(size=2) + rng.normal(scale=rng.uniform(0.1, 2.0), size=N)
    cps = RidgePredictionMachine(a=a, warnings=False)
    cps.learn_initial_training_set(X[:n_train], Y[:n_train])
    return cps.predict_cpd(X[n_train]), Y[n_train]


# ---------------------------------------------------------------------------
# CalibrationError tests
# ---------------------------------------------------------------------------

from online_cp.metrics import CalibrationError  # noqa: E402


class TestCalibrationError:
    def test_binary_perfect_calibration(self):
        """Predictions perfectly matching outcomes → ECE ≈ 0."""
        m = CalibrationError()
        # Predict P(y=1) = 0.9, outcome is 1
        venn = VennPrediction.binary(0.9, 0.9)
        m.update(y=1, venn=venn)
        # Predict P(y=1) = 0.1, outcome is 0
        venn = VennPrediction.binary(0.1, 0.1)
        m.update(y=0, venn=venn)
        # With only 2 points the ECE is basically |0.9 - 1| + |0.1 - 0| / 2
        # but with binning the values are in separate bins
        assert m.ece(n_bins=10) < 0.15

    def test_binary_miscalibrated(self):
        """Overconfident predictions → high ECE."""
        m = CalibrationError()
        # Always predict P(y=1) = 0.99 but only half the time y=1
        venn_conf = VennPrediction.binary(0.99, 0.99)
        for _ in range(10):
            m.update(y=1, venn=venn_conf)
        for _ in range(10):
            m.update(y=0, venn=venn_conf)
        # ECE should be high: predicted ~0.99, actual 0.5
        assert m.ece(n_bins=5) > 0.4

    def test_use_hypothesis_true(self):
        """use_hypothesis=True picks probs[label_idx, pos_idx]."""
        # probs[1,1] = P^{y=1}(y=1) = p1 = 0.8
        venn = VennPrediction.binary(0.3, 0.8)
        m = CalibrationError(use_hypothesis=True)
        score = m.update(y=1, venn=venn)
        # indicator = 1, pred_prob = probs[1, 1] = 0.8
        assert np.isclose(score, abs(0.8 - 1.0))

    def test_use_hypothesis_false(self):
        """use_hypothesis=False picks venn.point[pos_idx]."""
        venn = VennPrediction.binary(0.3, 0.8)
        m = CalibrationError(use_hypothesis=False)
        score = m.update(y=1, venn=venn)
        # point = mean of [[0.7, 0.3], [0.2, 0.8]] = [0.45, 0.55] → normalized
        expected_prob = venn.point[1]
        assert np.isclose(score, abs(expected_prob - 1.0))

    def test_max_history_truncates(self):
        m = CalibrationError(max_history=3)
        venn = VennPrediction.binary(0.6, 0.6)
        for _ in range(10):
            m.update(y=1, venn=venn)
        assert len(m._pairs) == 3
        assert len(m.predicted) == 3
        assert len(m.observed) == 3
        # _values and _n should also be bounded (not grow unboundedly)
        assert len(m._values) == 3
        assert m._n == 3

    def test_reset_clears_pairs(self):
        """Regression test: reset() must clear _pairs (not just _values/_sum/_n)."""
        m = CalibrationError()
        venn = VennPrediction.binary(0.7, 0.7)
        m.update(y=1, venn=venn)
        assert len(m._pairs) == 1
        m.reset()
        assert len(m._pairs) == 0
        assert m._n == 0
        assert m.predicted.shape == (0,)
        assert m.observed.shape == (0,)

    def test_predicted_and_observed_properties(self):
        m = CalibrationError()
        venn_pos = VennPrediction.binary(0.9, 0.9)
        venn_neg = VennPrediction.binary(0.2, 0.2)
        m.update(y=1, venn=venn_pos)
        m.update(y=0, venn=venn_neg)
        assert len(m.predicted) == 2
        assert len(m.observed) == 2
        # y=1 is the positive class → indicator=1
        assert m.observed[0] == 1
        # y=0 is not the positive class → indicator=0
        assert m.observed[1] == 0

    def test_empty_returns_zero_ece(self):
        m = CalibrationError()
        assert m.ece() == 0.0
        p, o, c = m.bin_data()
        assert len(p) == 0
        assert len(o) == 0
        assert len(c) == 0

    def test_ece_quantile_strategy(self):
        m = CalibrationError()
        venn = VennPrediction.binary(0.7, 0.7)
        for _ in range(20):
            m.update(y=1, venn=venn)
        # Should not raise, returns a finite ECE
        ece_val = m.ece(n_bins=5, strategy="quantile")
        assert np.isfinite(ece_val)

    def test_ece_invalid_strategy_raises(self):
        m = CalibrationError()
        venn = VennPrediction.binary(0.5, 0.5)
        m.update(y=1, venn=venn)
        with pytest.raises(ValueError, match="Unknown strategy"):
            m.ece(strategy="invalid")

    def test_bin_data_shape(self):
        m = CalibrationError()
        venn = VennPrediction.binary(0.7, 0.7)
        for _ in range(20):
            m.update(y=1, venn=venn)
            m.update(y=0, venn=venn)
        mean_pred, frac_pos, counts = m.bin_data(n_bins=5)
        # All outputs should have same length (≤ n_bins, empty bins dropped)
        assert len(mean_pred) == len(frac_pos) == len(counts)
        assert len(mean_pred) <= 5
        assert counts.sum() == 40

    def test_target_class_explicit(self):
        """target_class parameter lets user specify which class to track."""
        probs = np.array([[0.5, 0.3, 0.2]] * 3)
        venn = VennPrediction(probs, np.array([0, 1, 2]))
        m = CalibrationError(target_class=2)
        score = m.update(y=2, venn=venn)
        # point = [0.5, 0.3, 0.2] normalized → same. pred_prob = point[2] = 0.2
        # indicator = 1 (label_idx=2 == pos_idx=2)
        expected_prob = venn.point[2]
        assert np.isclose(score, abs(expected_prob - 1.0))

    def test_multiclass_without_target_class_raises(self):
        """Multiclass (|Y|>2) without target_class raises ValueError."""
        probs = np.array([[0.5, 0.3, 0.2]] * 3)
        venn = VennPrediction(probs, np.array([0, 1, 2]))
        m = CalibrationError()
        with pytest.raises(ValueError, match="target_class must be specified"):
            m.update(y=1, venn=venn)

    def test_target_class_not_in_label_space_raises(self):
        venn = VennPrediction.binary(0.5, 0.5)
        m = CalibrationError(target_class=99)
        with pytest.raises(ValueError, match="target_class=99"):
            m.update(y=0, venn=venn)


# ---------------------------------------------------------------------------
# Validation regression tests
# ---------------------------------------------------------------------------


class TestValidation:
    def test_brier_score_unknown_label_raises(self):
        venn = VennPrediction.binary(0.5, 0.5)
        m = BrierScore()
        with pytest.raises(ValueError, match="not found in label_space"):
            m.update(y=99, venn=venn)

    def test_logloss_unknown_label_raises(self):
        venn = VennPrediction.binary(0.5, 0.5)
        m = LogLoss()
        with pytest.raises(ValueError, match="not found in label_space"):
            m.update(y=99, venn=venn)

    def test_calibration_error_unknown_label_raises(self):
        venn = VennPrediction.binary(0.5, 0.5)
        m = CalibrationError()
        with pytest.raises(ValueError, match="not found in label_space"):
            m.update(y=99, venn=venn)

    def test_winkler_epsilon_zero_raises(self):
        m = WinklerScore()
        Gamma = ContinuousPredictionSet([(1.0, 3.0)], 0.1)
        with pytest.raises(ValueError, match="epsilon must be positive"):
            m.update(y=2.0, Gamma=Gamma, epsilon=0.0)

    def test_winkler_epsilon_negative_raises(self):
        m = WinklerScore()
        Gamma = ContinuousPredictionSet([(1.0, 3.0)], 0.1)
        with pytest.raises(ValueError, match="epsilon must be positive"):
            m.update(y=2.0, Gamma=Gamma, epsilon=-0.1)

    def test_duplicate_metric_names_raises(self):
        with pytest.raises(ValueError, match="Duplicate metric names"):
            ErrorRate() + ErrorRate()

    def test_duplicate_names_in_metrics_init(self):
        with pytest.raises(ValueError, match="Duplicate metric names"):
            Metrics([ErrorRate(), ErrorRate()])

    def test_different_metric_names_ok(self):
        m = ErrorRate() + IntervalWidth()
        assert len(m) == 2
