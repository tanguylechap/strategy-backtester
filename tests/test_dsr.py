"""Tests for Deflated Sharpe Ratio (DSR) probability analysis."""
import numpy as np
import pytest

from quant_research.validation.dsr import DSRAnalyzer, DSRResult


class TestDSRAnalyzer:
    def test_strong_sharpe_passes_default(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=4.0, n_obs=252, n_trials=10)
        assert result.passes
        assert 0.0 <= result.dsr <= 1.0

    def test_negative_sharpe_may_fail(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=-0.5, n_obs=252, n_trials=10)
        assert not result.passes
        assert result.dsr < 0.5

    def test_single_observation_returns_zero(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=1.0, n_obs=1, n_trials=10)
        assert result.dsr == 0.0
        assert not result.passes

    def test_single_trial_no_correction(self):
        analyzer = DSRAnalyzer({})
        result_1 = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=1)
        result_100 = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=100)
        assert result_1.dsr >= result_100.dsr

    def test_skew_kurt_change_dsr(self):
        analyzer = DSRAnalyzer({})
        normal = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=10, skewness=0.0, kurtosis=0.0)
        skewed = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=10, skewness=-1.0, kurtosis=5.0)
        assert not np.isclose(normal.dsr, skewed.dsr)

    def test_nan_skew_treated_as_zero(self):
        result = DSRAnalyzer({}).compute_dsr(sharpe=1.0, n_obs=252, n_trials=10, skewness=np.nan, kurtosis=0.0)
        assert np.isfinite(result.dsr)

    def test_nan_kurtosis_treated_as_zero(self):
        result = DSRAnalyzer({}).compute_dsr(sharpe=1.0, n_obs=252, n_trials=10, skewness=0.0, kurtosis=np.nan)
        assert np.isfinite(result.dsr)

    def test_extreme_inputs_are_bounded(self):
        result = DSRAnalyzer({}).compute_dsr(sharpe=100, n_obs=252, n_trials=1)
        assert 0.0 <= result.dsr <= 1.0
        assert np.isfinite(result.dsr)

    def test_pvalue_is_between_zero_and_one(self):
        result = DSRAnalyzer({}).compute_dsr(sharpe=1.0, n_obs=252, n_trials=10)
        assert 0.0 <= result.dsr_pvalue <= 1.0
        assert result.dsr_pvalue == pytest.approx(1.0 - result.dsr)

    def test_custom_threshold(self):
        analyzer = DSRAnalyzer({"dsr_threshold": 0.99})
        result = analyzer.compute_dsr(sharpe=0.1, n_obs=252, n_trials=10)
        assert result.passes is False
        assert result.dsr < 0.99

    def test_zero_sharpe_single_trial_is_half_probability(self):
        result = DSRAnalyzer({}).compute_dsr(sharpe=0.0, n_obs=252, n_trials=1)
        assert result.dsr == pytest.approx(0.5)
        assert result.dsr_pvalue == pytest.approx(0.5)

    def test_many_trials_dsr_decreases(self):
        analyzer = DSRAnalyzer({})
        dsrs = [analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=t).dsr
                for t in [1, 10, 100, 1000]]
        for previous, current in zip(dsrs, dsrs[1:]):
            assert current <= previous + 1e-10


class TestDSRResult:
    def test_dataclass(self):
        result = DSRResult(dsr=0.95, dsr_pvalue=0.05, n_trials=10, sharpe_ratio=1.2, passes=True)
        assert result.dsr == 0.95
        assert result.dsr_pvalue == 0.05
        assert result.n_trials == 10
        assert result.sharpe_ratio == 1.2
        assert result.passes is True

    def test_default_passes_false(self):
        result = DSRResult(dsr=0.2, dsr_pvalue=0.8, n_trials=1, sharpe_ratio=0.0, passes=False)
        assert not result.passes
