"""Tests for Deflated Sharpe Ratio (DSR) analysis."""

import pytest
import numpy as np
from quant_research.validation.dsr import DSRAnalyzer, DSRResult


class TestDSRAnalyzer:
    def test_positive_sharpe_passes_default(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=1.5, n_obs=252, n_trials=10)
        assert result.passes
        assert np.isfinite(result.dsr)

    def test_negative_sharpe_may_fail(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=-0.5, n_obs=252, n_trials=10)
        assert not result.passes

    def test_single_observation_returns_zero(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=1.0, n_obs=1, n_trials=10)
        assert result.dsr == 0.0
        assert not result.passes

    def test_single_trial_no_correction(self):
        analyzer = DSRAnalyzer({})
        result_1 = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=1)
        result_100 = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=100)
        # More trials = stricter correction = lower DSR
        assert result_1.dsr >= result_100.dsr

    def test_cornish_fisher_expansion(self):
        """Non-zero skew/kurt should produce different DSR than normal."""
        analyzer = DSRAnalyzer({})
        normal = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=10, skewness=0.0, kurtosis=0.0)
        skewed = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=10, skewness=-1.0, kurtosis=5.0)
        assert not np.isclose(normal.dsr, skewed.dsr)

    def test_nan_skew_treated_as_zero(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=10, skewness=np.nan, kurtosis=3.0)
        assert np.isfinite(result.dsr)

    def test_nan_kurtosis_treated_as_zero(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=10, skewness=0.0, kurtosis=np.nan)
        assert np.isfinite(result.dsr)

    def test_infinite_dsr_clamped_to_zero(self):
        """Extreme inputs shouldn't produce inf DSR."""
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=100, n_obs=252, n_trials=1)
        assert np.isfinite(result.dsr)

    def test_pvalue_is_between_zero_and_one(self):
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=10)
        assert 0.0 <= result.dsr_pvalue <= 1.0

    def test_custom_threshold(self):
        analyzer = DSRAnalyzer({"dsr_threshold": 0.0})
        result = analyzer.compute_dsr(sharpe=0.1, n_obs=252, n_trials=10)
        # sharpe=0.1 annualized with 10 trials — dsr should be negative, so passes=False
        assert result.passes is False
        assert result.dsr < 0.0

    def test_dsr_pvalue_at_zero(self):
        """With dsr=0, pvalue should be 1.0 (50th percentile)."""
        analyzer = DSRAnalyzer({})
        result = analyzer.compute_dsr(sharpe=0.0, n_obs=252, n_trials=1)
        assert result.dsr_pvalue == 1.0

    def test_many_trials_dsr_decreases(self):
        """DSR should decrease (become more conservative) with more trials."""
        analyzer = DSRAnalyzer({})
        dsrs = []
        for trials in [1, 10, 100, 1000]:
            result = analyzer.compute_dsr(sharpe=1.0, n_obs=252, n_trials=trials)
            dsrs.append(result.dsr)
        # Each additional trial should not increase DSR
        for i in range(1, len(dsrs)):
            assert dsrs[i] <= dsrs[i - 1] + 1e-10


class TestDSRResult:
    def test_dataclass(self):
        result = DSRResult(dsr=1.5, dsr_pvalue=0.05, n_trials=10, sharpe_ratio=1.2, passes=True)
        assert result.dsr == 1.5
        assert result.dsr_pvalue == 0.05
        assert result.n_trials == 10
        assert result.sharpe_ratio == 1.2
        assert result.passes is True

    def test_default_passes_false(self):
        result = DSRResult(dsr=-2.0, dsr_pvalue=0.95, n_trials=1, sharpe_ratio=0.0, passes=False)
        assert not result.passes
