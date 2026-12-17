"""Tests for RegimeAnalyzer — regime classification across CPCV paths."""

import pytest
import numpy as np
import pandas as pd
from quant_research.validation.regime import RegimeAnalyzer, RegimeResult


class TestRegimeAnalyzer:
    def test_empty_cpcv_paths_returns_not_passed(self):
        analyzer = RegimeAnalyzer({})
        result = analyzer.analyze([], pd.Series(dtype=float))
        assert isinstance(result, RegimeResult)
        assert not result.overall_passes
        assert result.regime_metrics == {}

    def test_single_path_single_regime(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        benchmark = pd.Series(rng.normal(0, 0.01, 252), index=dates)
        cpcv_paths = [{
            "test_start": dates[63],
            "test_end": dates[125],
            "metrics": {"sharpe_ratio": 1.5},
        }]
        analyzer = RegimeAnalyzer({})
        result = analyzer.analyze(cpcv_paths, benchmark)
        assert isinstance(result, RegimeResult)
        assert result.regime_distribution  # at least one regime identified
        for regime, data in result.regime_metrics.items():
            assert "mean_sharpe" in data
            assert "count" in data

    def test_multiple_paths_accumulate(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        benchmark = pd.Series(rng.normal(0, 0.01, 252), index=dates)
        cpcv_paths = [
            {"test_start": dates[63], "test_end": dates[94], "metrics": {"sharpe_ratio": 1.2}},
            {"test_start": dates[95], "test_end": dates[125], "metrics": {"sharpe_ratio": 0.8}},
            {"test_start": dates[126], "test_end": dates[157], "metrics": {"sharpe_ratio": 0.3}},
        ]
        analyzer = RegimeAnalyzer({})
        result = analyzer.analyze(cpcv_paths, benchmark)
        total_windows = sum(result.regime_distribution.values())
        assert total_windows <= len(cpcv_paths)

    def test_missing_sharpe_ratio_does_not_crash(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        benchmark = pd.Series(rng.normal(0, 0.01, 252), index=dates)
        cpcv_paths = [{
            "test_start": dates[63],
            "test_end": dates[125],
            "metrics": {"some_other_metric": 42},
        }]
        analyzer = RegimeAnalyzer({})
        result = analyzer.analyze(cpcv_paths, benchmark)
        # Should not crash — paths without sharpe are tracked in regime_distribution
        # but produce empty regime_metrics when no sharpe data exists
        assert result.regime_distribution != {} or not result.overall_passes
        # Empty regime_metrics is valid when no paths have sharpe_ratio
        assert isinstance(result.overall_passes, (bool, np.bool_))

    def test_missing_test_start_end_skips_path(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        benchmark = pd.Series(rng.normal(0, 0.01, 252), index=dates)
        cpcv_paths = [{"metrics": {"sharpe_ratio": 1.0}}]
        analyzer = RegimeAnalyzer({})
        result = analyzer.analyze(cpcv_paths, benchmark)
        # Without test_start/test_end no window can be classified point-in-time,
        # so the result is NOT tested (never a full-series look-ahead fallback).
        assert isinstance(result, RegimeResult)
        assert result.not_tested is True
        assert result.regime_distribution == {}
        assert isinstance(result.overall_passes, (bool, np.bool_))

    def test_custom_thresholds(self):
        config = {
            "min_sharpe_per_regime": {
                "Bull": 2.0,
                "Bear": 0.0,
            }
        }
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        benchmark = pd.Series(rng.normal(0.001, 0.01, 252), index=dates)
        cpcv_paths = [{
            "test_start": dates[63],
            "test_end": dates[125],
            "metrics": {"sharpe_ratio": 0.5},
        }]
        analyzer = RegimeAnalyzer(config)
        result = analyzer.analyze(cpcv_paths, benchmark)
        assert isinstance(result, RegimeResult)
        # Bull threshold is 2.0 but sharpe is 0.5, so Bull should not pass
        if "Bull" in result.regime_metrics:
            assert result.regime_metrics["Bull"]["mean_sharpe"] < 2.0
        # overall_passes should reflect the custom thresholds
        assert isinstance(result.overall_passes, (bool, np.bool_))

    def test_default_regime_thresholds(self):
        analyzer = RegimeAnalyzer({})
        assert analyzer.regime_thresholds["Low Vol"] == 0.5
        assert analyzer.regime_thresholds["High Vol"] == -0.5
        assert analyzer.regime_thresholds["Bull"] == 0.0
        assert analyzer.regime_thresholds["Bear"] == -1.0
        assert analyzer.regime_thresholds["Neutral"] == -1.0

    def test_regime_result_dataclass(self):
        result = RegimeResult(
            regime_metrics={"Bull": {"mean_sharpe": 1.5, "count": 3}},
            overall_passes=True,
            regime_distribution={"Bull": 3},
        )
        assert result.regime_metrics["Bull"]["mean_sharpe"] == 1.5
        assert result.overall_passes is True
        assert result.regime_distribution["Bull"] == 3
