"""Tests for PBO (Probability of Backtest Overfitting) analysis."""

import pytest
import numpy as np
from quant_research.validation.pbo import PBOAnalyzer, PBOResult


class TestPBOAnalyzer:
    def test_pbo_zero_when_best_is_consistently_best(self):
        """When the best IS param is always best OOS, PBO should be 0."""
        n_combos, n_paths = 10, 20
        rng = np.random.default_rng(42)
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))
        # Make combo 0 always best IS
        is_metrics[0, :] = 2.0
        # Make combo 0 always best OOS
        oos_metrics = rng.normal(0, 1, (n_combos, n_paths))
        oos_metrics[0, :] = 2.0

        cpcv_paths = [
            {"metrics": {"oos_metrics": {i: float(oos_metrics[i, j])
                                         for i in range(n_combos)}}}
            for j in range(n_paths)
        ]

        analyzer = PBOAnalyzer({"pbo_threshold": 0.95})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert result.pbo < 0.1

    def test_pbo_one_when_best_is_always_worst_oos(self):
        """When the best IS param is consistently worst OOS, PBO should be 1."""
        n_combos, n_paths = 10, 20
        rng = np.random.default_rng(42)
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))
        is_metrics[0, :] = 2.0  # combo 0 best IS
        oos_metrics = rng.normal(0, 1, (n_combos, n_paths))
        oos_metrics[0, :] = -2.0  # combo 0 worst OOS

        cpcv_paths = [
            {"metrics": {"oos_metrics": {i: float(oos_metrics[i, j])
                                         for i in range(n_combos)}}}
            for j in range(n_paths)
        ]

        analyzer = PBOAnalyzer({"pbo_threshold": 0.95})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert result.pbo >= 0.85

    def test_single_combo_returns_undefined_pbo(self):
        is_metrics = np.random.default_rng(42).normal(0, 1, (1, 10))
        cpcv_paths = [{"metrics": {"oos_metrics": {0: 0.5}}}] * 10
        analyzer = PBOAnalyzer({})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert result.pbo == 0.5
        assert not result.passes

    def test_no_valid_oos_metrics(self):
        is_metrics = np.random.default_rng(42).normal(0, 1, (3, 5))
        cpcv_paths = [{"metrics": {"oos_metrics": {}}}] * 5
        analyzer = PBOAnalyzer({})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert result.pbo == 1.0

    def test_bootstrap_ci_returns_valid_range(self):
        n_combos, n_paths = 5, 30
        rng = np.random.default_rng(42)
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))
        is_metrics[0, :] = 2.0
        oos_metrics = rng.normal(0, 1, (n_combos, n_paths))
        oos_metrics[0, :] = 2.0

        cpcv_paths = [
            {"metrics": {"oos_metrics": {i: float(oos_metrics[i, j])
                                         for i in range(n_combos)}}}
            for j in range(n_paths)
        ]

        analyzer = PBOAnalyzer({"bootstrap_samples": 500})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert result.pbo_ci[0] <= result.pbo <= result.pbo_ci[1]

    def test_passes_when_below_threshold(self):
        n_combos, n_paths = 5, 20
        rng = np.random.default_rng(42)
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))
        is_metrics[0, :] = 2.0
        oos_metrics = rng.normal(0, 1, (n_combos, n_paths))
        oos_metrics[0, :] = 2.0

        cpcv_paths = [
            {"metrics": {"oos_metrics": {i: float(oos_metrics[i, j])
                                         for i in range(n_combos)}}}
            for j in range(n_paths)
        ]

        analyzer = PBOAnalyzer({"pbo_threshold": 0.95})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert result.passes

    def test_fails_when_above_threshold(self):
        n_combos, n_paths = 3, 10
        rng = np.random.default_rng(42)
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))
        is_metrics[0, :] = 2.0
        oos_metrics = rng.normal(0, 1, (n_combos, n_paths))
        oos_metrics[0, :] = -2.0

        cpcv_paths = [
            {"metrics": {"oos_metrics": {i: float(oos_metrics[i, j])
                                         for i in range(n_combos)}}}
            for j in range(n_paths)
        ]

        analyzer = PBOAnalyzer({"pbo_threshold": 0.30})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert not result.passes

    def test_rank_correlation_is_sensible(self):
        n_combos, n_paths = 10, 20
        rng = np.random.default_rng(42)
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))
        oos_metrics = is_metrics + rng.normal(0, 0.01, (n_combos, n_paths))  # nearly identical

        cpcv_paths = [
            {"metrics": {"oos_metrics": {i: float(oos_metrics[i, j])
                                         for i in range(n_combos)}}}
            for j in range(n_paths)
        ]

        analyzer = PBOAnalyzer({})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert result.rank_correlation > 0.5  # should be high when IS~=OOS

    def test_pbo_result_dataclass(self):
        result = PBOResult(
            pbo=0.3, pbo_ci=(0.2, 0.4),
            best_params_idx=5, best_params_in_sample=1.5,
            best_params_oos_mean=1.2, best_params_oos_median=1.1,
            rank_correlation=0.6, passes=True,
        )
        assert result.pbo == 0.3
        assert result.pbo_ci == (0.2, 0.4)
        assert result.best_params_idx == 5
        assert result.passes is True

    def test_large_bootstrap_samples_no_error(self):
        n_combos, n_paths = 5, 50
        rng = np.random.default_rng(42)
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))
        oos_metrics = rng.normal(0, 1, (n_combos, n_paths))

        cpcv_paths = [
            {"metrics": {"oos_metrics": {i: float(oos_metrics[i, j])
                                         for i in range(n_combos)}}}
            for j in range(n_paths)
        ]

        analyzer = PBOAnalyzer({"bootstrap_samples": 5000})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert isinstance(result.pbo, float)
        assert 0.0 <= result.pbo <= 1.0

    def test_partial_oos_metrics(self):
        """When some paths have missing OOS data, should still compute."""
        n_combos, n_paths = 5, 10
        rng = np.random.default_rng(42)
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))

        cpcv_paths = []
        for j in range(n_paths):
            if j < 5:
                cpcv_paths.append({"metrics": {"oos_metrics": {}}}),
            else:
                oos_vals = {i: float(rng.normal(0, 1))
                            for i in range(n_combos)}
                cpcv_paths.append({"metrics": {"oos_metrics": oos_vals}})

        analyzer = PBOAnalyzer({})
        result = analyzer.compute_pbo(cpcv_paths, is_metrics)
        assert isinstance(result.pbo, float)
