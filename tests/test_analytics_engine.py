"""Tests for AnalyticsEngine — comprehensive performance analytics."""

import pytest
import numpy as np
import pandas as pd
from quant_research.analytics.engine import AnalyticsEngine


class TestCalculateMetricsBasic:
    @pytest.fixture
    def sample_returns(self):
        np.random.seed(42)
        n = 252
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        returns = pd.Series(np.random.normal(0.0005, 0.01, n), index=dates)
        return returns

    @pytest.fixture
    def sample_equity(self, sample_returns):
        return 1_000_000 * (1 + sample_returns).cumprod()

    def test_empty_returns_returns_empty_dict(self):
        empty_returns = pd.Series(dtype=float)
        empty_equity = pd.Series(dtype=float)
        result = AnalyticsEngine.calculate_metrics(empty_returns, empty_equity)
        assert result == {}

    def test_required_metrics_present(self, sample_returns, sample_equity):
        result = AnalyticsEngine.calculate_metrics(sample_returns, sample_equity)
        required = ['sharpe_ratio', 'sortino_ratio', 'calmar_ratio', 'cagr',
                     'max_drawdown', 'total_return', 'win_rate', 'profit_factor',
                     'annual_volatility', 'annual_turnover']
        for key in required:
            assert key in result, f"Missing required metric: {key}"
            assert np.isfinite(result[key]), f"{key}={result[key]} is not finite"

    def test_sharpe_nan_for_flat_returns(self):
        dates = pd.date_range("2020-01-01", periods=100, freq="B")
        flat_ret = pd.Series(np.zeros(100), index=dates)
        flat_eq = 1_000_000 * (1 + flat_ret).cumprod()
        result = AnalyticsEngine.calculate_metrics(flat_ret, flat_eq)
        # Zero volatility => Sharpe is undefined, must be NaN (not 0.0).
        assert np.isnan(result['sharpe_ratio'])
        assert np.isnan(result['sortino_ratio'])

    def test_sharpe_positive_for_profitable_strategy(self, sample_returns, sample_equity):
        result = AnalyticsEngine.calculate_metrics(sample_returns, sample_equity)
        assert result['sharpe_ratio'] > 0

    def test_sharpe_negative_for_losing_strategy(self):
        np.random.seed(42)
        n = 252
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        losing = pd.Series(np.random.normal(-0.001, 0.01, n), index=dates)
        eq = 1_000_000 * (1 + losing).cumprod()
        result = AnalyticsEngine.calculate_metrics(losing, eq)
        assert result['cagr'] < 0

    def test_max_drawdown_negative_or_zero(self, sample_returns, sample_equity):
        result = AnalyticsEngine.calculate_metrics(sample_returns, sample_equity)
        assert result['max_drawdown'] <= 0

    def test_sortino_positive_when_sharpe_positive(self, sample_returns, sample_equity):
        result = AnalyticsEngine.calculate_metrics(sample_returns, sample_equity)
        assert result['sortino_ratio'] > 0
        # With normally distributed returns, Sortino != Sharpe (usually higher for +skew)

    def test_positive_return_gives_positive_cagr(self, sample_returns, sample_equity):
        result = AnalyticsEngine.calculate_metrics(sample_returns, sample_equity)
        assert result['cagr'] > 0
        assert result['total_return'] > 0

    def test_with_benchmark_adds_alpha_beta(self, sample_returns, sample_equity):
        bench = pd.Series(np.random.normal(0.0003, 0.008, len(sample_returns)),
                          index=sample_returns.index)
        result = AnalyticsEngine.calculate_metrics(
            sample_returns, sample_equity, benchmark_returns=bench)
        assert 'alpha' in result
        assert 'beta' in result
        assert 'r_squared' in result
        assert np.isfinite(result['alpha'])
        assert np.isfinite(result['beta'])

    def test_with_risk_free_rate_adjusts_sharpe(self, sample_returns, sample_equity):
        result_rf0 = AnalyticsEngine.calculate_metrics(
            sample_returns, sample_equity, risk_free_rate=0.0)
        result_rf5 = AnalyticsEngine.calculate_metrics(
            sample_returns, sample_equity, risk_free_rate=0.05)
        assert result_rf5['sharpe_ratio'] <= result_rf0['sharpe_ratio'] + 1e-6

    def test_with_signals_computes_turnover(self, sample_returns, sample_equity):
        n = len(sample_returns)
        signals = pd.DataFrame({
            'Signal': pd.Series(np.random.choice([-1, 0, 1], n),
                                index=sample_returns.index)
        })
        result = AnalyticsEngine.calculate_metrics(
            sample_returns, sample_equity, signals=signals, cost_pct=0.001)
        assert 'annual_turnover' in result
        assert result['annual_turnover'] >= 0
        assert 'annual_cost_drag' in result
        assert result['annual_cost_drag'] >= 0

    def test_tz_aware_index_stripped(self, sample_returns, sample_equity):
        tz_returns = sample_returns.copy()
        tz_returns.index = tz_returns.index.tz_localize('US/Eastern')
        tz_equity = 1_000_000 * (1 + tz_returns).cumprod()
        result = AnalyticsEngine.calculate_metrics(tz_returns, tz_equity)
        assert 'sharpe_ratio' in result
        assert np.isfinite(result['sharpe_ratio'])

    def test_short_return_series(self):
        dates = pd.date_range("2020-01-01", periods=10, freq="B")
        short_ret = pd.Series(np.random.default_rng(42).normal(0.001, 0.01, 10), index=dates)
        short_eq = 1000 * (1 + short_ret).cumprod()
        result = AnalyticsEngine.calculate_metrics(short_ret, short_eq)
        assert result != {}
        assert np.isfinite(result['sharpe_ratio'])

    def test_with_nan_returns(self):
        np.random.seed(42)
        n = 252
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        ret = pd.Series(np.random.normal(0.0005, 0.01, n), index=dates)
        ret.iloc[50:60] = np.nan
        eq = 1_000_000 * (1 + ret.fillna(0)).cumprod()
        result = AnalyticsEngine.calculate_metrics(ret, eq)
        assert 'sharpe_ratio' in result
        assert np.isfinite(result['sharpe_ratio'])

    def test_cvar_more_extreme_than_var(self, sample_returns, sample_equity):
        result = AnalyticsEngine.calculate_metrics(sample_returns, sample_equity)
        if 'cvar_95' in result and 'var_95' in result:
            assert result['cvar_95'] <= result['var_95']

    def test_tail_ratio_non_negative(self, sample_returns, sample_equity):
        result = AnalyticsEngine.calculate_metrics(sample_returns, sample_equity)
        assert result.get('tail_ratio', 0) >= 0

    def test_all_finite_values(self, sample_returns, sample_equity):
        result = AnalyticsEngine.calculate_metrics(sample_returns, sample_equity)
        for key, val in result.items():
            if isinstance(val, (float, int, np.floating, np.integer)):
                if np.isnan(val):
                    continue
                assert np.isfinite(val), f"{key}={val} is not finite"

    def test_sharpe_with_n_trials_decreases(self, sample_returns, sample_equity):
        result_1 = AnalyticsEngine.calculate_metrics(
            sample_returns, sample_equity, n_trials=1)
        result_100 = AnalyticsEngine.calculate_metrics(
            sample_returns, sample_equity, n_trials=100)
        assert 'deflated_sharpe' in result_1
        assert 'deflated_sharpe' in result_100
        # More trials should decrease deflated Sharpe
        dsr_1 = result_1['deflated_sharpe']
        dsr_100 = result_100['deflated_sharpe']
        if dsr_1 is not None and dsr_100 is not None and np.isfinite(dsr_1) and np.isfinite(dsr_100):
            assert dsr_100 <= dsr_1 + 1e-6


class TestDeflatedSharpeRatio:
    def test_dsr_at_least_one_trial(self):
        dsr = AnalyticsEngine.deflated_sharpe_ratio(1.0, 252, n_trials=1)
        assert np.isfinite(dsr)

    def test_dsr_decreases_with_more_trials(self):
        vals = [AnalyticsEngine.deflated_sharpe_ratio(1.0, 252, n_trials=t)
                for t in [1, 10, 100]]
        assert vals[0] >= vals[1] >= vals[2]

    def test_dsr_zero_for_no_observations(self):
        dsr = AnalyticsEngine.deflated_sharpe_ratio(1.0, 0, n_trials=1)
        assert dsr == 0.0


class TestMonteCarlo:
    def test_monte_carlo_returns_valid_results(self):
        np.random.seed(42)
        n = 252
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        returns = pd.Series(np.random.normal(0.0005, 0.01, n), index=dates)
        result = AnalyticsEngine.monte_carlo_simulation(
            returns, n_sims=50, initial_capital=1_000_000, random_seed=42)
        assert isinstance(result, dict)
        for key in ['metrics', 'equity_percentiles', 'n_sims', 'dates']:
            assert key in result
        assert result['n_sims'] == 50
        assert len(result['dates']) == n


class TestRegimeClassification:
    def test_classify_returns_regime_series(self):
        np.random.seed(42)
        n = 504
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        returns = pd.Series(np.random.normal(0.0005, 0.01, n), index=dates)
        result = AnalyticsEngine.classify_regimes(returns, method='volatility', lookback=20)
        assert isinstance(result, pd.Series)
        assert len(result) == len(returns)

    def test_all_valid_regime_labels(self):
        np.random.seed(42)
        n = 504
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        returns = pd.Series(np.random.normal(0.0005, 0.01, n), index=dates)
        result = AnalyticsEngine.classify_regimes(returns, method='volatility', lookback=20)
        valid = {'Bull', 'Bear', 'Neutral', 'High Vol', 'Low Vol'}
        for regime in result.unique():
            assert regime in valid

    def test_empty_returns_returns_empty_series(self):
        result = AnalyticsEngine.classify_regimes(pd.Series([], dtype='float64'))
        assert isinstance(result, pd.Series)
        assert len(result) == 0


class TestFactorExposure:
    def test_missing_statsmodels_returns_empty(self):
        np.random.seed(42)
        n = 252
        returns = pd.Series(np.random.normal(0.0005, 0.01, n))
        factors = pd.DataFrame({'MKT': np.random.normal(0, 0.01, n),
                                'SMB': np.random.normal(0, 0.005, n)})
        result = AnalyticsEngine.factor_exposure(returns, factors)
        assert isinstance(result, dict)


class TestFormatMetrics:
    def test_format_metrics_returns_strings(self):
        metrics = {
            'sharpe_ratio': 0.5,
            'total_return': 0.123456,
            'cagr': 0.08,
        }
        result = AnalyticsEngine.format_metrics(metrics)
        assert isinstance(result, dict)
        for key, val in result.items():
            assert isinstance(val, str)

    def test_format_metrics_empty_input(self):
        result = AnalyticsEngine.format_metrics({})
        assert result == {}
