"""Tests for BacktestRunner helpers, multi-ticker, and Long-Short strategy."""

import pytest
import pandas as pd
import numpy as np


# =====================================================================
#  Helper: generate synthetic multi-ticker data
# =====================================================================
def _make_mock_data(n_dates=252, n_tickers=3, tz_aware=False, seed=42):
    rng = np.random.default_rng(seed)
    if tz_aware:
        dates = pd.date_range("2022-01-01", periods=n_dates, freq="B", tz="UTC")
    else:
        dates = pd.date_range("2022-01-01", periods=n_dates, freq="B")
    tickers = [chr(65 + i) for i in range(n_tickers)]

    data_dict = {}
    for ticker in tickers:
        prices = 100 + np.cumsum(rng.normal(0, 1, n_dates))
        adj_close = pd.Series(prices, index=dates, name="Adj Close")
        ret = adj_close.pct_change().fillna(0)
        df = pd.DataFrame({
            "Adj Close": adj_close,
            "Open": adj_close * 0.99,
            "High": adj_close * 1.02,
            "Low": adj_close * 0.98,
            "Close": adj_close,
            "Volume": rng.integers(1_000_000, 10_000_000, n_dates),
            "Returns": ret,
        }, index=dates)
        # composite_signal for Long-Short testing
        df["composite_signal"] = rng.normal(0, 1, n_dates)
        data_dict[ticker] = df
    return data_dict, tickers, dates


class TestExtractBenchmarkReturns:
    """_extract_benchmark_returns edge cases."""

    def test_none(self):
        from quant_research.backtesting.runner import _extract_benchmark_returns
        assert _extract_benchmark_returns(None) is None

    def test_series(self):
        from quant_research.backtesting.runner import _extract_benchmark_returns
        s = pd.Series(np.random.randn(100))
        result = _extract_benchmark_returns(s)
        pd.testing.assert_series_equal(result, s)

    def test_dataframe_with_returns_col(self):
        from quant_research.backtesting.runner import _extract_benchmark_returns
        df = pd.DataFrame({"Returns": np.random.randn(100), "Other": np.random.randn(100)})
        result = _extract_benchmark_returns(df)
        pd.testing.assert_series_equal(result, df["Returns"])

    def test_dataframe_without_returns_col(self):
        from quant_research.backtesting.runner import _extract_benchmark_returns
        df = pd.DataFrame({"A": np.random.randn(100), "B": np.random.randn(100)})
        result = _extract_benchmark_returns(df)
        pd.testing.assert_series_equal(result, df.iloc[:, 0])

    def test_dict(self):
        from quant_research.backtesting.runner import _extract_benchmark_returns
        s = pd.Series(np.random.randn(100))
        result = _extract_benchmark_returns({"Returns": s})
        pd.testing.assert_series_equal(result, s)

    def test_dict_missing_key(self):
        from quant_research.backtesting.runner import _extract_benchmark_returns
        result = _extract_benchmark_returns({"Other": pd.Series([1, 2])})
        assert result is None

    def test_empty_dataframe(self):
        from quant_research.backtesting.runner import _extract_benchmark_returns
        df = pd.DataFrame()
        result = _extract_benchmark_returns(df)
        assert result is None

    def test_empty_series(self):
        from quant_research.backtesting.runner import _extract_benchmark_returns
        s = pd.Series([], dtype=float)
        result = _extract_benchmark_returns(s)
        pd.testing.assert_series_equal(result, s)


class TestAggregateRegimes:
    """_aggregate_regimes edge cases."""

    def test_empty_dict(self):
        from quant_research.backtesting.runner import _aggregate_regimes
        assert _aggregate_regimes({}) is None

    def test_single_series(self):
        from quant_research.backtesting.runner import _aggregate_regimes
        s = pd.Series(["bull", "bear", "bull"], index=pd.date_range("2022-01-01", periods=3, freq="B"))
        result = _aggregate_regimes({"A": s})
        pd.testing.assert_series_equal(result, s)

    def test_multi_series_mode_vote(self):
        from quant_research.backtesting.runner import _aggregate_regimes
        dates = pd.date_range("2022-01-03", periods=5, freq="B")
        s1 = pd.Series(["bull", "bear", "bull", "bear", "bull"], index=dates)
        s2 = pd.Series(["bull", "bear", "bear", "bear", "bull"], index=dates)
        s3 = pd.Series(["bull", "bull", "bear", "bear", "bull"], index=dates)
        result = _aggregate_regimes({"A": s1, "B": s2, "C": s3})
        expected = pd.Series(["bull", "bear", "bear", "bear", "bull"], index=dates, name=None)
        pd.testing.assert_series_equal(result, expected)

    def test_multi_series_different_dates(self):
        from quant_research.backtesting.runner import _aggregate_regimes
        d1 = pd.date_range("2022-01-03", periods=3, freq="B")
        d2 = pd.date_range("2022-01-04", periods=3, freq="B")
        s1 = pd.Series(["bull", "bear", "bull"], index=d1)
        s2 = pd.Series(["bull", "bear", "bear"], index=d2)
        result = _aggregate_regimes({"A": s1, "B": s2})
        assert result is not None
        assert result.index.is_monotonic_increasing
        # unique dates: 2022-01-03, 2022-01-04, 2022-01-05, 2022-01-06 = 4
        assert len(result) == 4


class TestApplyDrawdownKill:
    """_apply_drawdown_kill edge cases."""

    def test_zero_threshold_passthrough(self):
        from quant_research.backtesting.runner import BacktestRunner
        ret = pd.Series([0.01, -0.05, 0.02, -0.10, 0.03])
        result = BacktestRunner._apply_drawdown_kill(ret, 0.0)
        pd.testing.assert_series_equal(result, ret)

    def test_kill_after_drawdown(self):
        from quant_research.backtesting.runner import BacktestRunner
        # Large drawdown that exceeds 5% threshold
        ret = pd.Series([0.01, -0.02, -0.04, 0.02, 0.01])
        result = BacktestRunner._apply_drawdown_kill(ret, 0.05)
        # After drawdown drops below -5%, remaining returns should be zero
        cum = (1 + ret).cumprod()
        dd = (cum - cum.cummax()) / cum.cummax()
        kill_idx = dd < -0.05
        if kill_idx.any():
            first_kill = kill_idx.idxmax()
            assert (result.loc[first_kill:] == 0.0).all()
        else:
            # No large drawdown in this data
            pd.testing.assert_series_equal(result, ret)

    def test_no_kill_when_below_threshold(self):
        from quant_research.backtesting.runner import BacktestRunner
        ret = pd.Series([0.01, -0.01, 0.005, -0.005, 0.01])
        result = BacktestRunner._apply_drawdown_kill(ret, 0.20)
        pd.testing.assert_series_equal(result, ret)


class TestMultiTickerBuyAndHold:
    """Item 1: Multi-ticker backtest with Buy & Hold."""

    def test_three_tickers_buy_and_hold(self):
        from quant_research.backtesting.runner import BacktestRunner
        runner = BacktestRunner()
        data_dict, tickers, dates = _make_mock_data(n_dates=252, n_tickers=3, seed=1)

        result = runner.run(
            strategy="Buy & Hold",
            tickers=tickers,
            data_dict=data_dict,
            capital=1_000_000,
            params={"cost_pct": 0.0},
            regimes_dict={},
            benchmark_data=None,
            factor_data=None,
            composite_signal=None,
        )

        assert "results_dict" in result
        assert "raw_returns" in result
        assert len(result["results_dict"]) == 3
        for t in tickers:
            assert t in result["results_dict"]
            rd = result["results_dict"][t]
            assert "metrics" in rd
            assert "results" in rd
            assert "returns" in rd["results"]

        # raw_returns should be a single Series (mean of the three)
        assert isinstance(result["raw_returns"], pd.Series)
        assert len(result["raw_returns"]) > 0

    def test_three_tickers_with_regimes_dict(self):
        from quant_research.backtesting.runner import BacktestRunner, _aggregate_regimes
        runner = BacktestRunner()
        data_dict, tickers, dates = _make_mock_data(n_dates=252, n_tickers=3, seed=2)

        regimes_dict = {
            t: pd.Series(np.random.choice(["bull", "bear"], 252), index=dates)
            for t in tickers
        }
        aggregated = _aggregate_regimes(regimes_dict)
        assert aggregated is not None
        assert len(aggregated) == len(dates)

        benchmark_data = pd.DataFrame({
            "Returns": pd.Series(np.random.randn(252), index=dates)
        })

        result = runner.run(
            strategy="Buy & Hold",
            tickers=tickers,
            data_dict=data_dict,
            capital=1_000_000,
            params={"cost_pct": 0.0},
            regimes_dict=regimes_dict,
            benchmark_data=benchmark_data,
            factor_data=None,
            composite_signal=None,
        )
        assert len(result["results_dict"]) == 3
        assert "last_orchestrator_regimes" not in result  # not orchestrator path

    def test_with_benchmark_dataframe(self):
        """Benchmark provided as DataFrame should not crash."""
        from quant_research.backtesting.runner import BacktestRunner
        runner = BacktestRunner()
        data_dict, tickers, dates = _make_mock_data(n_dates=252, n_tickers=2, seed=3)
        bench = pd.DataFrame({
            "Returns": pd.Series(np.random.randn(252), index=dates)
        })
        result = runner.run(
            strategy="Buy & Hold", tickers=tickers, data_dict=data_dict,
            capital=1_000_000, params={}, regimes_dict={},
            benchmark_data=bench, factor_data=None, composite_signal=None,
        )
        assert len(result["results_dict"]) == 2


class TestLongShortPortfolio:
    """Item 2: Long-Short Portfolio strategy end-to-end."""

    def test_long_short_basic(self):
        from quant_research.backtesting.runner import BacktestRunner
        runner = BacktestRunner()
        data_dict, tickers, dates = _make_mock_data(n_dates=252, n_tickers=5, seed=10)

        # Build composite_signal as DataFrame with MultiIndex
        frames = []
        for t in tickers:
            df = data_dict[t]
            sig = pd.DataFrame({
                "signal": df["composite_signal"],
                "ticker": t,
            }, index=df.index)
            frames.append(sig)
        composite_signal = pd.concat(frames)
        composite_signal.index = pd.MultiIndex.from_arrays(
            [composite_signal.index, composite_signal["ticker"]],
            names=["date", "ticker"]
        )
        composite_signal = composite_signal[["signal"]]

        result = runner.run(
            strategy="Long-Short Portfolio",
            tickers=tickers,
            data_dict=data_dict,
            capital=1_000_000,
            params={
                "cost_pct": 0.001,
                "top_pct": 0.2,
                "weighting": "equal",
                "rebalance_freq": "W",
                "ls_rebalance_freq": "W",
                "risk_free_rate": 0.0,
            },
            regimes_dict={},
            benchmark_data=None,
            factor_data=None,
            composite_signal=composite_signal,
        )

        assert "results_dict" in result
        assert "raw_returns" in result
        assert "PORTFOLIO" in result["results_dict"]
        rd = result["results_dict"]["PORTFOLIO"]
        assert "metrics" in rd
        assert "results" in rd
        metrics = rd["metrics"]
        # Sanity: metrics should have standard fields
        for key in ["total_return", "cagr", "sharpe_ratio", "max_drawdown"]:
            assert key in metrics, f"Missing metric: {key}"

    def test_long_short_with_regime_multipliers(self):
        from quant_research.backtesting.runner import BacktestRunner
        runner = BacktestRunner()
        data_dict, tickers, dates = _make_mock_data(n_dates=252, n_tickers=5, seed=20)

        # Build composite_signal
        frames = []
        for t in tickers:
            df = data_dict[t]
            sig = pd.DataFrame({
                "signal": df["composite_signal"],
                "ticker": t,
            }, index=df.index)
            frames.append(sig)
        composite_signal = pd.concat(frames)
        composite_signal.index = pd.MultiIndex.from_arrays(
            [composite_signal.index, composite_signal["ticker"]],
            names=["date", "ticker"]
        )
        composite_signal = composite_signal[["signal"]]

        regimes_dict = {
            t: pd.Series(np.random.choice(["bull", "bear"], 252), index=dates)
            for t in tickers
        }

        result = runner.run(
            strategy="Long-Short Portfolio",
            tickers=tickers,
            data_dict=data_dict,
            capital=1_000_000,
            params={
                "cost_pct": 0.001,
                "top_pct": 0.2,
                "weighting": "equal",
                "rebalance_freq": "ME",
                "ls_rebalance_freq": "ME",
                "risk_free_rate": 0.0,
            },
            regimes_dict=regimes_dict,
            benchmark_data=None,
            factor_data=None,
            composite_signal=composite_signal,
            regime_multipliers={"bull": 1.2, "bear": 0.8},
        )
        assert "PORTFOLIO" in result["results_dict"]
        metrics = result["results_dict"]["PORTFOLIO"]["metrics"]
        assert "sharpe_ratio" in metrics
