"""Tests for the plugin composition pipeline — PluginBacktestRunner.compose_strategies."""

import pytest
import numpy as np
import pandas as pd

from quant_research.core.plugin_base import StrategyPlugin, StrategyComposer
from quant_research.core.registry import PluginRegistry
from quant_research.core.schema_types import ParamDef


# ── Helper plugins for testing ──

class StratA(StrategyPlugin):
    internal_name = "strat_a"
    params_schema = [
        ParamDef(name="threshold", dtype=float, default=0.5, min=0, max=1),
    ]

    def run(self, data, capital=1_000_000, **params):
        ticker = list(data.keys())[0]
        df = data[ticker]
        close = df["Close"]
        ret = close.pct_change().fillna(0)
        # Simple: buy when close > SMA(10)
        sma = close.rolling(10).mean()
        signal = (close > sma).astype(float).fillna(0)
        pos = signal.shift(1).fillna(0)
        gross = pos * ret
        eq = capital * (1 + gross).cumprod()
        return {
            "returns": gross,
            "equity_curve": eq,
            "trades": pd.DataFrame(),
            "signals": signal.to_frame("Signal"),
        }


class StratB(StrategyPlugin):
    internal_name = "strat_b"
    params_schema = [
        ParamDef(name="period", dtype=int, default=20, min=5, max=50),
    ]

    def run(self, data, capital=1_000_000, **params):
        ticker = list(data.keys())[0]
        df = data[ticker]
        close = df["Close"]
        ret = close.pct_change().fillna(0)
        # Inverse: short when close > SMA(period)
        sma = close.rolling(params.get("period", 20)).mean()
        signal = (-(close > sma).astype(float)).fillna(0)
        pos = signal.shift(1).fillna(0)
        gross = pos * ret
        eq = capital * (1 + gross).cumprod()
        return {
            "returns": gross,
            "equity_curve": eq,
            "trades": pd.DataFrame(),
            "signals": signal.to_frame("Signal"),
        }


class WeightedComposer(StrategyComposer):
    internal_name = "weighted_test"
    name = "Weighted Test"

    def compose(self, data, signals, **params):
        if not signals:
            raise ValueError("No signals")
        names = list(signals.keys())
        weight = 1.0 / len(names)
        first = signals[names[0]]
        result = first * weight
        for n in names[1:]:
            sig = signals[n]
            sig = sig.reindex_like(first).fillna(0)
            result += sig * weight
        result.columns = ["Signal"]
        return result


# ── Fixtures ──

@pytest.fixture
def data():
    n = 200
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "Open": np.random.randn(n).cumsum() + 100,
        "High": np.random.randn(n).cumsum() + 102,
        "Low": np.random.randn(n).cumsum() + 98,
        "Close": np.random.randn(n).cumsum() + 100,
        "Volume": np.random.randint(1e6, 5e6, size=n),
    }, index=dates)


@pytest.fixture
def registry():
    reg = PluginRegistry()
    reg._strategies.clear()
    reg._composers.clear()
    reg.register(StratA)
    reg.register(StratB)
    reg.register(WeightedComposer)
    return reg


@pytest.fixture
def runner(registry):
    from quant_research.backtesting.plugin_runner import PluginBacktestRunner
    return PluginBacktestRunner(registry=registry)


# ── Tests ──

class TestComposeStrategies:
    def test_compose_two_strategies(self, runner, data):
        result = runner.compose_strategies(
            ticker="TEST",
            data=data,
            capital=100_000,
            strategies=[
                {"strategy": "strat_a", "params": {"threshold": 0.5}},
                {"strategy": "strat_b", "params": {"period": 20}},
            ],
            composer_name="weighted_test",
        )
        assert "individual_results" in result
        assert "composed_signal" in result
        assert "composed_returns" in result
        assert "metrics" in result
        assert len(result["individual_results"]) == 2

    def test_compose_single_strategy(self, runner, data):
        """Should work with just one strategy."""
        result = runner.compose_strategies(
            ticker="TEST",
            data=data,
            capital=100_000,
            strategies=[
                {"strategy": "strat_a", "params": {"threshold": 0.5}},
            ],
            composer_name="weighted_test",
        )
        assert len(result["individual_results"]) == 1

    def test_compose_no_strategies_raises(self, runner, data):
        with pytest.raises(ValueError, match="No strategies produced"):
            runner.compose_strategies(
                ticker="TEST",
                data=data,
                capital=100_000,
                strategies=[],
                composer_name="weighted_test",
            )

    def test_compose_wrong_composer_raises(self, runner, data):
        with pytest.raises(ValueError, match="not found"):
            runner.compose_strategies(
                ticker="TEST",
                data=data,
                capital=100_000,
                strategies=[
                    {"strategy": "strat_a", "params": {}},
                ],
                composer_name="nonexistent_composer",
            )

    def test_composer_has_metrics(self, runner, data):
        result = runner.compose_strategies(
            ticker="TEST",
            data=data,
            capital=100_000,
            strategies=[
                {"strategy": "strat_a", "params": {}},
                {"strategy": "strat_b", "params": {}},
            ],
            composer_name="weighted_test",
        )
        metrics = result["metrics"]
        assert "sharpe_ratio" in metrics
        assert "total_return" in metrics
        assert "annual_volatility" in metrics

    def test_composer_returns_non_empty(self, runner, data):
        result = runner.compose_strategies(
            ticker="TEST",
            data=data,
            capital=100_000,
            strategies=[
                {"strategy": "strat_a", "params": {}},
            ],
            composer_name="weighted_test",
        )
        returns = result["composed_returns"]
        assert len(returns) > 0
        assert returns.isna().sum() < len(returns)  # not all NaN

    def test_individual_results_have_metrics(self, runner, data):
        result = runner.compose_strategies(
            ticker="TEST",
            data=data,
            capital=100_000,
            strategies=[
                {"strategy": "strat_a", "params": {}},
                {"strategy": "strat_b", "params": {}},
            ],
            composer_name="weighted_test",
        )
        for name, ind in result["individual_results"].items():
            assert "metrics" in ind
            assert "results" in ind
            assert "sharpe_ratio" in ind["metrics"]


class TestEqualWeightComposerMultiColumn:
    """EqualWeightComposer must handle multi-column signals DataFrames."""

    def test_multi_column_signals_do_not_crash(self):
        """Signals from real strategies have extra columns (e.g. MACD returns
        Signal + MACD + Signal_Line).  The composer must extract only the
        Signal column instead of crashing with ``Length mismatch``."""
        from quant_research.plugins.composers.equal_weight import EqualWeightComposer
        composer = EqualWeightComposer()

        dates = pd.date_range("2020-01-01", periods=100, freq="D")
        data = {"TEST": pd.DataFrame({"Close": np.random.randn(100).cumsum() + 100},
                                     index=dates)}

        signals = {
            "strat_a": pd.DataFrame({
                "Signal": np.random.choice([-1, 0, 1], size=100).astype(float),
                "SMA_Short": np.random.randn(100),
                "SMA_Long": np.random.randn(100),
            }, index=dates),
            "strat_b": pd.DataFrame({
                "Signal": np.random.choice([-1, 0, 1], size=100).astype(float),
                "RSI": np.random.uniform(0, 100, size=100),
            }, index=dates),
        }
        result = composer.compose(data, signals)
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ["Signal"]
        assert len(result) == 100


class TestRunComposeMode:
    """Test the mode='compose' path through PluginBacktestRunner.run()."""

    def test_run_compose_mode(self, runner, data):
        result = runner.run(
            mode='compose',
            tickers=['TEST'],
            data_dict={'TEST': data},
            capital=100_000,
            strategies=[
                {"strategy": "strat_a", "params": {"threshold": 0.5}},
                {"strategy": "strat_b", "params": {"period": 20}},
            ],
            composer_name="weighted_test",
        )
        assert "individual_results" in result
        assert "composed_signal" in result
        assert "composed_returns" in result
        assert "metrics" in result
        assert len(result["individual_results"]) == 2

    def test_run_compose_mode_multi_ticker_raises(self, runner, data):
        with pytest.raises(ValueError, match="requires exactly one ticker"):
            runner.run(
                mode='compose',
                tickers=['TEST', 'TEST2'],
                data_dict={'TEST': data, 'TEST2': data},
                capital=100_000,
                strategies=[{"strategy": "strat_a", "params": {}}],
            )

    def test_run_compose_mode_no_strategies_raises(self, runner, data):
        with pytest.raises(ValueError, match="No strategies produced"):
            runner.run(
                mode='compose',
                tickers=['TEST'],
                data_dict={'TEST': data},
                capital=100_000,
                strategies=[],
            )

    def test_run_compose_mode_wrong_composer_raises(self, runner, data):
        with pytest.raises(ValueError, match="not found"):
            runner.run(
                mode='compose',
                tickers=['TEST'],
                data_dict={'TEST': data},
                capital=100_000,
                strategies=[{"strategy": "strat_a", "params": {}}],
                composer_name="nonexistent",
            )

    def test_run_compose_mode_single_strategy(self, runner, data):
        result = runner.run(
            mode='compose',
            tickers=['TEST'],
            data_dict={'TEST': data},
            capital=100_000,
            strategies=[{"strategy": "strat_a", "params": {}}],
            composer_name="weighted_test",
        )
        assert len(result["individual_results"]) == 1
        assert result["metrics"]["sharpe_ratio"] is not None

    def test_run_compose_mode_has_metrics(self, runner, data):
        result = runner.run(
            mode='compose',
            tickers=['TEST'],
            data_dict={'TEST': data},
            capital=100_000,
            strategies=[
                {"strategy": "strat_a", "params": {}},
                {"strategy": "strat_b", "params": {"period": 10}},
            ],
            composer_name="weighted_test",
        )
        metrics = result["metrics"]
        for key in ("sharpe_ratio", "total_return", "annual_volatility"):
            assert key in metrics

    def test_run_compose_mode_default_composer(self, runner, data, registry):
        """Should use 'equal_weight' as default composer name."""
        reg = PluginRegistry()
        reg._strategies.clear()
        reg._composers.clear()
        reg.register(StratA)
        reg.register(StratB)
        from quant_research.plugins.composers.equal_weight import EqualWeightComposer
        reg.register(EqualWeightComposer)
        r = type(runner)(registry=reg)
        result = r.run(
            mode='compose',
            tickers=['TEST'],
            data_dict={'TEST': data},
            capital=100_000,
            strategies=[
                {"strategy": "strat_a", "params": {"threshold": 0.5}},
                {"strategy": "strat_b", "params": {"period": 20}},
            ],
        )
        assert "metrics" in result
        assert "composed_returns" in result
