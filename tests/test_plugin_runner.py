"""Tests for PluginBacktestRunner."""

import pytest
import pandas as pd
import numpy as np

from quant_research.backtesting.plugin_runner import PluginBacktestRunner
from quant_research.core.plugin_base import BasePlugin, StrategyPlugin
from quant_research.core.registry import PluginRegistry
from quant_research.core.schema_types import ParamDef


# ── Fixtures ──

@pytest.fixture
def sample_data():
    dates = pd.date_range("2020-01-01", periods=100, freq="D")
    ticker = "SPY"
    df = pd.DataFrame({
        "Open": np.random.randn(100).cumsum() + 100,
        "High": np.random.randn(100).cumsum() + 102,
        "Low": np.random.randn(100).cumsum() + 98,
        "Close": np.random.randn(100).cumsum() + 100,
        "Volume": np.random.randint(1e6, 5e6, size=100),
    }, index=dates)
    return {ticker: df}, [ticker]


@pytest.fixture
def registry():
    reg = PluginRegistry()
    # Manually clean so our test plugins are the only ones
    reg._strategies.clear()

    class BuyHoldStrategy(StrategyPlugin):
        internal_name = "buy_hold"
        params_schema = [
            ParamDef(name="cost_pct", dtype=float, default=0.001),
        ]

        def run(self, data, capital=1_000_000, **params):
            ticker = list(data.keys())[0]
            df = data[ticker]
            returns = df["Close"].pct_change().fillna(0)
            eq = capital * (1 + returns).cumprod()
            return {
                "returns": returns,
                "equity_curve": eq,
                "trades": pd.DataFrame(),
                "signals": np.zeros(len(returns)),
            }

    reg.register(BuyHoldStrategy)
    return reg


@pytest.fixture
def runner(registry):
    return PluginBacktestRunner(registry=registry)


# ── Tests ──

class TestPluginBacktestRunner:
    def test_initialization(self, registry):
        runner = PluginBacktestRunner(registry=registry)
        assert runner.registry is registry

    def test_initialization_default_registry(self):
        runner = PluginBacktestRunner()
        from quant_research.core.registry import get_registry
        assert runner.registry is get_registry()

    def test_run_buy_hold(self, runner, sample_data):
        data_dict, tickers = sample_data
        result = runner.run(
            strategy="Buy & Hold",
            tickers=tickers,
            data_dict=data_dict,
            capital=100_000,
        )
        assert isinstance(result, dict)
        assert "results_dict" in result
        assert tickers[0] in result["results_dict"]
        assert "results" in result["results_dict"][tickers[0]]
        assert "metrics" in result["results_dict"][tickers[0]]
        assert "returns" in result["results_dict"][tickers[0]]["results"]

    def test_run_with_params(self, runner, sample_data):
        data_dict, tickers = sample_data
        result = runner.run(
            strategy="Buy & Hold",
            tickers=tickers,
            data_dict=data_dict,
            capital=100_000,
            params={"cost_pct": 0.002},
        )
        assert tickers[0] in result["results_dict"]

    def test_run_unknown_strategy(self, runner, sample_data):
        data_dict, tickers = sample_data
        with pytest.raises(ValueError, match="Strategy 'Unknown' not found"):
            runner.run(
                strategy="Unknown",
                tickers=tickers,
                data_dict=data_dict,
                capital=100_000,
            )

    def test_run_with_regimes(self, runner, sample_data):
        data_dict, tickers = sample_data
        dates = list(data_dict[tickers[0]].index)
        regimes_series = pd.Series("bull", index=dates)
        result = runner.run(
            strategy="Buy & Hold",
            tickers=tickers,
            data_dict=data_dict,
            capital=100_000,
            regime_multipliers={"bull": 1.0, "bear": 0.5},
            regimes_dict={tickers[0]: regimes_series},
        )
        assert tickers[0] in result["results_dict"]

    def test_merge_plugin_config_no_yaml(self, runner):
        """When no YAML exists, caller params pass through."""
        merged = runner._merge_plugin_config("Buy & Hold", None, {"cost_pct": 0.005})
        assert merged.get("cost_pct") == 0.005

    def test_display_to_internal_mapping(self):
        from quant_research.backtesting.plugin_runner import DISPLAY_TO_INTERNAL
        assert DISPLAY_TO_INTERNAL["Buy & Hold"] == "buy_hold"
        assert DISPLAY_TO_INTERNAL["RSI Strategy"] == "rsi_strategy"
        assert DISPLAY_TO_INTERNAL["Moving Average Crossover"] == "ma_crossover"
        assert DISPLAY_TO_INTERNAL["Long-Short Portfolio"] == "long_short"
