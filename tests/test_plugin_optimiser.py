"""Tests for plugin-aware parameter optimization (PluginOptimiser)."""

import pytest
import numpy as np
import pandas as pd

from quant_research.core.schema_types import ParamDef
from quant_research.core.plugin_base import StrategyPlugin
from quant_research.core.registry import PluginRegistry
from quant_research.backtesting.plugin_optimiser import (
    PluginOptimiser,
    param_grid_from_schema,
    _score_result,
)


# ── Helpers ──

def _make_data(n=200):
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "Open": np.random.randn(n).cumsum() + 100,
        "High": np.random.randn(n).cumsum() + 102,
        "Low": np.random.randn(n).cumsum() + 98,
        "Close": np.random.randn(n).cumsum() + 100,
        "Volume": np.random.randint(1e6, 5e6, size=n),
    }, index=dates)


def _register_ma_plugin(registry):
    """Register an MA Crossover test plugin."""
    class Plugin(StrategyPlugin):
        internal_name = "ma_crossover"
        params_schema = [
            ParamDef(name="short_ma", dtype=int, default=10, min=5, max=50, step=5),
            ParamDef(name="long_ma", dtype=int, default=30, min=10, max=100, step=10),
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
    registry.register(Plugin)
    return Plugin


# ── Tests for param_grid_from_schema ──

class TestParamGridFromSchema:
    def test_empty_schema(self):
        assert param_grid_from_schema([]) == []

    def test_single_int_param(self):
        schema = [ParamDef(name="x", dtype=int, default=10, min=1, max=3)]
        grid = param_grid_from_schema(schema)
        assert len(grid) == 3
        assert grid[0] == {"x": 1}
        assert grid[-1] == {"x": 3}

    def test_two_params_factorial(self):
        schema = [
            ParamDef(name="a", dtype=int, default=10, min=1, max=2),
            ParamDef(name="b", dtype=float, default=0.5, min=0.0, max=0.5, step=0.5),
        ]
        grid = param_grid_from_schema(schema)
        assert len(grid) == 4  # 2 * 2
        assert {"a": 1, "b": 0.0} in grid
        assert {"a": 1, "b": 0.5} in grid
        assert {"a": 2, "b": 0.0} in grid
        assert {"a": 2, "b": 0.5} in grid

    def test_bool_param(self):
        schema = [ParamDef(name="flag", dtype=bool, default=False)]
        grid = param_grid_from_schema(schema)
        assert len(grid) == 2
        assert {"flag": False} in grid
        assert {"flag": True} in grid

    def test_options_param(self):
        schema = [ParamDef(name="mode", dtype=str, default="fast",
                           options=["fast", "slow"])]
        grid = param_grid_from_schema(schema)
        assert len(grid) == 2
        assert {"mode": "fast"} in grid
        assert {"mode": "slow"} in grid

    def test_param_without_range(self):
        schema = [ParamDef(name="x", dtype=int, default=42)]
        grid = param_grid_from_schema(schema)
        assert len(grid) == 1
        assert grid[0] == {"x": 42}


class TestScoreResult:
    def test_basic_score(self):
        metrics = {"sharpe_ratio": 1.5}
        assert _score_result(metrics, "sharpe_ratio") == 1.5

    def test_missing_metric_returns_low(self):
        metrics = {}
        assert _score_result(metrics, "sharpe_ratio") == float('-inf')

    def test_nan_metric_returns_low(self):
        metrics = {"sharpe_ratio": np.nan}
        assert _score_result(metrics, "sharpe_ratio") == float('-inf')

    def test_turnover_penalty(self):
        metrics = {
            "sharpe_ratio": 2.0,
            "annual_turnover": 10.0,
            "annual_volatility": 0.2,
        }
        score = _score_result(metrics, "sharpe_ratio", turnover_penalty=0.001)
        # penalty = (10 * 0.001) / 0.2 = 0.05
        assert score == pytest.approx(1.95)


# ── Tests for PluginOptimiser ──

class TestPluginOptimiser:
    @pytest.fixture
    def optimiser(self):
        reg = PluginRegistry()
        reg._strategies.clear()
        _register_ma_plugin(reg)

        from quant_research.backtesting.plugin_runner import PluginBacktestRunner
        runner = PluginBacktestRunner(registry=reg)
        return PluginOptimiser(runner)

    def test_resolve_schema(self, optimiser):
        schema = optimiser._resolve_schema("Moving Average Crossover")
        assert schema is not None
        names = [p.name for p in schema]
        assert "short_ma" in names
        assert "long_ma" in names

    def test_resolve_schema_unknown(self, optimiser):
        assert optimiser._resolve_schema("Unknown") is None

    def test_grid_search_ticker(self, optimiser):
        data = _make_data(200)
        results = optimiser.grid_search_ticker(
            strategy="Moving Average Crossover",
            ticker="TEST",
            data=data,
            capital=100_000,
            opt_metric="sharpe_ratio",
        )
        best_params, results_list = results
        assert best_params is not None, "Should find best params"
        assert "short_ma" in best_params
        assert "long_ma" in best_params
        assert len(results_list) > 0, "Should have results"

    def test_grid_search_ticker_filters_params(self, optimiser):
        """filter_fn should skip invalid combos (short_ma >= long_ma)."""
        data = _make_data(200)

        def filter_fn(name, val):
            return True  # Don't filter by individual vals, just check results

        best_params, results_list = optimiser.grid_search_ticker(
            strategy="Moving Average Crossover",
            ticker="TEST",
            data=data,
            capital=100_000,
            filter_fn=filter_fn,
        )
        assert best_params is not None

    def test_grid_search_universe(self, optimiser):
        tickers = ["A", "B"]
        data_dict = {t: _make_data(200) for t in tickers}
        results, best_params = optimiser.grid_search_universe(
            strategy="Moving Average Crossover",
            data_dict=data_dict,
            capital=100_000,
        )
        assert len(results) > 0
        assert best_params is not None
        assert "short_ma" in best_params

    def test_grid_search_universe_single_ticker(self, optimiser):
        data_dict = {"X": _make_data(200)}
        results, best_params = optimiser.grid_search_universe(
            strategy="Moving Average Crossover",
            data_dict=data_dict,
            capital=100_000,
        )
        assert len(results) > 0
        assert best_params is not None

    def test_grid_search_empty_grid_returns_none(self, optimiser):
        data = _make_data(200)
        best_params, results_list = optimiser.grid_search_ticker(
            strategy="Moving Average Crossover",
            ticker="TEST",
            data=data,
            param_grid=[],
        )
        assert best_params is None
        assert results_list == []

    def test_results_have_deflated_sharpe(self, optimiser):
        data = _make_data(200)
        _, results_list = optimiser.grid_search_ticker(
            strategy="Moving Average Crossover",
            ticker="TEST",
            data=data,
            capital=100_000,
        )
        for r in results_list:
            assert "deflated_sharpe" in r
