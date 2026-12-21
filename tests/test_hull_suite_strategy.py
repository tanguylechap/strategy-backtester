"""Tests for the Hull Suite strategy and indicator helpers."""

import numpy as np
import pandas as pd
import pytest

from quant_research.backtesting.plugin_runner import PluginBacktestRunner
from quant_research.core.registry import PluginRegistry
from quant_research.plugins.strategies.legacy_adapter import HullSuiteAdapter
from quant_research.strategies.engine import HullSuiteStrategy, StrategyEngine
from quant_research.strategies.registry import StrategyType


def _frame_from_close(close, start="2020-01-02"):
    close = np.asarray(close, dtype=float)
    index = pd.date_range(start, periods=len(close), freq="B")
    series = pd.Series(close, index=index)
    return pd.DataFrame({
        "Open": close,
        "High": close,
        "Low": close,
        "Close": close,
        "Adj Close": close,
        "Volume": 1_000_000.0,
        "Returns": series.pct_change().fillna(0.0),
    }, index=index)


def _trend_frame(up_bars=160, down_bars=120):
    up = 100.0 * np.exp(np.linspace(0.0, 0.6, up_bars))
    down = up[-1] * np.exp(np.linspace(0.0, -0.45, down_bars))
    return _frame_from_close(np.concatenate([up, down[1:]]))


class TestHullMath:
    def test_wma_known_values(self):
        result = HullSuiteStrategy._wma(pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]), 3)
        assert result.iloc[:2].isna().all()
        np.testing.assert_allclose(result.iloc[2:], [14.0 / 6.0, 20.0 / 6.0, 26.0 / 6.0])

    def test_hma_matches_reference_formula(self):
        rng = np.random.default_rng(11)
        source = pd.Series(100.0 + np.cumsum(rng.normal(0.0, 0.7, 120)))
        length = 9

        def ref_wma(values, window):
            weights = np.arange(1, window + 1, dtype=float)
            return values.rolling(window, min_periods=window).apply(
                lambda x: float(np.dot(x, weights) / weights.sum()), raw=True)

        raw = 2 * ref_wma(source, length // 2) - ref_wma(source, length)
        expected = ref_wma(raw, int(round(np.sqrt(length))))
        actual = HullSuiteStrategy._compute_hull(source, "hma", length)
        pd.testing.assert_series_equal(actual, expected, check_names=False)

    @pytest.mark.parametrize("mode, first_valid", [("hma", 60), ("ehma", 0), ("thma", 52)])
    def test_modes_have_expected_warmup(self, mode, first_valid):
        source = pd.Series(np.linspace(100.0, 180.0, 120))
        hull = HullSuiteStrategy._compute_hull(source, mode, 55)
        assert hull.notna().to_numpy().nonzero()[0][0] == first_valid
        assert np.isfinite(hull.dropna().to_numpy()).all()

    def test_thma_differs_from_hma(self):
        source = pd.Series(np.linspace(100.0, 180.0, 120))
        hma = HullSuiteStrategy._compute_hull(source, "hma", 55)
        thma = HullSuiteStrategy._compute_hull(source, "thma", 55)
        assert not hma.equals(thma)


class TestHullStrategy:
    def test_signal_mapping_and_warmup(self):
        df = _trend_frame()
        result = HullSuiteStrategy().run(df, 100_000)
        signals = result["signals"]
        hull, lag2 = signals["HULL"], signals["HULL_Lag2"]
        valid = hull.notna() & lag2.notna()
        expected = pd.Series(0, index=df.index)
        expected.loc[valid & (hull > lag2)] = 1
        expected.loc[valid & ~(hull > lag2)] = -1
        pd.testing.assert_series_equal(signals["Signal"], expected, check_names=False)
        assert (signals["Signal"].iloc[:62] == 0).all()
        assert (signals["Signal"].iloc[62:] != 0).all()
        assert set(signals["Signal"].unique()) == {-1, 0, 1}

    def test_long_only_moves_to_cash_when_red(self):
        df = _trend_frame()
        long_short = HullSuiteStrategy().run(df, 100_000, allow_short=True)["signals"]["Signal"]
        long_only = HullSuiteStrategy().run(df, 100_000, allow_short=False)["signals"]["Signal"]
        valid = long_short != 0
        assert ((long_short[valid] == 1) == (long_only[valid] == 1)).all()
        assert (long_only == -1).sum() == 0
        assert set(long_only.unique()) == {0, 1}

    def test_reversals_create_long_and_short_trades_with_costs(self):
        df = _trend_frame()
        result = HullSuiteStrategy().run(df, 100_000, cost_pct=0.001)
        trades = result["trades"]
        assert {"Long", "Short"} <= set(trades["Position"])
        assert (result["returns"] != result["gross_returns"]).any()
        assert result["returns"].sum() < result["gross_returns"].sum()

    def test_future_prices_do_not_change_past_signals(self):
        df = _trend_frame()
        base = HullSuiteStrategy().run(df, 100_000)
        cutoff = len(df) - 30
        changed = df.copy()
        changed.loc[changed.index[cutoff]:, "Adj Close"] *= np.linspace(1.5, 2.2, len(df) - cutoff)
        changed["Returns"] = changed["Adj Close"].pct_change().fillna(0.0)
        modified = HullSuiteStrategy().run(changed, 100_000)
        for column in ("HULL", "Signal"):
            pd.testing.assert_series_equal(
                base["signals"][column].iloc[:cutoff],
                modified["signals"][column].iloc[:cutoff],
                check_names=False,
            )

    def test_parameters_change_the_effective_length_and_mode(self):
        df = _trend_frame()
        short = HullSuiteStrategy().run(
            df, 100_000, mode="hma", length=20, length_multiplier=1.0)["signals"]["Signal"]
        longer = HullSuiteStrategy().run(
            df, 100_000, mode="hma", length=20, length_multiplier=2.0)["signals"]["Signal"]
        short_first = short.ne(0).to_numpy().nonzero()[0][0]
        longer_first = longer.ne(0).to_numpy().nonzero()[0][0]
        assert longer_first > short_first
        for mode in ("ehma", "thma"):
            result = HullSuiteStrategy().run(df, 100_000, mode=mode, length=30)
            assert result and result["signals"]["Signal"].ne(0).any()

    @pytest.mark.parametrize("params", [
        {"mode": "unknown"},
        {"length": 1},
        {"length_multiplier": 0.0},
        {"mode": "thma", "length": 5},
        {"mode": "thma", "length": 10, "length_multiplier": 0.5},
    ])
    def test_invalid_parameters_return_empty_result(self, params):
        assert HullSuiteStrategy().run(_trend_frame(), 100_000, **params) == {}

    def test_missing_required_columns_returns_empty_result(self):
        df = _trend_frame().drop(columns=["Adj Close"])
        assert HullSuiteStrategy().run(df, 100_000) == {}


class TestHullIntegration:
    def test_registered_and_engine_dispatch(self):
        df = _trend_frame()
        assert StrategyType.from_display("Hull Suite").internal == "hull_suite"
        result = StrategyEngine.run_strategy("Hull Suite", df, 100_000, length=55)
        assert result and "returns" in result and "signals" in result

    def test_adapter_schema_and_plugin_runner_dispatch(self):
        adapter = HullSuiteAdapter()
        assert adapter.name == "Hull Suite"
        assert adapter.internal_name == "hull_suite"
        assert [p.name for p in adapter.params_schema] == [
            "mode", "length", "length_multiplier", "allow_short", "cost_pct",
        ]
        registry = PluginRegistry()
        registry.register(HullSuiteAdapter)
        runner = PluginBacktestRunner(registry=registry)
        df = _trend_frame()
        result = runner.run(
            strategy="Hull Suite",
            tickers=["TEST"],
            data_dict={"TEST": df},
            capital=100_000,
            params={"mode": "hma", "length": 55, "length_multiplier": 1.0, "allow_short": True},
        )
        entry = result["results_dict"]["TEST"]
        assert "returns" in entry["results"]
        assert "metrics" in entry
