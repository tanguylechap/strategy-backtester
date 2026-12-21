"""Regression tests for the HMM multiplier optimiser one-day shift bug."""
import numpy as np
import pytest
import pandas as pd

from quant_research.backtesting.optimisation import OptimisationRunner
from quant_research.ui.notebook import HedgeFundBacktester


def _data():
    idx = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(42)
    raw = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    regimes = pd.Series("Unknown", index=idx, dtype=object)
    regimes.iloc[100:260] = "State 0"
    regimes.iloc[260:430] = "State 1"
    regimes.iloc[430:] = "State 2"
    return raw, regimes


def test_optimizer_returns_one_multiplier_per_real_state():
    raw, regimes = _data()
    best, train, test = OptimisationRunner().optimize_multipliers(
        raw, regimes, "0,0.5,1,2,3", 1_000_000, 0.0, 0.0, "Sharpe Ratio",
    )
    assert best is not None
    assert len(best) == 3
    assert all(np.isfinite(best))
    assert train is not None and test is not None


def test_ui_multiplier_optimizer_applies_three_hmm_states_in_multi_mode():
    bt = HedgeFundBacktester()
    bt.strategy_select.value = "Buy & Hold"
    bt.regime_checkbox.value = True
    bt.regime_method.value = "hmm"
    bt.hmm_states.value = 3
    bt._effective_regime_method = "hmm"
    for i in range(3):
        w = getattr(bt, f"regime_mult_State_{i}", None)
        assert w is not None
        w.value = 1.0
    raw, regimes = _data()
    bt.mode_toggle.value = "Multi"
    bt.current_ticker = "AAPL"
    bt.raw_returns = raw
    bt.benchmark_regimes = regimes
    bt.regimes = regimes
    bt.last_orchestrator_raw_returns = None
    bt.results_dict = {"AAPL": {"results": {"returns": raw}, "metrics": {}}}
    calls = []
    bt.run_backtest = lambda *args, **kwargs: calls.append(True)
    bt.display_results = lambda *args, **kwargs: None
    bt.optimize_multipliers(None)
    mo = bt.optimization_results["mult_optimization"]
    assert len(mo["best_combo"]) == 3
    assert len(mo["states"]) == 3
    widget_values = [getattr(bt, f"regime_mult_State_{i}").value for i in range(3)]
    assert widget_values == [float(v) for v in mo["best_combo"]]
    assert calls, "optimizer should rerun the backtest after updating multipliers"


def test_per_ticker_portfolio_optimizer_returns_three_shared_multipliers():
    idx = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(7)
    raw_by = {
        "AAA": pd.Series(rng.normal(0.0005, 0.01, 600), index=idx),
        "BBB": pd.Series(rng.normal(0.0002, 0.012, 600), index=idx),
    }
    reg_by = {}
    for j, ticker in enumerate(raw_by):
        reg = pd.Series("State 0", index=idx, dtype=object)
        reg.iloc[100 + j * 20:300] = "State 1"
        reg.iloc[300 + j * 20:] = "State 2"
        reg_by[ticker] = reg
    best, train, test, states = OptimisationRunner().optimize_portfolio_multipliers(
        raw_by, reg_by, weights={"AAA": 0.5, "BBB": 0.5},
        mult_grid="0,1,2,3", capital=1_000_000, opt_metric="Sharpe Ratio",
    )
    assert states == ["State 0", "State 1", "State 2"]
    assert best is not None and len(best) == 3
    assert train is not None and test is not None


def test_compute_per_ticker_hmm_regimes_for_multi_mode():
    bt = HedgeFundBacktester()
    rng = np.random.default_rng(11)
    idx = pd.bdate_range("2020-01-01", periods=420)
    data_dict = {}
    for j, ticker in enumerate(["AAA", "BBB"]):
        ret = pd.Series(rng.normal(0.0, 0.008 + 0.002 * j, len(idx)), index=idx)
        close = 100 * (1 + ret).cumprod()
        data_dict[ticker] = pd.DataFrame({
            "Adj Close": close, "Close": close, "Open": close,
            "High": close, "Low": close, "Volume": 1_000_000, "Returns": ret,
        }, index=idx)
    bt.data_dict = data_dict
    bt.mode_toggle.value = "Multi"
    bt.regime_checkbox.value = True
    bt.regime_method.value = "hmm"
    bt.regime_source.value = "per_ticker"
    bt.hmm_states.value = 2
    bt.hmm_train.value = 252
    bt.hmm_test.value = 21
    bt.hmm_smooth.value = 1
    regimes_dict, method = bt._compute_regimes(["AAA", "BBB"])
    assert method == "hmm"
    assert set(regimes_dict) == {"AAA", "BBB"}
    for labels in regimes_dict.values():
        assert len(labels) == len(idx)
        assert set(labels.dropna().unique()).issubset({"State 0", "State 1", "Unknown"})


def test_ui_per_ticker_hmm_optimizer_runs_portfolio_wide():
    bt = HedgeFundBacktester()
    bt.mode_toggle.value = "Multi"
    bt.strategy_select.value = "Buy & Hold"
    bt.regime_checkbox.value = True
    bt.regime_method.value = "hmm"
    bt.regime_source.value = "per_ticker"
    bt.hmm_states.value = 3
    bt._effective_regime_method = "hmm"
    for i in range(3):
        getattr(bt, f"regime_mult_State_{i}").value = 1.0
    idx = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(123)
    data_dict, results_dict, regimes_dict = {}, {}, {}
    for j, ticker in enumerate(["AAA", "BBB"]):
        raw = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
        reg = pd.Series("State 0", index=idx, dtype=object)
        reg.iloc[100 + j * 20:300] = "State 1"
        reg.iloc[300 + j * 20:] = "State 2"
        frame = pd.DataFrame({"Returns": raw, "Adj Close": 100.0, "Close": 100.0}, index=idx)
        data_dict[ticker] = frame
        results_dict[ticker] = {"results": {"raw_returns": raw, "returns": raw}, "metrics": {}}
        regimes_dict[ticker] = reg
    bt.data_dict = data_dict
    bt.results_dict = results_dict
    bt.regimes_dict = regimes_dict
    bt.raw_returns = pd.concat([results_dict[t]["results"]["returns"] for t in results_dict], axis=1).mean(axis=1)
    bt.last_orchestrator_raw_returns = None
    bt.current_ticker = "AAA"
    calls = []
    bt.run_backtest = lambda *args, **kwargs: calls.append(True)
    bt.display_results = lambda *args, **kwargs: None
    bt.optimize_multipliers(None)
    mo = bt.optimization_results["mult_optimization"]
    assert mo["per_ticker"] is True
    assert mo["states"] == ["State 0", "State 1", "State 2"]
    assert len(mo["best_combo"]) == 3
    assert calls


def test_per_ticker_multipliers_shrinkage_endpoints():
    idx = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(22)
    raw_by = {t: pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx) for t in ("AAA", "BBB")}
    reg_by = {}
    for t in raw_by:
        reg = pd.Series("State 0", index=idx, dtype=object)
        reg.iloc[150:350] = "State 1"
        reg.iloc[350:] = "State 2"
        reg_by[t] = reg
    runner = OptimisationRunner()
    shared = runner.optimize_per_ticker_multipliers(
        raw_by, reg_by, weights={"AAA": 0.5, "BBB": 0.5},
        mult_grid="0,1,2", opt_metric="Sharpe Ratio", shrinkage=0.0,
    )
    raw_maps = runner.optimize_per_ticker_multipliers(
        raw_by, reg_by, weights={"AAA": 0.5, "BBB": 0.5},
        mult_grid="0,1,2", opt_metric="Sharpe Ratio", shrinkage=1.0,
    )
    half = runner.optimize_per_ticker_multipliers(
        raw_by, reg_by, weights={"AAA": 0.5, "BBB": 0.5},
        mult_grid="0,1,2", opt_metric="Sharpe Ratio", shrinkage=0.5,
    )
    assert shared["states"] == ["State 0", "State 1", "State 2"]
    for ticker in ("AAA", "BBB"):
        assert shared["ticker_multipliers"][ticker] == shared["shared_multipliers"]
        assert raw_maps["ticker_multipliers"][ticker] == raw_maps["local_ticker_multipliers"][ticker]
        for state in shared["states"]:
            expected = 0.5 * shared["shared_multipliers"][state] + 0.5 * raw_maps["local_ticker_multipliers"][ticker][state]
            assert half["ticker_multipliers"][ticker][state] == pytest.approx(expected)


def test_plugin_optimiser_universe_supports_custom_return_overlay():
    from quant_research.backtesting.plugin_optimiser import PluginOptimiser

    class _Runner:
        def run(self, strategy, tickers, data_dict, capital, params, risk_free_rate=0.0, **kwargs):
            ticker = tickers[0]
            idx = data_dict[ticker].index
            ret = pd.Series(0.01, index=idx)
            return {"results_dict": {ticker: {
                "results": {"returns": ret, "raw_returns": ret},
                "metrics": {"sharpe_ratio": 1.0},
            }}}

    idx = pd.bdate_range("2020-01-01", periods=120)
    data = {t: pd.DataFrame({"x": np.arange(120)}, index=idx) for t in ("A", "B")}
    opt = PluginOptimiser(_Runner())
    raw_results, _ = opt.grid_search_universe(
        "Moving Average Crossover", data, capital=100_000, schema=[],
        param_grid=[{"short_ma": 5, "long_ma": 10}], opt_metric="Sharpe Ratio",
    )
    scaled_results, _ = opt.grid_search_universe(
        "Moving Average Crossover", data, capital=100_000, schema=[],
        param_grid=[{"short_ma": 5, "long_ma": 10}], opt_metric="Sharpe Ratio",
        return_overlay=lambda by_ticker: pd.concat(by_ticker.values(), axis=1).mean(axis=1) * 0.5,
    )
    assert raw_results and scaled_results
    assert scaled_results[0]["metrics"]["total_return"] < raw_results[0]["metrics"]["total_return"]


def test_ui_per_ticker_shrunk_maps_are_stored_and_rerun():
    bt = HedgeFundBacktester()
    bt.mode_toggle.value = "Multi"
    bt.strategy_select.value = "Buy & Hold"
    bt.regime_checkbox.value = True
    bt.regime_method.value = "hmm"
    bt.regime_source.value = "per_ticker"
    bt.regime_multiplier_scope.value = "per_ticker"
    bt.regime_shrinkage.value = 0.5
    bt.hmm_states.value = 3
    bt._effective_regime_method = "hmm"
    for i in range(3):
        getattr(bt, f"regime_mult_State_{i}").value = 1.0
    idx = pd.bdate_range("2020-01-01", periods=600)
    rng = np.random.default_rng(321)
    data_dict, results_dict, regimes_dict = {}, {}, {}
    for j, ticker in enumerate(["AAA", "BBB"]):
        raw = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
        reg = pd.Series("State 0", index=idx, dtype=object)
        reg.iloc[100 + j * 20:300] = "State 1"
        reg.iloc[300 + j * 20:] = "State 2"
        data_dict[ticker] = pd.DataFrame({"Returns": raw, "Adj Close": 100.0, "Close": 100.0}, index=idx)
        results_dict[ticker] = {"results": {"raw_returns": raw, "returns": raw}, "metrics": {}}
        regimes_dict[ticker] = reg
    bt.data_dict = data_dict
    bt.results_dict = results_dict
    bt.regimes_dict = regimes_dict
    bt.raw_returns = pd.concat([results_dict[t]["results"]["returns"] for t in results_dict], axis=1).mean(axis=1)
    bt.last_orchestrator_raw_returns = None
    bt.current_ticker = "AAA"
    calls = []
    bt.run_backtest = lambda *args, **kwargs: calls.append(True)
    bt.display_results = lambda *args, **kwargs: None
    bt.optimize_multipliers(None)
    assert calls
    assert isinstance(bt._per_ticker_multipliers, dict)
    assert set(bt._per_ticker_multipliers) == {"AAA", "BBB"}
    assert all(len(v) == 3 for v in bt._per_ticker_multipliers.values())
    assert bt.optimization_results["mult_optimization"]["per_ticker_maps_used"] is True


def test_parameter_optimization_overlay_helper_applies_state_multiplier():
    bt = HedgeFundBacktester()
    bt.strategy_select.value = "Buy & Hold"
    bt.regime_checkbox.value = True
    bt.regime_method.value = "hmm"
    bt.regime_source.value = "benchmark"
    bt.opt_apply_regime.value = True
    bt.hmm_states.value = 3
    bt._effective_regime_method = "hmm"
    for i in range(3):
        getattr(bt, f"regime_mult_State_{i}").value = 1.0
    bt.regime_mult_State_1.value = 0.0
    idx = pd.bdate_range("2020-01-01", periods=40)
    reg = pd.Series("State 0", index=idx, dtype=object)
    reg.iloc[10:20] = "State 1"
    bt.benchmark_regimes = reg
    bt.regimes = reg
    bt.data_dict = {"AAA": pd.DataFrame({"Returns": 0.01}, index=idx)}
    overlay = bt._build_parameter_score_overlay()
    assert overlay is not None
    raw = pd.Series(0.01, index=idx)
    scaled = overlay({"AAA": raw})
    # State 1 starts at index 10; its multiplier applies from index 11 onward.
    assert scaled.iloc[10] == pytest.approx(0.01)
    assert scaled.iloc[11] == pytest.approx(0.0)
