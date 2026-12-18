"""Regression tests for the remaining correctness/integration fixes."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest


def _tiny_data(n=80, seed=1, ticker="A"):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    px = 100 + np.cumsum(rng.normal(0, 1, n))
    df = pd.DataFrame({
        "Adj Close": px, "Open": px, "High": px * 1.01, "Low": px * 0.99,
        "Close": px, "Volume": 1_000_000,
    }, index=dates)
    df["Returns"] = df["Adj Close"].pct_change().fillna(0.0)
    return {ticker: df}


def test_strategy_result_empty_is_falsy():
    from quant_research.core.signals import StrategyResult
    assert not StrategyResult()
    assert not StrategyResult.from_legacy({})
    idx = pd.date_range("2023-01-02", periods=3, freq="B")
    res = StrategyResult(returns=pd.Series(0.0, index=idx),
                         equity_curve=pd.Series(1.0, index=idx))
    assert bool(res)


def test_failed_plugin_strategy_fails_cleanly_via_adapter():
    from quant_research.core.registry import PluginRegistry
    from quant_research.backtesting.plugin_runner import PluginBacktestRunner
    from quant_research.plugins.strategies.legacy_adapter import MACrossoverAdapter
    reg = PluginRegistry()
    reg.register(MACrossoverAdapter)
    runner = PluginBacktestRunner(registry=reg)
    data = _tiny_data()
    out = runner._process_single_ticker(
        "A", data["A"], 100_000, "Moving Average Crossover",
        {"short_ma": 10, "long_ma": 5}, {}, None, None,
        plugin=MACrossoverAdapter())
    assert out is None


def test_compose_first_return_is_finite():
    from quant_research.backtesting.runner import BacktestRunner
    from quant_research.backtesting.plugin_runner import PluginBacktestRunner
    from quant_research.core.registry import PluginRegistry
    from quant_research.core.plugin_base import StrategyPlugin, StrategyComposer
    from quant_research.core.schema_types import ParamDef

    class S(StrategyPlugin):
        internal_name = "s"
        params_schema = []
        def run(self, data, capital=1_000_000, **params):
            ticker = list(data)[0]
            close = data[ticker]["Close"]
            sig = (close > close.rolling(5).mean()).astype(float).fillna(0)
            ret = close.pct_change().fillna(0)
            pos = sig.shift(1).fillna(0)
            return {"returns": pos * ret,
                    "equity_curve": capital * (1 + pos * ret).cumprod(),
                    "signals": sig.to_frame("Signal"), "trades": pd.DataFrame()}

    class C(StrategyComposer):
        internal_name = "c"
        def compose(self, data, signals, **params):
            first = next(iter(signals.values()))
            return first * 1.0

    reg = PluginRegistry()
    reg.register(S)
    reg.register(C)
    out = BacktestRunner(plugin_registry=reg).compose_strategies(
        "A", _tiny_data()["A"], 100_000, [{"strategy": "s", "params": {}}],
        composer_name="c")
    assert np.isfinite(out["composed_returns"].iloc[0])
    assert np.isfinite(out["equity_curve"].iloc[0])
    assert np.isfinite(out["metrics"]["total_return"])


def test_plugin_runner_discovers_composers_for_custom_registry():
    from quant_research.core.registry import PluginRegistry
    from quant_research.backtesting.plugin_runner import PluginBacktestRunner
    reg = PluginRegistry()
    PluginBacktestRunner(registry=reg)
    assert "equal_weight" in reg.list_composers()


def test_runner_config_forwarding_and_global_risk_free_rate():
    from quant_research.backtesting import BacktestConfig, BacktestRunner
    data = _tiny_data()
    cfg = BacktestConfig()
    cfg.risk.risk_free_rate = 0.05
    res = BacktestRunner().run(
        strategy="Buy & Hold", tickers=["A"], data_dict=data,
        capital=100_000, params={"cost_pct": 0.001}, config=cfg)
    res0 = BacktestRunner().run(
        strategy="Buy & Hold", tickers=["A"], data_dict=data,
        capital=100_000, params={"cost_pct": 0.001})
    assert res["results_dict"]["A"]["metrics"]["sharpe_ratio"] < \
        res0["results_dict"]["A"]["metrics"]["sharpe_ratio"]


def test_walk_forward_keeps_requested_test_length_and_rejects_zero():
    from quant_research.utils.validation import walk_forward_split
    dates = pd.date_range("2020-01-01", periods=400, freq="B")
    windows = list(walk_forward_split(
        dates, train_window=60, test_window=40, purge_window=10, embargo_window=5))
    assert len(windows[0][1]) == 40
    with pytest.raises(ValueError, match="test_window"):
        list(walk_forward_split(dates, 60, 0))


def test_ranking_generate_scores_accepts_21_day_horizon():
    from quant_research.alpha.ranking_generator import RankingAlphaGenerator
    data = {}
    for i, t in enumerate(["A", "B", "C"]):
        df = next(iter(_tiny_data(n=120, seed=10 + i).values()))
        df["feature_1"] = np.random.default_rng(i).normal(0, 1, len(df))
        data[t] = df
    gen = RankingAlphaGenerator(model_type="rf", n_estimators=5,
                                use_ensemble=False, sector_neutral=False)
    scores = gen.generate_scores(data, forward_days=21, train_window=50,
                                 test_window=21)
    assert isinstance(scores, pd.Series)


def test_cpcv_purges_both_sides_of_test_fold():
    from quant_research.validation.cpcv import CPCVValidator
    dates = pd.date_range("2020-01-01", periods=160, freq="B")
    cv = CPCVValidator({"n_splits": 4, "n_folds": 1, "purge_days": 5,
                        "embargo_days": 3, "min_train_days": 20,
                        "min_test_days": 10})
    paths = cv.generate_paths(dates)
    assert paths
    for train, test in paths:
        test_start, test_end = test[0], test[-1]
        guard_start = test_start - pd.Timedelta(days=8)
        guard_end = test_end + pd.Timedelta(days=8)
        near = (train >= guard_start) & (train <= guard_end)
        assert not near.any()


def test_regime_analyzer_handles_nested_metrics_and_fails_closed():
    from quant_research.validation.regime import RegimeAnalyzer
    dates = pd.date_range("2020-01-01", periods=252, freq="B")
    bench = pd.Series(np.random.default_rng(0).normal(0, 0.01, 252), index=dates)
    paths = [{
        "test_start": dates[100], "test_end": dates[120],
        "metrics": {"metrics": {"sharpe_ratio": 1.5}, "test_metrics": {"sharpe_ratio": 1.5}},
    }]
    result = RegimeAnalyzer({}).analyze(paths, bench)
    assert result.regime_metrics
    assert not result.not_tested
    empty = RegimeAnalyzer({}).analyze(
        [{"test_start": dates[100], "test_end": dates[120], "metrics": {}}], bench)
    assert empty.overall_passes is False


def test_analytics_total_return_includes_first_period_and_nan_safe():
    from quant_research.analytics.engine import AnalyticsEngine
    dates = pd.date_range("2023-01-02", periods=5, freq="B")
    returns = pd.Series([0.10, 0.0, 0.0, 0.0, 0.0], index=dates)
    eq = 100 * (1 + returns).cumprod()
    m = AnalyticsEngine.calculate_metrics(returns, eq)
    assert m["total_return"] == pytest.approx(0.10)
    returns_nan = returns.copy()
    returns_nan.iloc[2] = np.nan
    m2 = AnalyticsEngine.calculate_metrics(returns_nan, eq.ffill())
    assert np.isfinite(m2["total_return"])


def test_paramdef_filter_and_visibility_yaml_roundtrip():
    from quant_research.core.schema_types import (
        ParamDef, VisibilityCondition, VisibilityRule,
    )
    schema = [
        ParamDef(name="a", dtype=int, default=1, min=1, max=3),
        ParamDef(name="b", dtype=int, default=1, min=1, max=2),
    ]
    combos = ParamDef.grid_from_schema(
        schema, filter_fn=lambda name, value: value == 1)
    assert combos == [{"a": 1, "b": 1}]
    p = ParamDef(
        name="x", dtype=float, default=0.5,
        visible_if=VisibilityRule(
            effect="hide",
            conditions=[VisibilityCondition(field="mode", operator="eq", value="simple")],
        ))
    restored = ParamDef.from_yaml(p.to_yaml())
    assert restored.visible_if == p.visible_if


def test_ledger_limit_uses_all_in_price_and_records_costs():
    from quant_research.execution.ledger import Ledger
    from quant_research.execution.costs import CostModel
    from quant_research.execution.order import Order, OrderSide, OrderType
    from quant_research.execution.venue import MarketVenue
    dates = pd.date_range("2024-01-01", periods=1, freq="B")
    bars = pd.DataFrame({"AAA": [100.0]}, index=dates)
    costs = CostModel(commission_bps=0, spread_bps=100)
    led = Ledger(initial_cash=100_000, costs=costs, venue=MarketVenue())
    order = Order(symbol="AAA", side=OrderSide.BUY, quantity=10,
                  order_type=OrderType.LIMIT, limit_price=100.5)
    assert led.execute(order, bars, dates[0]) is None
    filled = led.execute(
        Order(symbol="AAA", side=OrderSide.BUY, quantity=10,
              order_type=OrderType.LIMIT, limit_price=101.0), bars, dates[0])
    assert filled is not None
    assert filled.spread_cost == pytest.approx(10 * 100.0 * 0.01)


def test_headless_package_and_fund_widget_import():
    code = """
import sys
sys.modules['ipywidgets'] = None
sys.modules['IPython'] = None
import quant_research
assert 'quant_research.ui' not in sys.modules
import quant_research.ui.fund_widget as fw
assert fw.FundWidget is not None
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_ui_strategy_params_respect_global_costs_and_plugin_widgets():
    from quant_research.ui.notebook import HedgeFundBacktester
    bt = HedgeFundBacktester()
    bt.strategy_select.value = "Moving Average Crossover"
    bt.commission_input.value = 0.005
    bt.slippage_input.value = 0.001
    params = bt._prepare_strategy_params()
    assert params["cost_pct"] == pytest.approx(0.006)
    assert "short_ma" in params
    assert bt.legacy_params_box.layout.display == "none"


def test_datamanager_custom_cache_dir_roundtrip(tmp_path):
    from quant_research.data.manager import DataManager
    from quant_research.data.yfinance_provider import YFinanceProvider
    dm = DataManager(cache_dir=str(tmp_path))
    path = dm._get_cache_path("AAA", "2024-01-01", "2024-02-01")
    assert str(tmp_path) in path
    df = _tiny_data(n=5)["A"]
    dm._write_cache(df, path)
    loaded = dm._read_cache(path)
    assert loaded.equals(df)
    provider = YFinanceProvider()
    assert provider._manager.cache_dir


def test_risk_policy_accepts_legacy_limits():
    from quant_research.risk.policy import RiskPolicy
    from quant_research.risk.limits import StrategyLimits
    policy = RiskPolicy(StrategyLimits(max_volatility=0.77))
    assert policy.limits.strategy.max_volatility == 0.77
    assert policy.pipeline("strategy").gates


def test_analytics_turnover_uses_signal_not_indicator_columns():
    from quant_research.analytics.engine import AnalyticsEngine
    dates = pd.date_range("2023-01-02", periods=5, freq="B")
    returns = pd.Series([0.0, 0.01, 0.0, 0.0, 0.0], index=dates)
    eq = 100 * (1 + returns).cumprod()
    signals = pd.DataFrame({
        "Signal": [0, 1, 1, 1, 1],
        "SMA_Short": [1, 10, 100, 1000, 10000],
    }, index=dates)
    m = AnalyticsEngine.calculate_metrics(returns, eq, signals=signals, cost_pct=0.001)
    # Only one position change (0 -> 1), not SMA changes.
    assert m["annual_turnover"] == pytest.approx(252 / 5)
    assert m["annual_cost_drag"] == pytest.approx(0.001 * 252 / 5)


def test_optimisation_range_supports_float_bb_std():
    from quant_research.backtesting.optimisation import OptimisationRunner
    vals = OptimisationRunner._range_values(0.5, 4.0, 0.5)
    assert vals == [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
    with pytest.raises(ValueError):
        OptimisationRunner._range_values(5, 1, 1)


def test_data_return_cap_keeps_prices_and_returns_consistent():
    from quant_research.data.manager import DataManager
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    close = pd.Series([100.0, 101.0, 600.0, 601.0, 602.0], index=dates)
    df = pd.DataFrame({"Open": close, "High": close, "Low": close,
                       "Close": close, "Adj Close": close,
                       "Volume": 1_000_000.0})
    df["Returns"] = df["Adj Close"].pct_change()
    out = DataManager.validate_and_clean(df, "TEST", verbose=False, max_return_cap=0.5)
    assert (out["Returns"].dropna().abs() <= 0.5 + 1e-12).all()
    assert np.allclose(out["Adj Close"].pct_change().dropna(),
                       out["Returns"].dropna(), atol=1e-12)


def test_polymarket_backtest_is_causal_and_infers_annualization():
    from quant_research.backtesting.polymarket_backtest import PolymarketBacktest
    dates = pd.date_range("2024-01-01", periods=80, freq="h")
    rng = np.random.default_rng(3)
    data = {}
    for i in range(2):
        px = pd.Series(0.5 + np.cumsum(rng.normal(0, 0.001, 80)).clip(-0.1, 0.1), index=dates)
        data[f"m{i}"] = pd.DataFrame({"price": px, "volume": 5000.0}, index=dates)
    pm = PolymarketBacktest()
    out = pm.run("polymarket_arb", data, capital=100_000,
                 strategy_params={"lookback": 5, "arb_threshold": 0.0, "cost_pct": 0.002})
    assert pm._infer_annualization(dates) == pytest.approx(365.25 * 24)
    assert np.isfinite(out.portfolio_metrics["sharpe_ratio"])
    assert abs(out.portfolio_metrics["sharpe_ratio"]) < 1000


def test_fund_reporter_shares_analytics_metric_definitions():
    from quant_research.analytics.engine import AnalyticsEngine
    from quant_research.fund.reporting import FundReporter
    dates = pd.date_range("2023-01-02", periods=60, freq="B")
    r = pd.Series(np.random.default_rng(4).normal(0.001, 0.01, 60), index=dates)
    summary = FundReporter(risk_free_rate=0.02).generate_summary(r)
    direct = AnalyticsEngine.calculate_metrics(
        r, (1 + r).cumprod(), risk_free_rate=0.02)
    assert summary["sharpe_ratio"] == pytest.approx(direct["sharpe_ratio"])
    assert summary["annual_return"] == pytest.approx(direct["cagr"])
    assert summary["max_drawdown"] == pytest.approx(direct["max_drawdown"])


def test_validation_runner_builtin_adapter_level1():
    from quant_research.validation.runner import ValidationRunner
    dates = pd.date_range("2023-01-02", periods=120, freq="B")
    rng = np.random.default_rng(5)
    px = pd.Series(100 + np.cumsum(rng.normal(0, 1, 120)), index=dates)
    df = pd.DataFrame({
        "Open": px, "High": px * 1.01, "Low": px * 0.99,
        "Close": px, "Adj Close": px, "Volume": 1_000_000,
    }, index=dates)
    df["Returns"] = df["Adj Close"].pct_change().fillna(0)
    report = ValidationRunner({"default_level": 1}).validate_builtin(
        "Buy & Hold", df, {"cost_pct": 0.001})
    assert report.strategy_name == "Buy & Hold"
    assert "pass" in report.level_1
