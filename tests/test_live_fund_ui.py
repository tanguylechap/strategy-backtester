"""UI smoke tests for the Live Paper Fund panel and Chrome-style tabs."""
import numpy as np
import pytest
import pandas as pd

from quant_research.config.constants import DEFAULT_MULTI_UNIVERSE, SECTOR_UNIVERSE
from quant_research.ui.chrome_tabs import ChromeTabs
from quant_research.ui.live_fund import LiveFundPanel
from quant_research.ui.notebook import HedgeFundBacktester


def test_multi_universe_default_has_twenty_sector_diverse_names():
    bt = HedgeFundBacktester()
    tickers = [t.strip() for t in bt.multi_ticker_input.value.split(",") if t.strip()]
    assert len(tickers) == 20
    assert tickers == list(DEFAULT_MULTI_UNIVERSE)
    sector_tickers = [ticker for names in SECTOR_UNIVERSE.values() for ticker in names]
    assert set(sector_tickers) == set(tickers)
    assert len(SECTOR_UNIVERSE) == 11


def test_chrome_tabs_can_move_active_tab_forward_and_back():
    import ipywidgets as widgets
    tabs = ChromeTabs([("Backtester", widgets.HTML("a")), ("Live Paper Fund", widgets.HTML("b"))])
    assert tabs.titles == ["Backtester", "Live Paper Fund"]
    tabs.select(1)
    tabs.move_active(-1)
    assert tabs.titles == ["Live Paper Fund", "Backtester"]
    assert tabs.selected_index == 0
    tabs.move_active(1)
    assert tabs.titles == ["Backtester", "Live Paper Fund"]
    assert tabs.selected_index == 1


def test_live_panel_builds_and_lists_all_strategies(tmp_path):
    panel = LiveFundPanel(config_path=tmp_path / "live.yaml")
    assert len(panel.config["strategies"]) == 8
    assert panel.sub_tabs.titles == ["Portfolio", "Backtest"]
    assert "Moving Average Crossover" in panel.table_html.value
    assert "Long-Short Portfolio" in panel.table_html.value


def test_live_panel_save_preserves_weight_and_reloads(tmp_path):
    path = tmp_path / "live.yaml"
    panel = LiveFundPanel(config_path=path)
    panel.strategy_selector.value = "buy_hold"
    panel.weight_input.value = 25.0
    panel._on_save()
    assert path.exists()
    saved = LiveFundPanel(config_path=path)
    assert saved.config["strategies"]["buy_hold"]["enabled"] is True
    assert saved.config["strategies"]["buy_hold"]["capital_weight"] == pytest.approx(0.25)
    assert saved.config["strategies"]["buy_hold"]["regime_overlay"]["enabled"] is True
    assert saved.config["strategies"]["buy_hold"]["regime_overlay"]["multipliers"]["State 1"] == 3.0
    weights = sum(entry["capital_weight"] for entry in saved.config["strategies"].values()
                  if entry["enabled"])
    assert abs(weights - 0.25) < 1e-9


def test_live_backtest_panel_runs_enabled_strategies(tmp_path, monkeypatch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    n = 700
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    rng = np.random.default_rng(1)

    def frame(seed):
        rng_local = np.random.default_rng(seed)
        close = 100 * np.cumprod(1 + rng_local.normal(0.0002, 0.01, n))
        return pd.DataFrame({
            "Open": close, "High": close * 1.01, "Low": close * 0.99,
            "Close": close, "Adj Close": close, "Volume": np.full(n, 1_000_000),
            "Returns": pd.Series(close, index=dates).pct_change().fillna(0.0).values,
        }, index=dates)

    data = {"AAA": frame(1), "BBB": frame(2)}

    def fake_fetch(ticker, start, end, *args, **kwargs):
        return data[ticker].copy()

    def fake_benchmark(ticker, start, end, *args, **kwargs):
        return data["AAA"].copy()

    monkeypatch.setattr("quant_research.ui.live_fund.DataManager.fetch_stock_data", fake_fetch)
    monkeypatch.setattr("quant_research.ui.live_fund.DataManager.fetch_benchmark_data", fake_benchmark)

    panel = LiveFundPanel(config_path=tmp_path / "live.yaml")
    panel.bt_tickers.value = "AAA,BBB"
    panel.bt_start.value = dates[0].date()
    panel.bt_end.value = dates[-1].date()
    panel._on_backtest()
    assert "1/1 strategies backtested" in panel.bt_status.value
