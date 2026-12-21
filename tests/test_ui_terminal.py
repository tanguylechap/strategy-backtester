"""Tests for the fixed-dark research terminal shell and KPI overview."""
import numpy as np
import pandas as pd

from quant_research.analytics.engine import AnalyticsEngine
from quant_research.ui import notebook as notebook_module
from quant_research.ui.theme import DARK_THEME_CSS


def _bt():
    return notebook_module.HedgeFundBacktester()


def test_fixed_dark_theme_is_scoped():
    assert ".qrx-app" in DARK_THEME_CSS
    assert "#0b1220" in DARK_THEME_CSS
    assert "--jp-layout-color1: #0f172a" in DARK_THEME_CSS


def test_backtester_shell_builds_sidebar_and_result_tabs(monkeypatch):
    bt = _bt()
    shown = []
    monkeypatch.setattr(notebook_module, "display", lambda obj: shown.append(obj))
    bt.display_interface()
    assert shown, "display_interface should render the app shell"
    assert bt._main_tabs.titles == ["Backtester", "Live Paper Fund", "Help & Concepts"]
    assert bt.result_tabs.titles == ["Overview", "Charts", "Risk & Trades", "Optimisation", "Validation"]
    assert len(bt.sidebar_accordion.children) == 7
    assert [bt.sidebar_accordion.get_title(i) for i in range(7)] == [
        "Data & Universe", "Strategy", "Costs & Execution", "Risk & Analysis",
        "ML & Regime", "Optimisation", "Session",
    ]


def test_date_preset_and_ticker_preview_update():
    bt = _bt()
    bt.mode_toggle.value = "Multi"
    assert "20 ticker(s)" in bt.setup_summary_html.value
    assert "AAPL" in bt.ticker_preview_html.value
    bt.date_preset.value = "1Y"
    assert (bt.end_date.value - bt.start_date.value).days >= 360
    assert (bt.end_date.value - bt.start_date.value).days <= 370


def test_overview_kpi_html_renders_metrics():
    bt = _bt()
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    returns = pd.Series(np.linspace(-0.005, 0.01, 60), index=idx)
    equity = 1_000_000 * (1 + returns).cumprod()
    metrics = AnalyticsEngine.calculate_metrics(returns, equity)
    fmt = AnalyticsEngine.format_metrics(metrics)
    res = {"returns": returns, "equity_curve": equity, "signals": pd.DataFrame(), "trades": pd.DataFrame()}
    html = bt._render_overview("AAPL", res, metrics, fmt, False, False)
    assert "qrx-kpi-grid" in html
    assert "Total Return" in html
    assert "CAGR" in html
    assert "Sharpe" in html
    assert "Run context" in html
