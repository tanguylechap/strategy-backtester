"""Tests for the Plotly chart builders and dark renderer fallback."""
import numpy as np
import pandas as pd
import pytest

from quant_research.ui import charts


@pytest.fixture()
def series():
    rng = np.random.default_rng(7)
    idx = pd.date_range("2022-01-03", periods=800, freq="B")
    returns = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    equity = 1_000_000 * (1 + returns).cumprod()
    return idx, returns, equity


def _has_trace(fig, name_part):
    return any(name_part in (trace.name or "") for trace in fig.data)


def test_equity_curve_and_drawdown_are_dark_plotly_figures(series):
    idx, returns, equity = series
    fig = charts.equity_curve(equity, equity * 1.02, "Benchmark (SPY)")
    assert fig.layout.paper_bgcolor == charts.DARK_BG
    assert fig.layout.plot_bgcolor == charts.DARK_BG
    assert fig.data[0].line.color == charts.QRX_CHART_COLORS[0]
    assert len(fig.data) == 2
    assert fig.data[1].line.dash == "dash"
    assert fig.layout.yaxis.tickprefix == "$"
    assert fig.layout.colorway == tuple(charts.QRX_CHART_COLORS)

    dd = charts.drawdown(equity)
    assert _has_trace(dd, "Drawdown")
    assert dd.data[0].fill == "tozeroy"


def test_returns_and_monthly_heatmap_builders(series):
    idx, returns, _ = series
    dist = charts.returns_distribution(returns)
    assert dist.data[0].type == "histogram"
    heatmap = charts.monthly_heatmap(returns)
    assert heatmap.data[0].type == "heatmap"
    assert len(heatmap.data[0].x) == 12
    assert heatmap.layout.yaxis.autorange == "reversed"


def test_signal_chart_marks_buys_and_sells(series):
    idx, returns, _ = series
    price = 100 * (1 + returns).cumprod()
    data = pd.DataFrame({
        "Adj Close": price.values,
        "Volume": np.full(len(idx), 1_000_000),
    }, index=idx)
    signals = pd.DataFrame({"Signal": 0.0}, index=idx)
    signals.iloc[[30, 60]] = 1.0
    signals.iloc[[45, 75]] = -1.0
    fig = charts.signals(data, signals)
    names = [trace.name for trace in fig.data]
    assert "Price" in names
    assert "Buy" in names and "Sell" in names
    assert "Volume" in names
    assert fig.data[0].line.color == charts.QRX_CHART_COLORS[0]

    no_volume = charts.signals(data.drop(columns="Volume"), signals)
    assert "Volume" not in [trace.name for trace in no_volume.data]


def test_rolling_charts_and_monte_carlo(series):
    idx, returns, equity = series
    fig = charts.rolling_metrics(returns, returns * 0.8, window=252)
    assert len(fig.data) >= 2
    assert _has_trace(fig, "Rolling Sharpe")
    assert _has_trace(fig, "Rolling Beta")

    sharpes = charts.rolling_sharpe(returns)
    assert _has_trace(sharpes, "Rolling Sharpe")

    analytics = charts.rolling_analytics(returns)
    assert len(analytics.data) == 3

    mc = {
        "dates": idx,
        "equity_percentiles": [equity.values * 0.8, equity.values, equity.values * 1.2],
    }
    fan = charts.monte_carlo_fan(mc)
    assert _has_trace(fan, "Median")
    assert len(fan.data) == 3


def test_regime_ensemble_and_attribution_charts(series):
    idx, returns, equity = series
    regimes = pd.Series(
        np.where(returns > 0.004, "Low Vol", np.where(returns < -0.004, "High Vol", "Normal")),
        index=idx,
    )
    price_fig = charts.regime_price(100 * (1 + returns).cumprod(), regimes, ["Low Vol", "High Vol"])
    assert _has_trace(price_fig, "Price")
    assert _has_trace(price_fig, "Low Vol")

    timeline = charts.regime_timeline(regimes)
    assert len(timeline.data) == 3

    history = [
        {"date": dt, "weights": {"xgb": 0.5, "rf": 0.5}, "regime": "normal"}
        for dt in idx[::20]
    ]
    history[2]["regime"] = "high_vol"
    weights = charts.ensemble_weights(history, ["xgb", "rf"])
    assert len(weights.data) == 2
    assert weights.layout.yaxis.range[1] == pytest.approx(1.02)

    attribution = charts.factor_attribution({
        "total_cum": equity,
        "alpha_cum": equity * 0.8,
        "factor_contrib": {"mkt": returns * 0.5},
    })
    assert len(attribution.data) == 3

    bars = charts.sharpe_by_ticker({"A": 1.2, "B": -0.4})
    assert bars.data[0].type == "bar"
    assert list(bars.data[0].x) == ["A", "B"]

    feats = charts.feature_importance({"momentum": 0.4, "vol": 0.2})
    assert feats.data[0].orientation == "h"
    assert list(feats.data[0].y) == ["momentum", "vol"]


def test_overlay_live_growth_and_render_fallback(series):
    idx, returns, equity = series
    overlay = charts.equity_overlay({"A": equity, "B": equity * 0.9})
    assert len(overlay.data) == 2

    live = charts.live_growth({"a": returns, "b": returns * 0.5}, returns * 0.7, {"a": "Alpha"})
    assert _has_trace(live, "Alpha")
    assert _has_trace(live, "Live Fund")

    widget = charts.render_figure(overlay)
    assert widget is not None
    html_doc = charts.chart_html(overlay)
    assert "plotly" in html_doc.lower()


def test_empty_inputs_produce_empty_state_not_errors():
    empty = pd.Series(dtype=float)
    for builder in (
        charts.equity_curve, charts.drawdown, charts.returns_distribution,
        charts.monthly_heatmap, charts.rolling_metrics, charts.rolling_sharpe,
        charts.rolling_analytics,
    ):
        fig = builder(empty)
        assert len(fig.data) == 0
        assert fig.layout.annotations
    assert charts.monte_carlo_fan(None).layout.annotations
    assert charts.feature_importance({}).layout.annotations
