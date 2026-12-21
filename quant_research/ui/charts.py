"""Dark-themed interactive Plotly charts for the Quant Research Terminal.

Builders return plain ``plotly.graph_objects.Figure`` objects so they can be
unit-tested without a browser. ``render_figure`` wraps a figure in a
``FigureWidget`` when available and falls back to self-contained HTML.
"""
from __future__ import annotations

import html
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd
import ipywidgets as widgets

from ..utils import strip_timezone
from .theme import QRX_CHART_COLORS

try:  # pragma: no cover - exercised implicitly when plotly is installed
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except Exception:  # pragma: no cover - allows UI imports without plotly
    go = None
    make_subplots = None

CHART_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
    "displaylogo": False,
    "scrollZoom": False,
}

DARK_BG = "#0f172a"
GRID_COLOR = "#223047"
AXIS_LINE = "#334155"
TEXT_COLOR = "#e6edf7"
TEXT_SOFT = "#cbd5e1"
MUTED = "#94a3b8"
ACCENT = "#60a5fa"
POSITIVE = "#34d399"
WARNING = "#fbbf24"
DANGER = "#f87171"
NEUTRAL_LINE = "#94a3b8"


class ChartUnavailable(RuntimeError):
    """Raised when Plotly is not installed in the active environment."""


def plotly_available() -> bool:
    return go is not None


def _require_plotly() -> None:
    if go is None or make_subplots is None:
        raise ChartUnavailable(
            "Plotly is required for interactive charts. Install the core dependencies."
        )


def _as_series(obj: Any, *, numeric: bool = True) -> pd.Series:
    if obj is None:
        return pd.Series(dtype=float if numeric else object)
    if isinstance(obj, pd.Series):
        series = obj.copy()
    else:
        try:
            series = pd.Series(obj)
        except Exception:
            return pd.Series(dtype=float if numeric else object)
    if isinstance(series.index, pd.DatetimeIndex):
        series = strip_timezone(series)
    series = series[~pd.isna(series)]
    if numeric:
        try:
            series = series.astype(float)
        except (TypeError, ValueError):
            pass
    return series


def _as_text_series(obj: Any) -> pd.Series:
    return _as_series(obj, numeric=False)


def _downsample(series: pd.Series, max_points: int = 2500) -> pd.Series:
    if series is None or series.empty or len(series) <= max_points:
        return series
    step = max(1, int(np.ceil(len(series) / max_points)))
    out = series.iloc[::step]
    if len(out) == 0 or out.index[-1] != series.index[-1]:
        out = pd.concat([out, series.iloc[[-1]]])
    return out


def _limit_index(index: pd.Index, max_points: int = 300) -> pd.Index:
    if len(index) <= max_points:
        return index
    step = max(1, int(np.ceil(len(index) / max_points)))
    return index[::step]


def _empty_figure(message: str, *, title: str = "", height: int = 220):
    _require_plotly()
    fig = go.Figure()
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=TEXT_COLOR), x=0, xanchor="left"),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=TEXT_COLOR, family="Inter, system-ui, sans-serif", size=12),
        margin=dict(l=24, r=24, t=44 if title else 16, b=16),
        height=height,
        showlegend=False,
        annotations=[dict(
            text=message, x=0.5, y=0.5, xref="paper", yref="paper",
            showarrow=False, font=dict(color=MUTED, size=13),
        )],
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def _finalize(
    fig,
    *,
    title: str,
    height: int,
    legend: bool = True,
    hovermode: str = "closest",
    legend_orientation: str = "h",
):
    fig.update_layout(
        title=dict(
            text=title, font=dict(size=14, color=TEXT_COLOR),
            x=0, xanchor="left", y=0.97, yanchor="top",
        ),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(color=TEXT_COLOR, family="Inter, system-ui, -apple-system, sans-serif", size=12),
        margin=dict(l=58, r=24, t=58, b=44),
        hoverlabel=dict(
            bgcolor="#111c2f", bordercolor=AXIS_LINE,
            font=dict(color=TEXT_COLOR, size=12),
        ),
        hovermode=hovermode,
        showlegend=legend,
        legend=dict(
            orientation=legend_orientation,
            yanchor="bottom" if legend_orientation == "h" else "top",
            y=1.02 if legend_orientation == "h" else 1.0,
            xanchor="right" if legend_orientation == "h" else "left",
            x=1.0 if legend_orientation == "h" else 1.02,
            bgcolor="rgba(15,23,42,0)",
            font=dict(color=TEXT_SOFT, size=11),
        ),
        height=height,
        colorway=QRX_CHART_COLORS,
    )
    fig.update_xaxes(
        gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, showline=True,
        linecolor=AXIS_LINE, ticks="outside", tickcolor=GRID_COLOR,
        tickfont=dict(color=MUTED, size=11),
        title_font=dict(color=MUTED, size=11),
    )
    fig.update_yaxes(
        gridcolor=GRID_COLOR, zerolinecolor=GRID_COLOR, showline=False,
        tickfont=dict(color=MUTED, size=11),
        title_font=dict(color=MUTED, size=11),
    )
    return fig


def empty_figure(message: str, *, title: str = "", height: int = 220):
    """Expose a small dark empty-state figure for chart outputs."""
    return _empty_figure(message, title=title, height=height)


def equity_curve(
    equity: Any,
    benchmark_curve: Any = None,
    benchmark_label: str = "Benchmark",
    *,
    title: str = "Equity Curve",
    height: int = 380,
):
    _require_plotly()
    eq = _as_series(equity)
    if eq.empty:
        return _empty_figure("No equity curve data available.", title=title, height=220)
    eq_ds = _downsample(eq)
    traces = [go.Scatter(
        x=eq_ds.index, y=eq_ds.values, mode="lines", name="Strategy",
        line=dict(color=QRX_CHART_COLORS[0], width=2.4),
        hovertemplate="%{x|%Y-%m-%d}<br>Strategy: $%{y:,.0f}<extra></extra>",
    )]
    bench = _as_series(benchmark_curve)
    if not bench.empty:
        bench = bench.reindex(eq.index).dropna()
        if not bench.empty and float(bench.iloc[0]) != 0.0:
            bench = bench * (float(eq.iloc[0]) / float(bench.iloc[0]))
            bench = _downsample(bench)
            traces.append(go.Scatter(
                x=bench.index, y=bench.values, mode="lines",
                name=benchmark_label,
                line=dict(color=NEUTRAL_LINE, width=1.6, dash="dash"),
                hovertemplate=f"%{{x|%Y-%m-%d}}<br>{html.escape(str(benchmark_label))}: "
                              "$%{y:,.0f}<extra></extra>",
            ))
    fig = go.Figure(data=traces)
    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_yaxes(title_text="Portfolio value ($)", tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(title_text="Date")
    return fig


def drawdown(equity: Any, *, title: str = "Drawdown", height: int = 320):
    _require_plotly()
    eq = _as_series(equity)
    if eq.empty:
        return _empty_figure("No equity data available for drawdown.", title=title, height=220)
    dd = eq / eq.cummax().replace(0, np.nan) - 1.0
    dd = _downsample(dd.dropna())
    if dd.empty:
        return _empty_figure("Drawdown is unavailable for this series.", title=title, height=220)
    fig = go.Figure(go.Scatter(
        x=dd.index, y=dd.values, mode="lines", name="Drawdown",
        fill="tozeroy", fillcolor="rgba(248,113,113,0.22)",
        line=dict(color=DANGER, width=1.8),
        hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2%}<extra></extra>",
    ))
    _finalize(fig, title=title, height=height, legend=False, hovermode="x unified")
    fig.update_yaxes(title_text="Drawdown", tickformat=".0%")
    fig.update_xaxes(title_text="Date")
    return fig


def returns_distribution(
    returns: Any,
    *,
    title: str = "Daily Returns Distribution",
    height: int = 360,
):
    _require_plotly()
    r = _as_series(returns)
    if r.empty:
        return _empty_figure("No returns data available.", title=title, height=220)
    values = r.values * 100.0
    mean = float(r.mean() * 100.0)
    skew = float(r.skew()) if len(r) > 2 else 0.0
    kurt = float(r.kurtosis()) if len(r) > 3 else 0.0
    fig = go.Figure(go.Histogram(
        x=values, nbinsx=60, name="Daily returns",
        marker=dict(color=QRX_CHART_COLORS[0], line=dict(color="#0f172a", width=0.5)),
        opacity=0.82,
        hovertemplate="Return: %{x:.2f}%<br>Count: %{y}<extra></extra>",
    ))
    _finalize(fig, title=title, height=height, legend=False, hovermode="closest")
    fig.add_vline(
        x=mean, line=dict(color=WARNING, width=1.6, dash="dash"),
        annotation_text=f"Mean {mean:.2f}%", annotation_position="top",
        annotation_font=dict(color=WARNING, size=11),
    )
    fig.update_layout(
        bargap=0.03,
        annotations=[
            dict(
                x=0.99, y=0.98, xref="paper", yref="paper", xanchor="right",
                yanchor="top", showarrow=False,
                text=f"Skew {skew:.2f}  ·  Kurtosis {kurt:.2f}",
                font=dict(color=MUTED, size=11),
                bgcolor="rgba(17,28,47,0.85)", bordercolor=GRID_COLOR, borderwidth=1,
                borderpad=5,
            ),
        ],
    )
    fig.update_xaxes(title_text="Daily return (%)")
    fig.update_yaxes(title_text="Frequency")
    return fig


def monthly_heatmap(
    returns: Any,
    *,
    title: str = "Monthly Returns Heatmap",
    height: Optional[int] = None,
):
    _require_plotly()
    r = _as_series(returns)
    if r.empty:
        return _empty_figure("No returns data for the monthly heatmap.", title=title, height=220)
    if not isinstance(r.index, pd.DatetimeIndex):
        try:
            r.index = pd.to_datetime(r.index)
        except Exception:
            return _empty_figure("Monthly heatmap needs a date index.", title=title, height=220)
    try:
        monthly = r.resample("ME").apply(lambda x: (1.0 + x).prod() - 1.0)
    except ValueError:
        monthly = r.resample("M").apply(lambda x: (1.0 + x).prod() - 1.0)
    monthly = monthly.dropna()
    if monthly.empty:
        return _empty_figure("No monthly returns available.", title=title, height=220)
    years = sorted(int(y) for y in monthly.index.year.unique())
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    year_idx = {y: i for i, y in enumerate(years)}
    z = np.full((len(years), 12), np.nan)
    for dt, val in monthly.items():
        z[year_idx[int(dt.year)], int(dt.month) - 1] = float(val) * 100.0
    text = [
        [f"{v:.1f}%" if np.isfinite(v) else "" for v in row]
        for row in z
    ]
    fig_height = height or max(250, 100 + len(years) * 26)
    fig = go.Figure(go.Heatmap(
        z=z, x=month_names, y=[str(y) for y in years],
        zmin=-15, zmax=15,
        colorscale=[
            [0.0, "#7f1d1d"], [0.25, "#b91c1c"], [0.5, "#1e293b"],
            [0.75, "#047857"], [1.0, "#065f46"],
        ],
        text=text, texttemplate="%{text}",
        textfont=dict(color="#f8fafc", size=10),
        xgap=2, ygap=2, hoverongaps=False,
        colorbar=dict(
            title=dict(text="Return %", font=dict(color=MUTED, size=11)),
            tickfont=dict(color=MUTED, size=10), outlinewidth=0, thickness=10,
        ),
        hovertemplate="%{y} %{x}: %{z:.1f}%<extra></extra>",
    ))
    _finalize(fig, title=title, height=fig_height, legend=False, hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    return fig


def signals(
    data: pd.DataFrame,
    signals: Optional[pd.DataFrame] = None,
    *,
    title: str = "Price & Trading Signals",
    height: int = 430,
):
    _require_plotly()
    if data is None or not isinstance(data, pd.DataFrame) or data.empty:
        return _empty_figure("No price data for the signals chart.", title=title, height=220)
    price_col = "Adj Close" if "Adj Close" in data.columns else "Close"
    if price_col not in data.columns:
        return _empty_figure("No price column found for the signals chart.", title=title, height=220)
    price = _as_series(data[price_col])
    if price.empty:
        return _empty_figure("No price data for the signals chart.", title=title, height=220)

    volume = None
    if "Volume" in data.columns:
        vol = _as_series(data["Volume"])
        if not vol.empty:
            volume = vol.reindex(price.index).fillna(0.0)

    rows = 2 if volume is not None else 1
    if rows == 2:
        fig = make_subplots(
            rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
            row_heights=[0.74, 0.26],
        )
    else:
        fig = go.Figure()

    price_ds = _downsample(price)
    price_trace = go.Scatter(
        x=price_ds.index, y=price_ds.values, mode="lines", name="Price",
        line=dict(color=QRX_CHART_COLORS[0], width=1.7),
        hovertemplate="%{x|%Y-%m-%d}<br>Price: $%{y:,.2f}<extra></extra>",
    )
    if rows == 2:
        fig.add_trace(price_trace, row=1, col=1)
    else:
        fig.add_trace(price_trace)

    sig_series = pd.Series(dtype=float)
    if isinstance(signals, pd.DataFrame) and "Signal" in signals.columns and not signals.empty:
        sig_series = _as_series(signals["Signal"])
        sig_series = sig_series.reindex(price.index).dropna()
    if not sig_series.empty:
        buys = _limit_index(sig_series[sig_series > 0].index)
        sells = _limit_index(sig_series[sig_series < 0].index)
        if len(buys):
            trace = go.Scatter(
                x=buys, y=price.reindex(buys).values, mode="markers", name="Buy",
                marker=dict(symbol="triangle-up", size=9, color=POSITIVE,
                            line=dict(color="#0f172a", width=1)),
                hovertemplate="%{x|%Y-%m-%d}<br>Buy: $%{y:,.2f}<extra></extra>",
            )
            fig.add_trace(trace, row=1, col=1) if rows == 2 else fig.add_trace(trace)
        if len(sells):
            trace = go.Scatter(
                x=sells, y=price.reindex(sells).values, mode="markers", name="Sell",
                marker=dict(symbol="triangle-down", size=9, color=DANGER,
                            line=dict(color="#0f172a", width=1)),
                hovertemplate="%{x|%Y-%m-%d}<br>Sell: $%{y:,.2f}<extra></extra>",
            )
            fig.add_trace(trace, row=1, col=1) if rows == 2 else fig.add_trace(trace)

    if volume is not None:
        vol_ds = _downsample(volume)
        fig.add_trace(
            go.Bar(
                x=vol_ds.index, y=vol_ds.values, name="Volume",
                marker=dict(color="rgba(148,163,184,0.45)", line=dict(width=0)),
                hovertemplate="%{x|%Y-%m-%d}<br>Volume: %{y:,.0f}<extra></extra>",
            ),
            row=2, col=1,
        )

    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_xaxes(title_text="Date")
    if rows == 2:
        fig.update_yaxes(title_text="Price ($)", tickprefix="$", tickformat=",.2f",
                         row=1, col=1)
        fig.update_yaxes(title_text="Volume", tickformat=".2s", row=2, col=1)
    else:
        fig.update_yaxes(title_text="Price ($)", tickprefix="$", tickformat=",.2f")
    return fig


def rolling_metrics(
    returns: Any,
    benchmark_returns: Any = None,
    window: int = 252,
    *,
    title: str = "Rolling Risk Metrics",
    height: int = 470,
):
    _require_plotly()
    r = _as_series(returns)
    if r.empty:
        return _empty_figure("No returns data for rolling metrics.", title=title, height=220)
    if len(r) <= window:
        return _empty_figure(
            f"Need more than {window} observations for rolling metrics.",
            title=title, height=220,
        )
    rolling = r.rolling(window)
    sharpe = (rolling.mean() / rolling.std().replace(0, np.nan)) * np.sqrt(252)
    sharpe = _downsample(sharpe.dropna())

    beta = pd.Series(dtype=float)
    b = _as_series(benchmark_returns)
    if not b.empty:
        common = r.index.intersection(b.index)
        if len(common) > window:
            r_a = r.loc[common]
            b_a = b.loc[common]
            cov = r_a.rolling(window).cov(b_a)
            var = b_a.rolling(window).var()
            beta = _downsample((cov / var.replace(0, np.nan)).dropna())

    rows = 2 if not beta.empty else 1
    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.08,
        row_heights=[0.5, 0.5] if rows == 2 else [1.0],
    )
    fig.add_trace(
        go.Scatter(
            x=sharpe.index, y=sharpe.values, mode="lines",
            name=f"Rolling Sharpe ({window}d)",
            line=dict(color=QRX_CHART_COLORS[0], width=1.7),
            hovertemplate="%{x|%Y-%m-%d}<br>Sharpe: %{y:.2f}<extra></extra>",
        ),
        row=1, col=1,
    )
    fig.add_hline(y=0, line=dict(color=NEUTRAL_LINE, dash="dash", width=1), row=1, col=1)
    fig.add_hline(y=1, line=dict(color=POSITIVE, dash="dot", width=1), row=1, col=1)
    if rows == 2:
        fig.add_trace(
            go.Scatter(
                x=beta.index, y=beta.values, mode="lines",
                name=f"Rolling Beta ({window}d)",
                line=dict(color=QRX_CHART_COLORS[3], width=1.7),
                hovertemplate="%{x|%Y-%m-%d}<br>Beta: %{y:.2f}<extra></extra>",
            ),
            row=2, col=1,
        )
        fig.add_hline(y=1, line=dict(color=NEUTRAL_LINE, dash="dash", width=1), row=2, col=1)

    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_yaxes(title_text=f"Rolling Sharpe ({window}d)", row=1, col=1)
    if rows == 2:
        fig.update_yaxes(title_text=f"Rolling Beta ({window}d)", row=2, col=1)
    fig.update_xaxes(title_text="Date", row=rows, col=1)
    return fig


def rolling_sharpe(
    returns: Any,
    window: int = 252,
    *,
    title: str = "Rolling 1-Year Sharpe Ratio (Out-of-Sample)",
    height: int = 340,
):
    _require_plotly()
    r = _as_series(returns)
    if r.empty or len(r) <= window:
        return _empty_figure(
            f"Need more than {window} observations for the rolling Sharpe chart.",
            title=title, height=220,
        )
    rolling = r.rolling(window)
    sharpe = (rolling.mean() / rolling.std().replace(0, np.nan)) * np.sqrt(252)
    sharpe = _downsample(sharpe.dropna())
    if sharpe.empty:
        return _empty_figure("Rolling Sharpe is unavailable for this series.",
                             title=title, height=220)
    fig = go.Figure(go.Scatter(
        x=sharpe.index, y=sharpe.values, mode="lines", name="Rolling Sharpe",
        line=dict(color=QRX_CHART_COLORS[0], width=1.8),
        fill="tozeroy", fillcolor="rgba(96,165,250,0.12)",
        hovertemplate="%{x|%Y-%m-%d}<br>Sharpe: %{y:.2f}<extra></extra>",
    ))
    _finalize(fig, title=title, height=height, legend=False, hovermode="x unified")
    fig.add_hline(y=0, line=dict(color=NEUTRAL_LINE, dash="dash", width=1))
    fig.add_hline(
        y=1, line=dict(color=POSITIVE, dash="dot", width=1.2),
        annotation_text="Sharpe = 1", annotation_position="top right",
        annotation_font=dict(color=POSITIVE, size=10),
    )
    fig.update_yaxes(title_text="Sharpe")
    fig.update_xaxes(title_text="Date")
    return fig


def rolling_analytics(
    returns: Any,
    *,
    title: str = "Rolling Analytics",
    height: int = 560,
):
    _require_plotly()
    r = _as_series(returns)
    if r.empty or len(r) < 63:
        return _empty_figure(
            "Not enough data for rolling analytics (need 63+ observations).",
            title=title, height=220,
        )
    roll_std = r.rolling(63).std().replace(0, np.nan)
    roll_sharpe = ((r.rolling(63).mean() / roll_std) * np.sqrt(252)).dropna()
    roll_vol = (r.rolling(21).std() * np.sqrt(252)).dropna()
    eq = (1.0 + r).cumprod()
    dd = (eq / eq.cummax().replace(0, np.nan) - 1.0).dropna()

    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.07,
        row_heights=[0.34, 0.30, 0.36],
    )
    if not roll_sharpe.empty:
        rs = _downsample(roll_sharpe)
        fig.add_trace(
            go.Scatter(
                x=rs.index, y=rs.values, mode="lines", name="Rolling Sharpe (63d)",
                line=dict(color=QRX_CHART_COLORS[0], width=1.4),
                fill="tozeroy", fillcolor="rgba(96,165,250,0.12)",
                hovertemplate="%{x|%Y-%m-%d}<br>Sharpe: %{y:.2f}<extra></extra>",
            ),
            row=1, col=1,
        )
    fig.add_hline(y=0, line=dict(color=NEUTRAL_LINE, dash="dash", width=1), row=1, col=1)

    if not roll_vol.empty:
        rv = _downsample(roll_vol)
        fig.add_trace(
            go.Scatter(
                x=rv.index, y=rv.values, mode="lines", name="Rolling Volatility (21d)",
                line=dict(color=WARNING, width=1.4),
                fill="tozeroy", fillcolor="rgba(251,191,36,0.10)",
                hovertemplate="%{x|%Y-%m-%d}<br>Volatility: %{y:.2%}<extra></extra>",
            ),
            row=2, col=1,
        )

    if not dd.empty:
        dd_ds = _downsample(dd)
        fig.add_trace(
            go.Scatter(
                x=dd_ds.index, y=dd_ds.values, mode="lines", name="Drawdown",
                line=dict(color=DANGER, width=1.4),
                fill="tozeroy", fillcolor="rgba(248,113,113,0.22)",
                hovertemplate="%{x|%Y-%m-%d}<br>Drawdown: %{y:.2%}<extra></extra>",
            ),
            row=3, col=1,
        )

    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_yaxes(title_text="Rolling Sharpe (63d)", row=1, col=1)
    fig.update_yaxes(title_text="Rolling Volatility (21d ann.)", tickformat=".0%",
                     row=2, col=1)
    fig.update_yaxes(title_text="Drawdown", tickformat=".0%", row=3, col=1)
    fig.update_xaxes(title_text="Date", row=3, col=1)
    return fig


def monte_carlo_fan(
    mc: Optional[Mapping[str, Any]],
    *,
    title: str = "Monte Carlo Equity Fan Chart",
    height: int = 380,
):
    _require_plotly()
    if not mc:
        return _empty_figure("No Monte Carlo results to chart.", title=title, height=220)
    dates = mc.get("dates")
    percentiles = mc.get("equity_percentiles")
    if dates is None or not percentiles or len(percentiles) != 3:
        return _empty_figure("Monte Carlo percentiles are unavailable.",
                             title=title, height=220)
    try:
        idx = pd.DatetimeIndex(pd.to_datetime(dates))
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
    except Exception:
        return _empty_figure("Monte Carlo dates are invalid.", title=title, height=220)
    ep5, ep50, ep95 = (np.asarray(p, dtype=float) for p in percentiles)
    size = min(len(idx), len(ep5), len(ep50), len(ep95))
    if size == 0:
        return _empty_figure("Monte Carlo results are empty.", title=title, height=220)
    frame = pd.DataFrame(
        {"p5": ep5[:size], "p50": ep50[:size], "p95": ep95[:size]},
        index=idx[:size],
    ).dropna()
    if frame.empty:
        return _empty_figure("Monte Carlo results are empty.", title=title, height=220)
    if len(frame) > 2500:
        step = max(1, int(np.ceil(len(frame) / 2500)))
        frame = frame.iloc[::step]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=frame.index, y=frame["p95"], mode="lines",
        line=dict(width=0), hoverinfo="skip", showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=frame.index, y=frame["p5"], mode="lines",
        fill="tonexty", fillcolor="rgba(52,211,153,0.18)",
        line=dict(width=0), name="5–95% band",
        hovertemplate="%{x|%Y-%m-%d}<br>5th percentile: $%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=frame.index, y=frame["p50"], mode="lines", name="Median",
        line=dict(color=POSITIVE, width=2.2),
        hovertemplate="%{x|%Y-%m-%d}<br>Median: $%{y:,.0f}<extra></extra>",
    ))
    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_yaxes(title_text="Portfolio value ($)", tickprefix="$", tickformat=",.0f")
    fig.update_xaxes(title_text="Date")
    return fig


def sharpe_by_ticker(
    sharpes: Mapping[str, Any] | pd.Series,
    *,
    title: str = "Sharpe Ratio by Ticker",
    height: int = 340,
):
    _require_plotly()
    if isinstance(sharpes, pd.Series):
        items = list(sharpes.items())
    elif isinstance(sharpes, Mapping):
        items = list(sharpes.items())
    else:
        items = []
    rows = []
    for key, value in items:
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(score):
            rows.append((str(key), score))
    if not rows:
        return _empty_figure("No Sharpe ratios to chart.", title=title, height=220)
    rows.sort(key=lambda item: item[1], reverse=True)
    labels = [k for k, _ in rows]
    values = [v for _, v in rows]
    colors = [POSITIVE if v >= 0 else DANGER for v in values]
    fig = go.Figure(go.Bar(
        x=labels, y=values, marker=dict(color=colors, line=dict(width=0)),
        hovertemplate="%{x}<br>Sharpe: %{y:.2f}<extra></extra>",
    ))
    _finalize(fig, title=title, height=height, legend=False, hovermode="closest")
    fig.update_xaxes(tickangle=-35)
    fig.update_yaxes(title_text="Sharpe Ratio")
    fig.add_hline(y=0, line=dict(color=NEUTRAL_LINE, dash="dash", width=1))
    fig.add_hline(
        y=1, line=dict(color=POSITIVE, dash="dot", width=1.2),
        annotation_text="Sharpe = 1", annotation_position="top right",
        annotation_font=dict(color=POSITIVE, size=10),
    )
    fig.update_layout(bargap=0.35)
    return fig


def equity_overlay(
    curves: Mapping[str, Any],
    *,
    title: str = "Equity Curves — Top by Sharpe",
    height: int = 380,
    max_series: int = 20,
):
    _require_plotly()
    traces = []
    for i, (ticker, equity) in enumerate((curves or {}).items()):
        if len(traces) >= max_series:
            break
        eq = _as_series(equity)
        if eq.empty:
            continue
        first = float(eq.iloc[0])
        if first == 0.0 or not np.isfinite(first):
            continue
        norm = eq * (100.0 / first)
        norm = _downsample(norm)
        color = QRX_CHART_COLORS[i % len(QRX_CHART_COLORS)]
        traces.append(go.Scatter(
            x=norm.index, y=norm.values, mode="lines", name=str(ticker),
            line=dict(color=color, width=1.5),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{html.escape(str(ticker))}: "
                          "%{y:.1f}<extra></extra>",
        ))
    if not traces:
        return _empty_figure("No equity curves available.", title=title, height=220)
    fig = go.Figure(data=traces)
    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_layout(
        legend=dict(
            orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0,
            bgcolor="rgba(15,23,42,0)", font=dict(color=TEXT_SOFT, size=10),
        ),
        margin=dict(l=58, r=24, t=58, b=84),
    )
    fig.update_yaxes(title_text="Normalised value (base 100)")
    fig.update_xaxes(title_text="Date")
    return fig


def regime_price(
    price: Any,
    regimes: Any,
    highlight_states: Optional[Sequence[str]] = None,
    *,
    title: str = "Stock Price with HMM Regime Highlights",
    height: int = 380,
):
    _require_plotly()
    price_s = _as_series(price)
    regimes_s = _as_text_series(regimes)
    if price_s.empty or regimes_s.empty:
        return _empty_figure("No price or regime data available.", title=title, height=220)
    common = price_s.index.intersection(regimes_s.index)
    if len(common) == 0:
        return _empty_figure("No overlapping dates for the regime chart.",
                             title=title, height=220)
    price_s = price_s.loc[common]
    regimes_s = regimes_s.loc[common]
    all_states = sorted(
        str(s) for s in regimes_s.dropna().unique()
        if isinstance(s, str) and s != "Unknown"
    )
    if not all_states:
        return _empty_figure("No valid regimes to plot.", title=title, height=220)
    if highlight_states is None:
        states = all_states
    else:
        allowed = set(all_states)
        states = [str(s) for s in highlight_states if str(s) in allowed]
        if not states:
            states = all_states
    state_colors = {
        state: QRX_CHART_COLORS[i % len(QRX_CHART_COLORS)]
        for i, state in enumerate(all_states)
    }

    price_ds = _downsample(price_s)
    fig = go.Figure(go.Scatter(
        x=price_ds.index, y=price_ds.values, mode="lines", name="Price",
        line=dict(color=TEXT_COLOR, width=1.8),
        hovertemplate="%{x|%Y-%m-%d}<br>Price: $%{y:,.2f}<extra></extra>",
    ))
    for state in states:
        color = state_colors[state]
        fig.add_trace(go.Scatter(
            x=[None], y=[None], mode="markers", name=state,
            marker=dict(color=color, size=8, symbol="square"),
        ))
        mask = (regimes_s == state).to_numpy(dtype=bool)
        changes = np.diff(mask.astype(int), prepend=0, append=0)
        starts = np.where(changes == 1)[0]
        ends = np.where(changes == -1)[0] - 1
        for start, end in zip(starts, ends):
            if end > start:
                x0, x1 = common[start], common[end]
            else:
                x0 = common[start]
                x1 = common[min(start + 1, len(common) - 1)]
            fig.add_vrect(
                x0=x0, x1=x1, fillcolor=color, opacity=0.14,
                line_width=0, layer="below",
            )
    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_yaxes(title_text="Price ($)", tickprefix="$", tickformat=",.2f")
    fig.update_xaxes(title_text="Date")
    return fig


def regime_timeline(
    regimes: Any,
    *,
    title: str = "HMM Regime Timeline",
    height: int = 270,
):
    _require_plotly()
    reg = _as_text_series(regimes)
    if reg.empty:
        return _empty_figure("No regime timeline available.", title=title, height=220)
    reg = reg[reg != "Unknown"]
    states = sorted(str(s) for s in reg.unique() if isinstance(s, str))
    if not states:
        return _empty_figure("No valid regimes to plot.", title=title, height=220)
    if len(reg) > 4000:
        step = max(1, int(np.ceil(len(reg) / 4000)))
        reg = reg.iloc[::step]
    state_idx = {state: i for i, state in enumerate(states)}
    fig = go.Figure()
    for state in states:
        color = QRX_CHART_COLORS[state_idx[state] % len(QRX_CHART_COLORS)]
        subset = reg[reg == state]
        fig.add_trace(go.Scattergl(
            x=subset.index, y=[state_idx[state]] * len(subset),
            mode="markers", name=state,
            marker=dict(color=color, size=7, opacity=0.75),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{html.escape(state)}<extra></extra>",
        ))
    _finalize(fig, title=title, height=height, hovermode="closest")
    fig.update_yaxes(
        title_text="Regime",
        tickmode="array",
        tickvals=list(state_idx.values()),
        ticktext=[str(s) for s in states],
    )
    fig.update_xaxes(title_text="Date")
    return fig


def ensemble_weights(
    history: Optional[Sequence[Mapping[str, Any]]],
    models: Optional[Iterable[str]] = None,
    *,
    title: str = "Ensemble Weight Evolution",
    height: int = 340,
):
    _require_plotly()
    if not history:
        return _empty_figure("No ensemble history available.", title=title, height=220)
    if models is None:
        model_names = sorted(set().union(*[
            set((h.get("weights") or {}).keys()) for h in history
        ]))
    else:
        model_names = list(models)
    try:
        dates = pd.DatetimeIndex(pd.to_datetime([h.get("date") for h in history]))
        if dates.tz is not None:
            dates = dates.tz_convert("UTC").tz_localize(None)
    except Exception:
        dates = list(range(len(history)))
    fig = go.Figure()
    for i, model in enumerate(model_names):
        values = [float((h.get("weights") or {}).get(model, 0.0)) for h in history]
        if not any(v > 0 for v in values):
            continue
        fig.add_trace(go.Scatter(
            x=dates, y=values, mode="lines+markers", name=str(model),
            line=dict(color=QRX_CHART_COLORS[i % len(QRX_CHART_COLORS)], width=1.5),
            marker=dict(size=3),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{html.escape(str(model))}: "
                          "%{y:.2f}<extra></extra>",
        ))
    regimes_present = any("regime" in h for h in history)
    if regimes_present:
        for i, entry in enumerate(history):
            if entry.get("regime") != "high_vol":
                continue
            x0 = dates[i]
            if i + 1 < len(dates):
                x1 = dates[i + 1]
            else:
                try:
                    x1 = pd.Timestamp(x0) + pd.Timedelta(days=1)
                except Exception:
                    x1 = x0
            fig.add_vrect(
                x0=x0, x1=x1, fillcolor=DANGER, opacity=0.10,
                line_width=0, layer="below",
            )
    if not fig.data:
        return _empty_figure("No model weights to chart.", title=title, height=220)
    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_yaxes(title_text="Weight", range=[0.0, 1.02], tickformat=".0%")
    fig.update_xaxes(title_text="Date")
    return fig


def feature_importance(
    features: Any,
    *,
    title: str = "Feature Importance",
    height: int = 420,
    top: Optional[int] = 20,
):
    _require_plotly()
    pairs = []
    if isinstance(features, pd.Series):
        pairs = list(features.items())
    elif isinstance(features, Mapping):
        pairs = list(features.items())
    elif features is not None:
        try:
            pairs = list(features)
        except TypeError:
            pairs = []
    clean = []
    for name, value in pairs:
        try:
            score = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(score):
            clean.append((str(name), score))
    if not clean:
        return _empty_figure("No feature importances available.", title=title, height=220)
    clean.sort(key=lambda item: item[1], reverse=True)
    if top is not None:
        clean = clean[:top]
    names = [k for k, _ in clean]
    values = [v for _, v in clean]
    fig_height = height if height else max(220, 70 + len(names) * 22)
    fig = go.Figure(go.Bar(
        x=values, y=names, orientation="h",
        marker=dict(color=QRX_CHART_COLORS[0], line=dict(width=0)),
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    _finalize(fig, title=title, height=fig_height, legend=False, hovermode="closest")
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(title_text="Importance")
    fig.update_layout(bargap=0.25)
    return fig


def factor_attribution(
    attr: Optional[Mapping[str, Any]],
    *,
    title: str = "Cumulative Return Attribution",
    height: int = 380,
):
    _require_plotly()
    if not attr:
        return _empty_figure("No factor attribution available.", title=title, height=220)
    total = _as_series(attr.get("total_cum"))
    alpha = _as_series(attr.get("alpha_cum"))
    fig = go.Figure()
    if not total.empty:
        total_ds = _downsample(total * 100.0)
        fig.add_trace(go.Scatter(
            x=total_ds.index, y=total_ds.values, mode="lines", name="Strategy",
            line=dict(color=TEXT_COLOR, width=2.2),
            hovertemplate="%{x|%Y-%m-%d}<br>Strategy: %{y:.1f}%<extra></extra>",
        ))
    if not alpha.empty:
        alpha_ds = _downsample(alpha * 100.0)
        fig.add_trace(go.Scatter(
            x=alpha_ds.index, y=alpha_ds.values, mode="lines", name="Alpha",
            line=dict(color=POSITIVE, width=1.6, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>Alpha: %{y:.1f}%<extra></extra>",
        ))
    for i, (name, contrib_obj) in enumerate((attr.get("factor_contrib") or {}).items()):
        contrib = _as_series(contrib_obj)
        if contrib.empty:
            continue
        ds = _downsample(contrib * 100.0)
        fig.add_trace(go.Scatter(
            x=ds.index, y=ds.values, mode="lines", name=str(name),
            line=dict(
                color=QRX_CHART_COLORS[(i + 1) % len(QRX_CHART_COLORS)],
                width=1.3, dash="dot",
            ),
            opacity=0.85,
        ))
    if not fig.data:
        return _empty_figure("No attribution series available.", title=title, height=220)
    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_yaxes(title_text="Cumulative Return (%)", ticksuffix="%")
    fig.update_xaxes(title_text="Date")
    return fig


def rolling_betas(
    betas_df: Optional[pd.DataFrame],
    *,
    title: str = "Rolling Factor Exposures (252-day window)",
    height: int = 360,
):
    _require_plotly()
    if betas_df is None or not isinstance(betas_df, pd.DataFrame) or betas_df.empty:
        return _empty_figure("No rolling beta data available.", title=title, height=220)
    cols = [c for c in betas_df.columns if str(c).startswith("beta_")]
    if not cols:
        return _empty_figure("No rolling beta columns found.", title=title, height=220)
    fig = go.Figure()
    for i, col in enumerate(cols):
        series = _as_series(betas_df[col])
        if series.empty:
            continue
        ds = _downsample(series)
        name = str(col).replace("beta_", "")
        fig.add_trace(go.Scatter(
            x=ds.index, y=ds.values, mode="lines", name=name,
            line=dict(color=QRX_CHART_COLORS[i % len(QRX_CHART_COLORS)], width=1.5),
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{html.escape(name)}: "
                          "%{y:.3f}<extra></extra>",
        ))
    if not fig.data:
        return _empty_figure("No rolling beta data available.", title=title, height=220)
    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.update_yaxes(title_text="Beta")
    fig.update_xaxes(title_text="Date")
    return fig


def live_growth(
    raw_by_strategy: Mapping[str, Any],
    combined: Any = None,
    labels: Optional[Mapping[str, str]] = None,
    *,
    title: str = "Live selection — growth of $1",
    height: int = 360,
):
    _require_plotly()
    label_map = labels or {}
    traces = []
    for i, (name, returns) in enumerate((raw_by_strategy or {}).items()):
        r = _as_series(returns)
        if r.empty:
            continue
        growth = _downsample((1.0 + r).cumprod())
        label = label_map.get(name, str(name))
        traces.append(go.Scatter(
            x=growth.index, y=growth.values, mode="lines", name=str(label),
            line=dict(color=QRX_CHART_COLORS[i % len(QRX_CHART_COLORS)],
                      width=1.4),
            opacity=0.85,
            hovertemplate=f"%{{x|%Y-%m-%d}}<br>{html.escape(str(label))}: "
                          "%{y:.3f}<extra></extra>",
        ))
    if combined is not None:
        combined_s = _as_series(combined)
        if not combined_s.empty:
            growth = _downsample((1.0 + combined_s).cumprod())
            traces.append(go.Scatter(
                x=growth.index, y=growth.values, mode="lines",
                name="Live Fund (weighted)",
                line=dict(color=ACCENT, width=2.4),
                hovertemplate="%{x|%Y-%m-%d}<br>Live Fund (weighted): "
                              "%{y:.3f}<extra></extra>",
            ))
    if not traces:
        return _empty_figure("No live strategy returns to chart.", title=title, height=220)
    fig = go.Figure(data=traces)
    _finalize(fig, title=title, height=height, hovermode="x unified")
    fig.add_hline(y=1.0, line=dict(color=NEUTRAL_LINE, dash="dash", width=1))
    fig.update_yaxes(title_text="Growth of $1")
    fig.update_xaxes(title_text="Date")
    return fig


def chart_html(fig, *, include_plotlyjs: bool = False) -> str:
    if fig is None:
        return ""
    return fig.to_html(
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        config=CHART_CONFIG,
    )


def render_figure(fig, *, height: Optional[int] = None) -> widgets.Widget:
    """Return a live FigureWidget, or a self-contained HTML fallback."""
    if fig is None:
        return widgets.HTML(
            '<div class="qrx-card qrx-muted">No chart data available.</div>'
        )
    try:
        figure_widget = go.FigureWidget(fig)
        if height is not None:
            figure_widget.update_layout(height=height)
        try:
            figure_widget._config = CHART_CONFIG
        except Exception:
            pass
        return figure_widget
    except Exception:
        try:
            doc = fig.to_html(
                full_html=False,
                include_plotlyjs="cdn",
                config=CHART_CONFIG,
                default_height=f"{height or getattr(fig.layout, 'height', None) or 380}px",
                default_width="100%",
            )
            return widgets.HTML(f'<div class="qrx-chart">{doc}</div>')
        except Exception as exc:
            return widgets.HTML(
                '<div class="qrx-card qrx-muted">Chart could not be rendered: '
                f'{html.escape(str(exc))}</div>'
            )
