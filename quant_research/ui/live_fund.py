"""Live Paper Fund UI panel.

Lets the user choose the live strategy set, edit each strategy's parameters and
capital weight, save the shared live config, and backtest the exact saved
selection in a separate area.
"""
from __future__ import annotations

import html
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import ipywidgets as widgets
from IPython.display import HTML, clear_output, display

from ..analytics.engine import AnalyticsEngine
from ..backtesting.runner import BacktestRunner
from ..config.constants import DEFAULT_MULTI_UNIVERSE_TEXT
from ..data.manager import DataManager
from ..live.portfolio_config import (
    CONFIG_PATH,
    DEFAULT_COMPONENT_WEIGHTS,
    SPEC_BY_NAME,
    STRATEGY_SPECS,
    TECHNICAL_NAMES,
    default_live_config,
    load_live_config,
    normalize_enabled_weights,
    param_summary,
    resolve_live_config,
    resolve_regime_overlays,
    save_live_config,
    validate_live_config,
)
from ..live.strategies import compute_signals
from ..live.regime import RegimeSpec, causal_hmm_walkforward, multiplier_for_state
from . import charts
from .chrome_tabs import ChromeTabs

logger = logging.getLogger(__name__)

_LIVE_STYLE = """
<style>
.hf-live-panel {
    --hf-surface: var(--qrx-surface, #0f172a);
    --hf-surface-2: var(--qrx-surface-2, #111c2f);
    --hf-surface-3: var(--qrx-surface-3, #17243a);
    --hf-text: var(--qrx-text, #e6edf7);
    --hf-text-soft: var(--qrx-text-soft, #cbd5e1);
    --hf-muted: var(--qrx-muted, #94a3b8);
    --hf-border: var(--qrx-border, #223047);
    --hf-accent: var(--qrx-accent, #60a5fa);
    color: var(--hf-text);
}
.hf-live-hero {
    background: linear-gradient(120deg, #0f2747 0%, #1e3a8a 55%, #2563eb 100%);
    border-radius: 16px;
    padding: 20px 24px;
    color: #ffffff;
    margin-bottom: 12px;
    box-shadow: 0 8px 24px rgba(15, 39, 71, 0.18);
}
.hf-live-kicker { font-size: 11px; letter-spacing: 0.14em; text-transform: uppercase; color: #bfdbfe; font-weight: 700; }
.hf-live-title { font-size: 24px; font-weight: 700; margin: 4px 0 2px 0; color: #ffffff; }
.hf-live-sub { font-size: 13px; color: #dbeafe; margin: 0; }
.hf-live-pill {
    display: inline-block; padding: 4px 10px; border-radius: 999px;
    background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.25);
    font-size: 11px; font-weight: 700; color: #ffffff; margin-left: 6px;
}
.hf-live-card {
    background: var(--hf-surface); border: 1px solid var(--hf-border); border-radius: 14px;
    padding: 14px 16px; margin-bottom: 12px; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
    color: var(--hf-text);
}
.hf-live-card-title { font-size: 14px; font-weight: 700; color: var(--hf-text); margin: 0 0 8px 0; }
.hf-live-strong { color: var(--hf-text); font-weight: 700; }
.hf-live-badge {
    display: inline-block; padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 700;
    border: 1px solid transparent;
}
.hf-live-badge-on { background: rgba(5,150,105,0.18); color: #a7f3d0; border-color: rgba(52,211,153,0.35); }
.hf-live-badge-off { background: var(--hf-surface-2); color: var(--hf-text-soft, #cbd5e1); border-color: var(--hf-border); }
.hf-live-badge-warn { background: rgba(180,83,9,0.20); color: #fde68a; border-color: rgba(251,191,36,0.35); }
.hf-live-badge-info { background: rgba(37,99,235,0.18); color: #bfdbfe; border-color: rgba(96,165,250,0.40); }
.hf-live-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 12.5px; color: var(--hf-text); }
.hf-live-table th { text-align: left; padding: 8px 10px; color: var(--hf-muted); font-weight: 700; border-bottom: 2px solid var(--hf-border); background: var(--hf-surface-2); }
.hf-live-table td { padding: 8px 10px; border-bottom: 1px solid var(--hf-border); vertical-align: top; color: var(--hf-text); }
.hf-live-table tr:last-child td { border-bottom: none; }
.hf-live-table tr.hf-live-total-row td { background: rgba(37, 99, 235, 0.13); font-weight: 700; }
.hf-live-muted { color: var(--hf-muted); font-size: 12px; }
.hf-live-help { color: var(--hf-muted); font-size: 11px; margin: 2px 0 6px 4px; }
.hf-live-editor-wrap { padding: 2px 4px; }
.hf-live-backtest-out { background: var(--hf-surface-2); border: 1px solid var(--hf-border); border-radius: 12px; padding: 12px; }
.hf-live-panel .widget-label, .hf-live-panel label { color: var(--hf-text) !important; }
.hf-live-panel .hf-live-card .jupyter-button {
    background: var(--hf-surface-2) !important; color: var(--hf-text) !important;
    border: 1px solid var(--hf-border) !important; border-radius: 8px !important;
}
.hf-live-panel .hf-live-card .jupyter-button.mod-primary {
    background: var(--qrx-accent-strong, #3b82f6) !important; color: #ffffff !important;
    border-color: transparent !important;
}
.hf-live-panel .hf-live-card .jupyter-button:hover { filter: brightness(0.97); }
.hf-live-panel .jp-OutputArea-output, .hf-live-panel .output_area { color: var(--hf-text); background: transparent; }
</style>
"""

def _weight_summary_html(config: Dict[str, Any]) -> str:
    entries = config["strategies"]
    enabled = [name for name, entry in entries.items() if entry["enabled"]]
    weight = sum(float(entries[name]["capital_weight"]) for name in enabled)
    warnings = validate_live_config(config)
    weight_ok = weight <= 1.0 + 1e-4
    badge = "hf-live-badge-on" if weight_ok and not warnings else "hf-live-badge-warn"
    cash = max(0.0, 100.0 - weight * 100.0)
    text = f"Invested {weight * 100:.1f}% · Cash {cash:.1f}%"
    return f'<span class="hf-live-badge {badge}">{text}</span>'


class LiveFundPanel:
    """Interactive live-fund strategy manager and backtest panel."""

    def __init__(self, host: Any = None, config_path: Optional[Path] = None):
        self.host = host
        self.config_path = Path(config_path) if config_path is not None else CONFIG_PATH
        self._loading = False
        self._dirty = False
        self._load_error: Optional[str] = None
        self.config: Dict[str, Any] = self._load_initial_config()
        self._editing = next((spec.internal for spec in STRATEGY_SPECS
                              if self.config["strategies"][spec.internal]["enabled"]),
                             STRATEGY_SPECS[0].internal)
        self._param_widgets: Dict[str, widgets.Widget] = {}
        self._component_widgets: Dict[str, widgets.FloatText] = {}
        self._regime_mult_widgets: Dict[str, widgets.FloatText] = {}
        self._build_ui()

    # ------------------------------------------------------------------
    #  Config loading / state
    # ------------------------------------------------------------------
    def _load_initial_config(self) -> Dict[str, Any]:
        try:
            if self.config_path.exists():
                return load_live_config(self.config_path)
            return default_live_config()
        except Exception as exc:
            self._load_error = str(exc)
            return default_live_config()

    def _commit_editor(self) -> None:
        if not hasattr(self, "strategy_selector"):
            return
        name = self.strategy_selector.value
        entry = self.config["strategies"][name]
        entry["enabled"] = bool(self.enabled_checkbox.value)
        try:
            entry["capital_weight"] = float(self.weight_input.value) / 100.0
        except (TypeError, ValueError):
            entry["capital_weight"] = 0.0
        spec = SPEC_BY_NAME[name]
        if spec.structured == "component_weights":
            entry["params"] = {
                "component_weights": {
                    component: float(widget.value) for component, widget in self._component_widgets.items()
                }
            }
        else:
            params: Dict[str, Any] = {}
            for param in spec.params:
                widget = self._param_widgets.get(param.name)
                if widget is None:
                    continue
                params[param.name] = widget.value
            entry["params"] = params
        overlay = entry.get("regime_overlay") or {}
        if hasattr(self, "regime_enabled"):
            try:
                benchmark = str(self.regime_benchmark.value or "SPY").strip().upper()
                n_states = int(self.regime_n_states.value)
                train_window = int(self.regime_train_window.value)
                test_window = int(self.regime_test_window.value)
                smooth_window = int(self.regime_smooth_window.value)
                mults = {state: float(w.value) for state, w in self._regime_mult_widgets.items()}
            except (TypeError, ValueError):
                benchmark = str(overlay.get("benchmark", "SPY"))
                n_states = int(overlay.get("n_states", 3))
                train_window = int(overlay.get("train_window", 504))
                test_window = int(overlay.get("test_window", 21))
                smooth_window = int(overlay.get("smooth_window", 1))
                mults = dict(overlay.get("multipliers", {}))
            entry["regime_overlay"] = {
                "enabled": bool(self.regime_enabled.value),
                "method": "hmm",
                "benchmark": benchmark,
                "n_states": n_states,
                "train_window": train_window,
                "test_window": test_window,
                "smooth_window": smooth_window,
                "sort_by": "volatility",
                "multipliers": mults,
            }
        self._dirty = True

    # ------------------------------------------------------------------
    #  UI construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        self.style_html = widgets.HTML(_LIVE_STYLE)
        self.header_html = widgets.HTML(self._hero_html())
        self.summary_html = widgets.HTML("")
        self.table_html = widgets.HTML("")
        self.status_html = widgets.HTML("")

        self.strategy_selector = widgets.Dropdown(
            options=[(spec.display, spec.internal) for spec in STRATEGY_SPECS],
            value=self._editing,
            description="",
            layout=widgets.Layout(width="100%"),
        )
        self.strategy_selector.observe(self._on_strategy_change, names="value")
        self.enabled_checkbox = widgets.Checkbox(
            value=True, description="Enabled in live fund",
            style={"description_width": "160px"}, layout=widgets.Layout(width="300px"),
        )
        self.weight_input = widgets.FloatText(
            value=12.5, step=0.5, description="Capital weight (%)",
            style={"description_width": "160px"}, layout=widgets.Layout(width="300px"),
        )
        self.enabled_checkbox.observe(self._on_editor_change, names="value")
        self.weight_input.observe(self._on_editor_change, names="value")
        self.editor_header = widgets.HTML("")
        self.editor_box = widgets.VBox([], layout=widgets.Layout(width="100%"))

        self.regime_enabled = widgets.Checkbox(
            value=False, description="Enable HMM regime overlay",
            style={"description_width": "190px"}, layout=widgets.Layout(width="340px"),
        )
        self.regime_benchmark = widgets.Text(
            value="SPY", description="Benchmark", style={"description_width": "190px"},
            layout=widgets.Layout(width="260px"),
        )
        self.regime_n_states = widgets.Dropdown(
            options=[2, 3, 4, 5], value=3, description="States",
            style={"description_width": "190px"}, layout=widgets.Layout(width="220px"),
        )
        self.regime_train_window = widgets.IntText(
            value=504, description="Train window (sessions)", style={"description_width": "190px"},
            layout=widgets.Layout(width="260px"),
        )
        self.regime_test_window = widgets.IntText(
            value=21, description="Refit every (sessions)", style={"description_width": "190px"},
            layout=widgets.Layout(width="260px"),
        )
        self.regime_smooth_window = widgets.IntText(
            value=1, description="Smoothing window", style={"description_width": "190px"},
            layout=widgets.Layout(width="260px"),
        )
        self.regime_mult_box = widgets.VBox([], layout=widgets.Layout(width="100%"))
        self.regime_info = widgets.HTML(
            '<div class="hf-live-help">States are always ordered by return volatility after every HMM fit: '
            'State 0 = lowest volatility, State N = highest volatility. The multiplier scales this '
            'strategy\'s target weight for the next trading session; the rest stays in cash.</div>'
        )
        for w in (self.regime_enabled, self.regime_benchmark, self.regime_n_states,
                  self.regime_train_window, self.regime_test_window, self.regime_smooth_window):
            w.observe(self._on_editor_change, names="value")
        self.regime_n_states.observe(self._on_regime_states_change, names="value")

        self.save_btn = widgets.Button(description="Save live config", button_style="primary",
                                       icon="save", layout=widgets.Layout(width="170px"))
        self.reload_btn = widgets.Button(description="Reload from disk", icon="refresh",
                                         layout=widgets.Layout(width="160px"))
        self.reset_btn = widgets.Button(description="Reset defaults", icon="undo",
                                        layout=widgets.Layout(width="150px"))
        self.save_btn.on_click(self._on_save)
        self.reload_btn.on_click(self._on_reload)
        self.reset_btn.on_click(self._on_reset)

        regime_card = widgets.VBox([
            widgets.HTML('<div class="hf-live-card-title">HMM regime overlay</div>'),
            self.regime_enabled,
            self.regime_info,
            widgets.HBox([self.regime_benchmark, self.regime_n_states]),
            widgets.HBox([self.regime_train_window, self.regime_test_window]),
            self.regime_smooth_window,
            widgets.HTML('<div class="hf-live-help" style="margin-top:6px;">State multipliers (State 0 = lowest volatility)</div>'),
            self.regime_mult_box,
        ], layout=widgets.Layout(width="100%"))
        regime_card.add_class("hf-live-card")

        editor_card = widgets.VBox([
            widgets.HTML('<div class="hf-live-card-title">Strategy editor</div>'),
            self.strategy_selector,
            self.editor_header,
            widgets.HBox([self.enabled_checkbox, self.weight_input]),
            self.editor_box,
            widgets.HBox([self.save_btn, self.reload_btn, self.reset_btn]),
            self.status_html,
        ])
        editor_card.add_class("hf-live-card")

        portfolio_box = widgets.VBox([
            self.summary_html,
            self.table_html,
            editor_card,
            regime_card,
        ], layout=widgets.Layout(width="100%"))

        # Backtest sub-tab
        self.bt_tickers = widgets.Textarea(
            value=DEFAULT_MULTI_UNIVERSE_TEXT,
            description="Tickers:",
            style={"description_width": "130px"},
            layout=widgets.Layout(width="100%", height="74px"),
        )
        self.bt_start = widgets.DatePicker(value=(datetime.now() - timedelta(days=5 * 365)).date(),
                                           description="Start:", style={"description_width": "130px"})
        self.bt_end = widgets.DatePicker(value=datetime.now().date(), description="End:",
                                         style={"description_width": "130px"})
        self.bt_capital = widgets.FloatText(value=1_000_000, description="Capital ($):",
                                            style={"description_width": "130px"})
        self.bt_benchmark = widgets.Text(value="SPY", description="Benchmark:",
                                         style={"description_width": "130px"})
        self.bt_run_btn = widgets.Button(description="Backtest live selection", button_style="primary",
                                         icon="play", layout=widgets.Layout(width="220px"))
        self.bt_run_btn.on_click(self._on_backtest)
        self.bt_status = widgets.HTML("")
        self.bt_output = widgets.Output(layout=widgets.Layout(width="100%", min_height="100px"))

        backtest_card = widgets.VBox([
            widgets.HTML('<div class="hf-live-card-title">Backtest the current live selection</div>'),
            widgets.HTML('<div class="hf-live-muted">Daily-bar research backtest using the parameters currently shown in the Portfolio tab. '
                         'Composite Alpha and Long-Short use the same component weights as the live config.</div>'),
            self.bt_tickers,
            widgets.HBox([self.bt_start, self.bt_end]),
            widgets.HBox([self.bt_capital, self.bt_benchmark]),
            widgets.HBox([self.bt_run_btn, self.bt_status]),
            self.bt_output,
        ])
        backtest_card.add_class("hf-live-card")
        self.backtest_box = widgets.VBox([backtest_card], layout=widgets.Layout(width="100%"))

        self.sub_tabs = ChromeTabs([
            ("Portfolio", portfolio_box),
            ("Backtest", self.backtest_box),
        ])
        self.widget = widgets.VBox([self.style_html, self.header_html, self.sub_tabs.widget],
                                   layout=widgets.Layout(width="100%"))
        self.widget.add_class("hf-live-panel")
        self._load_editor_for(self._editing)
        self._refresh_summary()
        if self._load_error:
            self._set_status(f"Config file could not be loaded; defaults shown in memory. {self._load_error}", "warn")

    def _hero_html(self) -> str:
        return """
        <div class="hf-live-hero">
          <div class="hf-live-kicker">Alpaca paper · delayed SIP 1-minute data</div>
          <div class="hf-live-title">Live Paper Fund</div>
          <div class="hf-live-sub">Choose the strategies, set their parameters, save the live configuration, and research the exact selection.</div>
          <div style="margin-top:10px;"><span class="hf-live-pill">PAPER ONLY</span><span class="hf-live-pill">FREE DATA</span><span class="hf-live-pill">8 STRATEGIES</span></div>
        </div>
        """

    def _set_status(self, message: str, level: str = "info") -> None:
        cls = {
            "ok": "hf-live-badge-on",
            "warn": "hf-live-badge-warn",
            "error": "hf-live-badge-warn",
        }.get(level, "hf-live-badge-info")
        self.status_html.value = (
            f'<div style="margin-top:8px;"><span class="hf-live-badge {cls}">{html.escape(message)}</span></div>'
        )

    # ------------------------------------------------------------------
    #  Editor
    # ------------------------------------------------------------------
    def _make_param_widget(self, param) -> widgets.Widget:
        if param.dtype == "int":
            w = widgets.IntText(value=int(param.default), description=param.label, step=int(param.step or 1),
                                style={"description_width": "170px"}, layout=widgets.Layout(width="310px"))
        elif param.dtype == "float":
            w = widgets.FloatText(value=float(param.default), description=param.label, step=float(param.step or 0.01),
                                  style={"description_width": "170px"}, layout=widgets.Layout(width="310px"))
        elif param.dtype == "bool":
            w = widgets.Checkbox(value=bool(param.default), description=param.label,
                                 style={"description_width": "170px"}, layout=widgets.Layout(width="310px"))
        else:
            w = widgets.Dropdown(options=list(param.options or []), value=str(param.default), description=param.label,
                                 style={"description_width": "170px"}, layout=widgets.Layout(width="310px"))
        return w

    def _rebuild_regime_multipliers(self, n_states: int, values: Optional[Dict[str, Any]] = None) -> None:
        values = dict(values or {})
        self._regime_mult_widgets = {}
        children = []
        for i in range(int(n_states)):
            state = f"State {i}"
            try:
                initial = float(values.get(state, 1.0))
            except (TypeError, ValueError):
                initial = 1.0
            w = widgets.FloatText(
                value=initial, step=0.1, description=state,
                style={"description_width": "90px"}, layout=widgets.Layout(width="220px"),
            )
            w.observe(self._on_editor_change, names="value")
            self._regime_mult_widgets[state] = w
            children.append(w)
        self.regime_mult_box.children = (widgets.GridBox(
            children, layout=widgets.Layout(grid_template_columns="repeat(3, minmax(220px, 1fr))", grid_gap="8px 14px", width="100%")
        ),)

    def _on_regime_states_change(self, change) -> None:
        if self._loading:
            return
        values = {state: float(w.value) for state, w in self._regime_mult_widgets.items()}
        self._loading = True
        try:
            self._rebuild_regime_multipliers(int(change["new"]), values)
        finally:
            self._loading = False
        self._on_editor_change(None)

    def _load_editor_for(self, name: str) -> None:
        spec = SPEC_BY_NAME[name]
        entry = self.config["strategies"][name]
        params = entry.get("params", {})
        self._loading = True
        try:
            self.enabled_checkbox.value = bool(entry["enabled"])
            self.weight_input.value = float(entry["capital_weight"]) * 100.0
            self.editor_header.value = (
                f'<div style="margin:8px 0 4px 0;"><b class="hf-live-strong">{html.escape(spec.display)}</b> '
                f'<span class="hf-live-badge hf-live-badge-info">{html.escape(spec.category)}</span>'
                f'<div class="hf-live-muted" style="margin-top:4px;">{html.escape(spec.description)}</div></div>'
            )
            self._param_widgets = {}
            self._component_widgets = {}
            if spec.structured == "component_weights":
                weights = params.get("component_weights", DEFAULT_COMPONENT_WEIGHTS)
                children = []
                for comp in TECHNICAL_NAMES:
                    comp_spec = SPEC_BY_NAME[comp]
                    w = widgets.FloatText(
                        value=float(weights.get(comp, 1.0)), step=0.1,
                        description=comp_spec.display,
                        style={"description_width": "190px"}, layout=widgets.Layout(width="330px"),
                    )
                    w.observe(self._on_editor_change, names="value")
                    self._component_widgets[comp] = w
                    children.append(w)
                children.append(widgets.HTML(
                    '<div class="hf-live-help">Relative weights; only their proportions matter. '
                    'Component strategies use the parameters currently set for each strategy in this config.</div>'
                ))
                self.editor_box.children = (widgets.VBox(children, layout=widgets.Layout(width="100%")),)
            else:
                rows = []
                for param in spec.params:
                    w = self._make_param_widget(param)
                    w.value = params.get(param.name, param.default)
                    w.observe(self._on_editor_change, names="value")
                    self._param_widgets[param.name] = w
                    row = widgets.VBox([
                        w,
                        widgets.HTML(f'<div class="hf-live-help">{html.escape(param.help)}</div>'),
                    ]) if param.help else w
                    rows.append(row)
                self.editor_box.children = (widgets.GridBox(
                    rows, layout=widgets.Layout(grid_template_columns="repeat(2, minmax(330px, 1fr))", grid_gap="8px 18px", width="100%")
                ),)
            overlay = entry.get("regime_overlay") or {}
            self.regime_enabled.value = bool(overlay.get("enabled", False))
            self.regime_benchmark.value = str(overlay.get("benchmark", "SPY"))
            n_states = int(overlay.get("n_states", 3))
            self.regime_n_states.value = n_states
            self.regime_train_window.value = int(overlay.get("train_window", 504))
            self.regime_test_window.value = int(overlay.get("test_window", 21))
            self.regime_smooth_window.value = int(overlay.get("smooth_window", 1))
            self._rebuild_regime_multipliers(n_states, overlay.get("multipliers") or {})
        finally:
            self._loading = False

    def _on_strategy_change(self, _change) -> None:
        if self._loading:
            return
        self._commit_editor()
        self._editing = self.strategy_selector.value
        self._load_editor_for(self._editing)
        self._refresh_summary()

    def _on_editor_change(self, _change) -> None:
        if self._loading:
            return
        self._commit_editor()
        self._refresh_summary()

    # ------------------------------------------------------------------
    #  Summary / table
    # ------------------------------------------------------------------
    def _refresh_summary(self) -> None:
        entries = self.config["strategies"]
        enabled = [name for name, entry in entries.items() if entry["enabled"]]
        weight = sum(float(entries[name]["capital_weight"]) for name in enabled)
        weight_ok = weight <= 1.0 + 1e-4
        config_state = "UNSAVED" if self._dirty else ("SAVED" if self.config_path.exists() else "DEFAULTS NOT SAVED")
        badges = [
            f'<span class="hf-live-badge hf-live-badge-info">{len(enabled)} / {len(STRATEGY_SPECS)} enabled</span>',
            _weight_summary_html(self.config),
            f'<span class="hf-live-badge hf-live-badge-{"warn" if self._dirty else "on"}">{config_state}</span>',
        ]
        self.summary_html.value = (
            '<div class="hf-live-card"><div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">'
            + "".join(badges)
            + f'<span class="hf-live-muted" style="margin-left:auto;">Config: {html.escape(str(self.config_path))}</span>'
            + '</div></div>'
        )
        rows = []
        for spec in STRATEGY_SPECS:
            entry = entries[spec.internal]
            is_on = bool(entry["enabled"])
            badge = ('<span class="hf-live-badge hf-live-badge-on">LIVE</span>' if is_on
                     else '<span class="hf-live-badge hf-live-badge-off">OFF</span>')
            weight_text = f"{float(entry['capital_weight']) * 100:.2f}%"
            summary = param_summary(spec.internal, entry.get("params", {}))
            overlay = entry.get("regime_overlay") or {}
            if overlay.get("enabled"):
                mults = ", ".join(f"{k}={float(v):g}" for k, v in (overlay.get("multipliers") or {}).items())
                summary = f"HMM overlay ({mults}) · " + summary
            rows.append(
                f"<tr><td>{badge}</td><td><b>{html.escape(spec.display)}</b>"
                f"<div class='hf-live-muted'>{html.escape(spec.category)}</div></td>"
                f"<td>{weight_text}</td><td class='hf-live-muted'>{html.escape(summary)}</td></tr>"
            )
        cash = max(0.0, 1.0 - weight)
        rows.append(
            "<tr><td><span class='hf-live-badge hf-live-badge-info'>CASH</span></td>"
            "<td><b>Unallocated cash</b><div class='hf-live-muted'>Implicit cash balance</div></td>"
            f"<td>{cash * 100:.2f}%</td><td class='hf-live-muted'>Not traded</td></tr>"
        )
        self.table_html.value = (
            '<div class="hf-live-card"><div class="hf-live-card-title">Strategies in the live fund</div>'
            '<table class="hf-live-table"><thead><tr><th>Status</th><th>Strategy</th><th>Capital</th><th>Parameters</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>'
        )

    # ------------------------------------------------------------------
    #  Buttons
    # ------------------------------------------------------------------
    def _on_save(self, _button=None) -> None:
        self._commit_editor()
        clean = normalize_enabled_weights(self.config)
        errors = validate_live_config(clean)
        if errors:
            self._set_status("Cannot save: " + "; ".join(errors[:3]), "error")
            return
        try:
            save_live_config(clean, self.config_path)
        except Exception as exc:
            self._set_status(f"Save failed: {exc}", "error")
            return
        self.config = clean
        self._dirty = False
        self._editing = self.strategy_selector.value
        self._load_editor_for(self._editing)
        self._refresh_summary()
        self._set_status("Saved. The paper runner will use this configuration.", "ok")

    def _on_reload(self, _button=None) -> None:
        try:
            self.config = load_live_config(self.config_path)
            self._load_error = None
            self._dirty = False
            self._load_editor_for(self.strategy_selector.value)
            self._refresh_summary()
            self._set_status("Reloaded from disk.", "ok")
        except Exception as exc:
            self._set_status(f"Reload failed: {exc}", "error")

    def _on_reset(self, _button=None) -> None:
        self.config = default_live_config()
        self._dirty = True
        self._load_editor_for(self.strategy_selector.value)
        self._refresh_summary()
        self._set_status("Defaults loaded in this session. Click Save live config to persist them.", "warn")

    # ------------------------------------------------------------------
    #  Backtest
    # ------------------------------------------------------------------
    def _on_backtest(self, _button=None) -> None:
        self._commit_editor()
        clean = normalize_enabled_weights(self.config)
        errors = validate_live_config(clean)
        if errors:
            self.bt_status.value = f'<span class="hf-live-badge hf-live-badge-warn">Fix config: {html.escape(errors[0])}</span>'
            return
        tickers = [t.strip().upper() for t in self.bt_tickers.value.replace("\n", ",").split(",") if t.strip()]
        if not tickers:
            self.bt_status.value = '<span class="hf-live-badge hf-live-badge-warn">Enter at least one ticker.</span>'
            return
        start = self.bt_start.value
        end = self.bt_end.value
        if start is None or end is None or start >= end:
            self.bt_status.value = '<span class="hf-live-badge hf-live-badge-warn">Invalid date range.</span>'
            return
        capital = float(self.bt_capital.value)
        if capital <= 0:
            self.bt_status.value = '<span class="hf-live-badge hf-live-badge-warn">Capital must be positive.</span>'
            return

        start_s, end_s = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
        self.bt_status.value = '<span class="hf-live-badge hf-live-badge-info">Running…</span>'
        with self.bt_output:
            clear_output()
        enabled, weights, params = resolve_live_config(clean)
        overlays = resolve_regime_overlays(clean)
        data_dict, failed = {}, []
        for ticker in tickers:
            try:
                frame = DataManager.fetch_stock_data(ticker, start_s, end_s, True, False, max_return_cap=0.5)
            except Exception as exc:
                frame = None
                logger.warning("Live backtest fetch failed for %s: %s", ticker, exc)
            if frame is None or frame.empty:
                failed.append(ticker)
            else:
                data_dict[ticker] = frame
        if failed:
            with self.bt_output:
                print(f"Skipped tickers with no data: {', '.join(failed)}")
        if not data_dict:
            self.bt_status.value = '<span class="hf-live-badge hf-live-badge-warn">No data fetched.</span>'
            return
        try:
            benchmark_df = DataManager.fetch_benchmark_data(self.bt_benchmark.value.strip().upper() or "SPY",
                                                            start_s, end_s, True, False)
        except Exception:
            benchmark_df = pd.DataFrame()

        tickers_ok = list(data_dict.keys())
        close = pd.DataFrame({t: data_dict[t]["Adj Close"] for t in tickers_ok}).sort_index()
        returns = pd.DataFrame({t: data_dict[t]["Returns"] for t in tickers_ok}).sort_index()
        comp_params = {
            "component_weights": params.get("composite", {}).get("component_weights", DEFAULT_COMPONENT_WEIGHTS),
            "component_params": {name: params.get(name, {}) for name in TECHNICAL_NAMES},
        }
        try:
            comp_wide = compute_signals(close, returns, "composite", comp_params, allow_short=True)
            composite_signal = comp_wide.T.stack().rename_axis(index=["ticker", "date"])
        except Exception as exc:
            logger.warning("Composite signal failed: %s", exc)
            composite_signal = None

        bench_returns = benchmark_df.get("Returns") if isinstance(benchmark_df, pd.DataFrame) and "Returns" in benchmark_df else None
        benchmark_cache = {(self.bt_benchmark.value.strip().upper() or "SPY"): benchmark_df}
        runner = BacktestRunner()
        results: List[Dict[str, Any]] = []
        raw_by_strategy: Dict[str, pd.Series] = {}
        with self.bt_output:
            clear_output()
            display(HTML('<div class="hf-live-muted">Running selected strategies…</div>'))
        for name in enabled:
            spec = SPEC_BY_NAME[name]
            strategy_params = {k: v for k, v in params.get(name, {}).items()
                               if k not in ("component_weights", "component_params")}
            try:
                result = runner.run(
                    strategy=spec.display,
                    tickers=tickers_ok,
                    data_dict=data_dict,
                    capital=capital * weights[name],
                    params=strategy_params,
                    benchmark_data=benchmark_df if not benchmark_df.empty else None,
                    composite_signal=composite_signal if name in ("composite", "long_short") else None,
                )
                raw = result.get("raw_returns") if isinstance(result, dict) else None
                if raw is None or len(raw) == 0:
                    raise ValueError("no returns produced")
                raw = pd.Series(raw).sort_index()
                overlay = overlays.get(name)
                if overlay and overlay.get("enabled"):
                    bench_ticker = str(overlay.get("benchmark", "SPY") or "SPY").upper()
                    if bench_ticker not in benchmark_cache:
                        try:
                            benchmark_cache[bench_ticker] = DataManager.fetch_benchmark_data(
                                bench_ticker, start_s, end_s, True, False,
                            )
                        except Exception:
                            benchmark_cache[bench_ticker] = pd.DataFrame()
                    bench_df = benchmark_cache.get(bench_ticker)
                    if bench_df is None or bench_df.empty or "Returns" not in bench_df.columns:
                        raise ValueError(f"No benchmark data for HMM overlay ({bench_ticker})")
                    spec_overlay = RegimeSpec.from_overlay(overlay)
                    labels, _ = causal_hmm_walkforward(bench_df["Returns"].dropna(), spec_overlay)
                    lagged = labels.reindex(raw.index).shift(1)
                    mult_series = lagged.map(
                        lambda st: multiplier_for_state(overlay, st) if st != "Unknown" else 1.0
                    ).astype(float).fillna(1.0)
                    raw = raw * mult_series
                raw_by_strategy[name] = raw
                metrics = AnalyticsEngine.calculate_metrics(
                    raw, capital * (1 + raw).cumprod(), benchmark_returns=bench_returns,
                )
                results.append({"name": name, "display": spec.display, "weight": weights[name],
                                "metrics": metrics, "ok": True})
            except Exception as exc:
                logger.warning("Live backtest failed for %s: %s", name, exc)
                results.append({"name": name, "display": spec.display, "weight": weights[name],
                                "metrics": {}, "ok": False, "error": str(exc)})

        combined = None
        if raw_by_strategy:
            combined = sum(raw_by_strategy[name] * weights[name] for name in raw_by_strategy)
            combined = combined.sort_index()
        combined_metrics: Dict[str, Any] = {}
        if combined is not None and len(combined):
            combined_metrics = AnalyticsEngine.calculate_metrics(
                combined, capital * (1 + combined).cumprod(), benchmark_returns=bench_returns,
            )

        rows = []
        for row in results:
            m = row.get("metrics", {})
            if row["ok"]:
                rows.append(
                    f"<tr><td><b>{html.escape(row['display'])}</b></td><td>{row['weight'] * 100:.2f}%</td>"
                    f"<td>{m.get('total_return', 0):.2%}</td><td>{m.get('cagr', 0):.2%}</td>"
                    f"<td>{m.get('sharpe_ratio', 0):.2f}</td><td>{m.get('max_drawdown', 0):.2%}</td>"
                    f"<td>{m.get('annual_volatility', 0):.2%}</td></tr>"
                )
            else:
                rows.append(
                    f"<tr><td><b>{html.escape(row['display'])}</b></td><td>{row['weight'] * 100:.2f}%</td>"
                    f"<td colspan='5' class='hf-live-muted'>Failed: {html.escape(row.get('error', 'unknown'))}</td></tr>"
                )
        if combined_metrics:
            m = combined_metrics
            invested = sum(weights.get(name, 0.0) for name in raw_by_strategy)
            cash = max(0.0, 1.0 - invested)
            rows.append(
                f"<tr class='hf-live-total-row'><td><b>Live Fund (weighted)</b>"
                f"<div class='hf-live-muted'>{invested * 100:.2f}% invested · {cash * 100:.2f}% cash</div></td>"
                f"<td>{invested * 100:.2f}%</td>"
                f"<td><b>{m.get('total_return', 0):.2%}</b></td><td><b>{m.get('cagr', 0):.2%}</b></td>"
                f"<td><b>{m.get('sharpe_ratio', 0):.2f}</b></td><td><b>{m.get('max_drawdown', 0):.2%}</b></td>"
                f"<td><b>{m.get('annual_volatility', 0):.2%}</b></td></tr>"
            )
        table = (
            '<table class="hf-live-table"><thead><tr><th>Strategy</th><th>Weight</th><th>Total return</th>'
            '<th>CAGR</th><th>Sharpe</th><th>Max DD</th><th>Volatility</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>'
        )
        with self.bt_output:
            clear_output()
            display(HTML(table))
            if combined is not None and len(combined):
                try:
                    labels = {
                        name: SPEC_BY_NAME[name].display
                        for name in raw_by_strategy
                        if name in SPEC_BY_NAME
                    }
                    fig = charts.live_growth(raw_by_strategy, combined, labels=labels)
                    display(charts.render_figure(fig))
                except Exception as exc:
                    display(HTML(
                        '<div class="hf-live-card hf-live-muted">'
                        f'Chart could not be rendered: {html.escape(str(exc))}</div>'
                    ))
        ok_count = sum(1 for r in results if r["ok"])
        self.bt_status.value = f'<span class="hf-live-badge hf-live-badge-info">{ok_count}/{len(results)} strategies backtested</span>'
