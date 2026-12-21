"""Fixed dark theme for the Quant Research Terminal UI.

All selectors are scoped under ``.qrx-app`` so the theme never leaks into the
rest of the notebook. JupyterLab ``--jp-*`` variables are overridden inside
the scope so ChromeTabs and the Live Paper Fund panel inherit the same dark
palette regardless of the notebook's light/dark setting.
"""
from __future__ import annotations

import ipywidgets as widgets

QRX_CHART_COLORS = [
    "#60a5fa", "#34d399", "#fbbf24", "#a78bfa",
    "#22d3ee", "#fb923c", "#f472b6", "#94a3b8",
]

DARK_THEME_CSS = """
<style>
.qrx-app {
    --qrx-bg: #0b1220;
    --qrx-surface: #0f172a;
    --qrx-surface-2: #111c2f;
    --qrx-surface-3: #17243a;
    --qrx-border: #223047;
    --qrx-border-strong: #334155;
    --qrx-text: #e6edf7;
    --qrx-text-soft: #cbd5e1;
    --qrx-muted: #94a3b8;
    --qrx-accent: #60a5fa;
    --qrx-accent-strong: #3b82f6;
    --qrx-positive: #34d399;
    --qrx-warning: #fbbf24;
    --qrx-danger: #f87171;
    --qrx-radius: 16px;

    /* let nested widgets that use JupyterLab variables inherit the dark palette */
    --jp-layout-color1: #0f172a;
    --jp-layout-color2: #111c2f;
    --jp-layout-color3: #17243a;
    --jp-content-font-color1: #e6edf7;
    --jp-content-font-color2: #94a3b8;
    --jp-border-color2: #223047;
    --jp-brand-color1: #60a5fa;

    background: radial-gradient(circle at 8% 0%, #14213a 0%, #0b1220 42%);
    color: var(--qrx-text);
    border: 1px solid var(--qrx-border);
    border-radius: 20px;
    padding: 18px;
    margin: 0 0 16px 0;
}
.qrx-app, .qrx-app * { box-sizing: border-box; }
.qrx-app .widget-html-content { color: inherit; }
.qrx-app h1, .qrx-app h2, .qrx-app h3, .qrx-app h4 { color: var(--qrx-text); }
.qrx-app hr { border: none; border-top: 1px solid var(--qrx-border); margin: 10px 0; }

.qrx-app .qrx-header {
    display: flex; align-items: center; justify-content: space-between; gap: 16px;
    padding: 6px 2px 16px 2px;
}
.qrx-app .qrx-brand-kicker { font-size: 11px; letter-spacing: 0.16em; text-transform: uppercase; color: var(--qrx-accent); font-weight: 700; }
.qrx-app .qrx-brand-title { font-size: 23px; line-height: 1.15; font-weight: 700; color: #f8fafc; margin: 3px 0 2px 0; }
.qrx-app .qrx-brand-sub { font-size: 13px; color: var(--qrx-muted); margin: 0; }
.qrx-app .qrx-header-badges { display: flex; flex-wrap: wrap; gap: 8px; justify-content: flex-end; }

.qrx-app .qrx-pill {
    display: inline-flex; align-items: center; padding: 4px 10px; border-radius: 999px;
    border: 1px solid var(--qrx-border-strong); background: var(--qrx-surface-2);
    color: var(--qrx-text-soft); font-size: 11px; font-weight: 600; letter-spacing: 0.02em;
}
.qrx-app .qrx-pill-accent { border-color: rgba(96,165,250,0.4); color: #bfdbfe; background: rgba(37,99,235,0.16); }
.qrx-app .qrx-pill-positive { border-color: rgba(52,211,153,0.35); color: #a7f3d0; background: rgba(5,150,105,0.15); }
.qrx-app .qrx-pill-warning { border-color: rgba(251,191,36,0.35); color: #fde68a; background: rgba(180,83,9,0.16); }
.qrx-app .qrx-pill-danger { border-color: rgba(248,113,113,0.35); color: #fecaca; background: rgba(185,28,28,0.16); }

.qrx-app .qrx-card {
    background: var(--qrx-surface); border: 1px solid var(--qrx-border);
    border-radius: var(--qrx-radius); padding: 16px; margin-bottom: 12px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.16);
}
.qrx-app .qrx-card-title { font-size: 11px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--qrx-muted); font-weight: 700; margin: 0 0 10px 0; }
.qrx-app .qrx-card-sub { font-size: 12px; color: var(--qrx-muted); margin: -6px 0 10px 0; }
.qrx-app .qrx-section-title { font-size: 12px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--qrx-muted); font-weight: 700; margin: 0 0 8px 0; }
.qrx-app .qrx-muted { color: var(--qrx-muted); }
.qrx-app .qrx-soft { color: var(--qrx-text-soft); }
.qrx-app .qrx-help { color: var(--qrx-muted); font-size: 12px; line-height: 1.45; }
.qrx-app .qrx-label { color: var(--qrx-text-soft); font-size: 12px; font-weight: 600; margin-bottom: 2px; }

.qrx-app .qrx-kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-bottom: 14px;
}
.qrx-app .qrx-kpi {
    background: linear-gradient(160deg, #111c2f 0%, #0f172a 100%);
    border: 1px solid var(--qrx-border); border-radius: 14px; padding: 13px 14px 12px 14px;
    min-height: 88px;
}
.qrx-app .qrx-kpi-label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--qrx-muted); font-weight: 700; }
.qrx-app .qrx-kpi-value { font-size: 22px; font-weight: 700; color: var(--qrx-text); margin-top: 6px; line-height: 1.1; }
.qrx-app .qrx-kpi-value.positive { color: var(--qrx-positive); }
.qrx-app .qrx-kpi-value.negative { color: var(--qrx-danger); }
.qrx-app .qrx-kpi-value.accent { color: var(--qrx-accent); }
.qrx-app .qrx-kpi-value.warning { color: var(--qrx-warning); }
.qrx-app .qrx-kpi-sub { font-size: 11px; color: var(--qrx-muted); margin-top: 5px; }

.qrx-app .qrx-table { width: 100%; border-collapse: separate; border-spacing: 0; font-size: 12.5px; color: var(--qrx-text); }
.qrx-app .qrx-table th { text-align: left; padding: 9px 10px; color: var(--qrx-muted); font-weight: 700; border-bottom: 1px solid var(--qrx-border-strong); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; }
.qrx-app .qrx-table td { padding: 9px 10px; border-bottom: 1px solid var(--qrx-border); color: var(--qrx-text-soft); }
.qrx-app .qrx-table tr:last-child td { border-bottom: none; }
.qrx-app .qrx-table td.num, .qrx-app .qrx-table th.num { text-align: right; }

.qrx-app .qrx-ticker-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; }
.qrx-app .qrx-ticker-chip { display: inline-block; padding: 3px 8px; border-radius: 7px; background: var(--qrx-surface-2); border: 1px solid var(--qrx-border-strong); color: var(--qrx-text-soft); font-size: 11px; font-weight: 600; }
.qrx-app .qrx-empty { border: 1px dashed var(--qrx-border-strong); border-radius: 14px; padding: 26px; text-align: center; color: var(--qrx-muted); background: rgba(15,23,42,0.5); }
.qrx-app .qrx-empty-title { color: var(--qrx-text-soft); font-weight: 700; margin-bottom: 4px; }

.qrx-app .widget-label, .qrx-app label { color: var(--qrx-text-soft) !important; }
.qrx-app input:not([type="checkbox"]):not([type="radio"]), .qrx-app textarea, .qrx-app select {
    color: #f1f5f9 !important; background-color: #0b1424 !important;
    border: 1px solid var(--qrx-border-strong) !important; border-radius: 8px !important;
    caret-color: #93c5fd;
}
.qrx-app input:focus, .qrx-app textarea:focus, .qrx-app select:focus { outline: 2px solid rgba(96,165,250,0.55) !important; outline-offset: 1px; }
.qrx-app .jupyter-button {
    border-radius: 9px !important; border: 1px solid var(--qrx-border-strong) !important;
    background: var(--qrx-surface-2) !important; color: var(--qrx-text) !important;
    font-weight: 600 !important; box-shadow: none !important;
}
.qrx-app .jupyter-button:hover { background: var(--qrx-surface-3) !important; color: #ffffff !important; }
.qrx-app .jupyter-button.mod-primary { background: linear-gradient(135deg, #2563eb, #3b82f6) !important; color: #ffffff !important; border-color: transparent !important; }
.qrx-app .jupyter-button.mod-success { background: #047857 !important; color: #ecfdf5 !important; border-color: transparent !important; }
.qrx-app .jupyter-button.mod-info { background: #1d4ed8 !important; color: #eff6ff !important; border-color: transparent !important; }
.qrx-app .jupyter-button.mod-warning { background: #92400e !important; color: #fffbeb !important; border-color: transparent !important; }
.qrx-app .jupyter-button.mod-danger { background: #991b1b !important; color: #fef2f2 !important; border-color: transparent !important; }
.qrx-app .jupyter-button:disabled { opacity: 0.48 !important; }
.qrx-app .widget-checkbox input { accent-color: #3b82f6; }

.qrx-app .jp-OutputArea-output, .qrx-app .output_area, .qrx-app .output_subarea {
    color: var(--qrx-text) !important; background: transparent !important;
}
.qrx-app .widget-output { background: transparent; }
.qrx-app .qrx-log-wrap { max-height: 260px; overflow: auto; border-top: 1px solid var(--qrx-border); margin-top: 8px; padding-top: 8px; }

/* Scoped overrides for the already-built Live Paper Fund surface */
.qrx-app .hf-live-panel { color: var(--qrx-text); }
.qrx-app .hf-live-card { box-shadow: 0 8px 24px rgba(0,0,0,0.16); }
.qrx-app .hf-live-panel input:not([type="checkbox"]):not([type="radio"]),
.qrx-app .hf-live-panel textarea, .qrx-app .hf-live-panel select {
    background-color: #0b1424 !important; color: #f1f5f9 !important; border-color: var(--qrx-border-strong) !important;
}
.qrx-app .hf-live-panel .hf-live-card .jupyter-button { background: var(--qrx-surface-2) !important; color: var(--qrx-text) !important; border-color: var(--qrx-border-strong) !important; }
.qrx-app .hf-live-panel .hf-live-card .jupyter-button.mod-primary { background: linear-gradient(135deg,#2563eb,#3b82f6) !important; color: #ffffff !important; border-color: transparent !important; }

/* Accordion / tab surfaces inside the dark app */
.qrx-app .lm-Accordion-header, .qrx-app .p-Accordion-header {
    background: var(--qrx-surface-2) !important; color: var(--qrx-text) !important;
    border: 1px solid var(--qrx-border) !important; border-radius: 10px !important;
    font-weight: 600 !important;
}
.qrx-app .lm-Accordion-content, .qrx-app .p-Accordion-content {
    background: transparent !important; color: var(--qrx-text) !important;
    border: none !important;
}
.qrx-app .widget-accordion .p-Accordion-child, .qrx-app .widget-accordion .lm-Accordion-child { border: none !important; }
.qrx-app .qrx-sidebar { min-width: 400px; }
.qrx-app .qrx-workspace { min-width: 0; }
.qrx-app .qrx-divider { height: 1px; background: var(--qrx-border); margin: 10px 0; }
@media (max-width: 1100px) {
    .qrx-app .qrx-main-grid { grid-template-columns: 1fr !important; }
    .qrx-app .qrx-sidebar { min-width: 0; }
}
</style>
"""


def theme_html() -> widgets.HTML:
    """Return the scoped fixed-dark theme as an ipywidgets HTML block."""
    return widgets.HTML(DARK_THEME_CSS)
