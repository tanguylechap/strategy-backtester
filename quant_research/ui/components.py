"""Reusable dark-theme UI components for the Quant Research Terminal."""
from __future__ import annotations

import html
from typing import Iterable, Optional

import ipywidgets as widgets


def esc(value) -> str:
    return html.escape(str(value))


def pill(text: str, tone: str = "neutral") -> str:
    tones = {
        "accent": "qrx-pill qrx-pill-accent",
        "positive": "qrx-pill qrx-pill-positive",
        "warning": "qrx-pill qrx-pill-warning",
        "danger": "qrx-pill qrx-pill-danger",
        "neutral": "qrx-pill",
    }
    return f'<span class="{tones.get(tone, tones["neutral"])}">{esc(text)}</span>'


def card(children: Iterable[widgets.Widget], *, title: Optional[str] = None,
         subtitle: Optional[str] = None, extra_class: str = "") -> widgets.VBox:
    items = []
    if title:
        items.append(widgets.HTML(f'<div class="qrx-card-title">{esc(title)}</div>'))
    if subtitle:
        items.append(widgets.HTML(f'<div class="qrx-card-sub">{esc(subtitle)}</div>'))
    items.extend(list(children))
    box = widgets.VBox(items, layout=widgets.Layout(width="100%"))
    box.add_class("qrx-card")
    if extra_class:
        box.add_class(extra_class)
    return box


def section_header(title: str, hint: str = "") -> widgets.HTML:
    hint_html = f'<div class="qrx-help" style="margin-top:4px;">{esc(hint)}</div>' if hint else ""
    return widgets.HTML(
        f'<div style="margin:2px 0 8px 0;"><div class="qrx-section-title">{esc(title)}</div>{hint_html}</div>'
    )


def info_box(text: str, tone: str = "neutral") -> widgets.HTML:
    colors = {
        "neutral": ("rgba(148,163,184,0.10)", "var(--qrx-border-strong)"),
        "accent": ("rgba(37,99,235,0.14)", "rgba(96,165,250,0.35)"),
        "warning": ("rgba(180,83,9,0.16)", "rgba(251,191,36,0.35)"),
    }
    bg, border = colors.get(tone, colors["neutral"])
    return widgets.HTML(
        f'<div style="background:{bg};border:1px solid {border};border-radius:10px;'
        f'padding:9px 11px;color:var(--qrx-text-soft);font-size:12px;line-height:1.45;">{text}</div>'
    )


def ticker_chips_html(tickers: Iterable[str], max_show: int = 30) -> str:
    tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    shown = tickers[:max_show]
    chips = "".join(f'<span class="qrx-ticker-chip">{esc(t)}</span>' for t in shown)
    more = len(tickers) - len(shown)
    if more > 0:
        chips += f'<span class="qrx-ticker-chip">+{more} more</span>'
    return f'<div class="qrx-ticker-chips">{chips}</div>' if chips else ""


def empty_state(title: str, text: str) -> widgets.HTML:
    return widgets.HTML(
        f'<div class="qrx-empty"><div class="qrx-empty-title">{esc(title)}</div>'
        f'<div>{esc(text)}</div></div>'
    )


def kpi_grid(items: list[dict]) -> str:
    """Build a KPI card grid HTML from dicts: label, value, tone, sub."""
    cards = []
    for item in items:
        tone = item.get("tone", "")
        tone_class = f" {tone}" if tone in {"positive", "negative", "accent", "warning"} else ""
        sub = f'<div class="qrx-kpi-sub">{esc(item["sub"])}</div>' if item.get("sub") else ""
        cards.append(
            '<div class="qrx-kpi">'
            f'<div class="qrx-kpi-label">{esc(item.get("label", ""))}</div>'
            f'<div class="qrx-kpi-value{tone_class}">{esc(item.get("value", "—"))}</div>'
            f'{sub}</div>'
        )
    return f'<div class="qrx-kpi-grid">{"".join(cards)}</div>'


def html_table(headers: list[str], rows: list[list[str]], *, numeric_cols: Iterable[int] = ()) -> str:
    numeric = set(numeric_cols)
    head_cells = "".join(
        f'<th class="num">{esc(h)}</th>' if i in numeric else f'<th>{esc(h)}</th>'
        for i, h in enumerate(headers)
    )
    body_rows = []
    for row in rows:
        cells = "".join(
            f'<td class="num">{cell}</td>' if i in numeric else f'<td>{cell}</td>'
            for i, cell in enumerate(row)
        )
        body_rows.append(f"<tr>{cells}</tr>")
    return (f'<table class="qrx-table"><thead><tr>{head_cells}</tr></thead>'
            f'<tbody>{"".join(body_rows)}</tbody></table>')
