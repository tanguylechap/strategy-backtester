"""Chrome-style ipywidgets tab strip with reorder controls.

The tab content uses ipywidgets.Stack. Tabs can be selected by click and moved
left/right with the small arrow controls, so any tab can be placed in front of
or behind another without relying on frontend-specific drag extensions.
"""
from __future__ import annotations

from typing import Iterable, List, Tuple

import ipywidgets as widgets

_STYLE = """
<style>
.hf-chrome-wrap {
    --hf-chrome-surface: var(--qrx-surface, #0f172a);
    --hf-chrome-surface-2: var(--qrx-surface-2, #111c2f);
    --hf-chrome-surface-3: var(--qrx-surface-3, #17243a);
    --hf-chrome-text: var(--qrx-text, #e6edf7);
    --hf-chrome-muted: var(--qrx-muted, #94a3b8);
    --hf-chrome-border: var(--qrx-border, #223047);
    --hf-chrome-accent: var(--qrx-accent, #60a5fa);
    background: var(--hf-chrome-surface-2);
    border: 1px solid var(--hf-chrome-border);
    border-radius: 14px;
    padding: 10px 12px 12px 12px;
    color: var(--hf-chrome-text);
}
.hf-chrome-bar {
    display: flex;
    align-items: flex-end;
    gap: 4px;
    background: var(--hf-chrome-surface-3);
    border-radius: 12px 12px 0 0;
    padding: 8px 10px 0 10px;
    margin: -10px -12px 0 -12px;
    min-height: 42px;
}
.hf-chrome-tab.jupyter-button {
    border: 1px solid var(--hf-chrome-border) !important;
    border-bottom: none !important;
    border-radius: 10px 10px 0 0 !important;
    background: var(--hf-chrome-surface-2) !important;
    color: var(--hf-chrome-text) !important;
    font-weight: 600 !important;
    font-size: 13px !important;
    padding: 8px 16px !important;
    height: 36px !important;
    box-shadow: none !important;
    transition: background 0.15s ease, color 0.15s ease;
}
.hf-chrome-tab.jupyter-button:hover {
    background: var(--hf-chrome-surface) !important;
    color: var(--hf-chrome-accent) !important;
}
.hf-chrome-tab-active.jupyter-button {
    background: var(--hf-chrome-surface) !important;
    color: var(--hf-chrome-accent) !important;
    border-color: var(--hf-chrome-border) !important;
    box-shadow: 0 -2px 7px rgba(15, 23, 42, 0.08) !important;
}
.hf-chrome-arrow.jupyter-button {
    border: none !important;
    border-radius: 7px !important;
    background: transparent !important;
    color: var(--hf-chrome-muted) !important;
    min-width: 26px !important;
    width: 26px !important;
    height: 28px !important;
    padding: 0 !important;
    margin-bottom: 3px !important;
    box-shadow: none !important;
}
.hf-chrome-arrow.jupyter-button:hover {
    background: var(--hf-chrome-surface-2) !important;
    color: var(--hf-chrome-accent) !important;
}
.hf-chrome-controls {
    display: flex;
    align-items: center;
    gap: 2px;
    margin-left: auto;
    padding-bottom: 3px;
}
.hf-chrome-spacer { flex: 1; }
.hf-chrome-content {
    background: var(--hf-chrome-surface);
    color: var(--hf-chrome-text);
    border: 1px solid var(--hf-chrome-border);
    border-top: none;
    border-radius: 0 0 12px 12px;
    padding: 12px;
}
</style>
"""

class ChromeTabs:
    """A small Chrome-like tab container with reorder arrows.

    Parameters
    ----------
    items : sequence of (title, widget)
        Tabs in initial order.
    """

    def __init__(self, items: Iterable[Tuple[str, widgets.Widget]], *, initial: int = 0):
        self.items: List[Tuple[str, widgets.Widget]] = [(str(title), widget) for title, widget in items]
        if not self.items:
            raise ValueError("ChromeTabs requires at least one tab")
        self._style = widgets.HTML(_STYLE)
        self._tab_buttons: List[widgets.Button] = []
        self._left = widgets.Button(description="‹", tooltip="Move active tab left",
                                    layout=widgets.Layout(width="26px"), button_style="")
        self._right = widgets.Button(description="›", tooltip="Move active tab right",
                                     layout=widgets.Layout(width="26px"), button_style="")
        self._left.add_class("hf-chrome-arrow")
        self._right.add_class("hf-chrome-arrow")
        self._left.on_click(lambda _b: self.move_active(-1))
        self._right.on_click(lambda _b: self.move_active(1))
        self._bar = widgets.HBox(layout=widgets.Layout(align_items="flex-end"))
        self._bar.add_class("hf-chrome-bar")
        controls = widgets.HBox([self._left, self._right], layout=widgets.Layout(width="auto"))
        controls.add_class("hf-chrome-controls")
        self.stack = widgets.Stack(children=[widget for _, widget in self.items],
                                   selected_index=max(0, min(initial, len(self.items) - 1)))
        self.stack.add_class("hf-chrome-content")
        self._wrap = widgets.VBox([self._style, self._bar, self.stack])
        self._wrap.add_class("hf-chrome-wrap")
        self.stack.observe(self._on_selected, names="selected_index")
        self._render_bar()

    @property
    def widget(self) -> widgets.Widget:
        return self._wrap

    @property
    def selected_index(self) -> int:
        return int(self.stack.selected_index or 0)

    @property
    def titles(self) -> List[str]:
        return [title for title, _ in self.items]

    def _render_bar(self) -> None:
        children: List[widgets.Widget] = []
        for idx, (title, _) in enumerate(self.items):
            button = widgets.Button(description=title, tooltip=f"Open {title}")
            button.add_class("hf-chrome-tab")
            if idx == self.selected_index:
                button.add_class("hf-chrome-tab-active")
            button.on_click(lambda _b, i=idx: self.select(i))
            self._tab_buttons.append(button)
            children.append(button)
        spacer = widgets.Box(layout=widgets.Layout(flex="1 1 auto"))
        spacer.add_class("hf-chrome-spacer")
        controls = widgets.HBox([self._left, self._right], layout=widgets.Layout(width="auto"))
        controls.add_class("hf-chrome-controls")
        children.extend([spacer, controls])
        self._bar.children = children

    def _on_selected(self, change) -> None:
        self._render_bar()

    def select(self, index: int) -> None:
        if 0 <= index < len(self.items):
            if self.stack.selected_index != index:
                self.stack.selected_index = index
            else:
                self._render_bar()

    def move_active(self, delta: int) -> None:
        i = self.selected_index
        j = i + delta
        if j < 0 or j >= len(self.items):
            return
        self.items[i], self.items[j] = self.items[j], self.items[i]
        self.stack.children = [widget for _, widget in self.items]
        self.stack.selected_index = j
        self._render_bar()
