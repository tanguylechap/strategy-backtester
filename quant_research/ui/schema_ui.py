from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

import ipywidgets as widgets
from IPython.display import display

from quant_research.core.schema_types import (
    ActionDef,
    GroupDef,
    ParamDef,
    SectionDef,
    VisibilityCondition,
    VisibilityRule,
)


def _parse_date(val: str):
    """Convert 'YYYY-MM-DD' to datetime.date for DatePicker."""
    from datetime import datetime
    try:
        return datetime.strptime(str(val), "%Y-%m-%d").date()
    except (ValueError, TypeError):
        return None


def build_widget(param: ParamDef, **extra) -> widgets.Widget:
    """Build an ipywidgets widget from a ParamDef, with observed value."""
    wt = param.widget_type()
    base_style = {'description_width': param.description_width}
    layout = widgets.Layout(width=param.layout_width)
    kwargs = {
        "description": param.label,
        "layout": layout,
    }

    if wt in ("Checkbox",):
        w = widgets.Checkbox(
            **kwargs, style=base_style,
            value=param.default if param.default is not None else False,
        )
    elif wt == "IntSlider":
        w = widgets.IntSlider(
            **kwargs, style=base_style,
            value=param.default if param.default is not None else 0,
            min=param.min if param.min is not None else 0,
            max=param.max if param.max is not None else 100,
            step=param.step if param.step is not None else 1,
            continuous_update=False,
        )
    elif wt == "FloatSlider":
        w = widgets.FloatSlider(
            **kwargs, style=base_style,
            value=param.default if param.default is not None else 0.0,
            min=param.min if param.min is not None else 0.0,
            max=param.max if param.max is not None else 1.0,
            step=param.step if param.step is not None else 0.01,
            continuous_update=False,
        )
    elif wt == "IntText":
        kwargs["value"] = param.default if param.default is not None else 0
        w = widgets.IntText(**kwargs, style=base_style)
    elif wt == "FloatText":
        kwargs["value"] = param.default if param.default is not None else 0.0
        w = widgets.FloatText(**kwargs, style=base_style)
    elif wt == "Dropdown":
        w = widgets.Dropdown(
            **kwargs, style=base_style,
            options=param.options or [],
            value=param.default,
        )
    elif wt == "SelectMultiple":
        w = widgets.SelectMultiple(
            **kwargs, style=base_style,
            options=param.options or [],
            value=param.default if param.default else (),
        )
    elif wt == "Textarea":
        w = widgets.Textarea(
            **kwargs,
            style={**base_style, 'height': '80px'},
            value=param.default if param.default is not None else '',
        )
    elif wt == "DatePicker":
        val = param.default
        if isinstance(val, str):
            val = _parse_date(val)
        w = widgets.DatePicker(**kwargs, style=base_style, value=val)
    else:
        w = widgets.Text(
            **kwargs, style=base_style,
            value=str(param.default) if param.default is not None else '',
        )

    for k, v in extra.items():
        if k == "continuous_update" and hasattr(w, "continuous_update"):
            w.continuous_update = v
    return w


def build_button(action: ActionDef, handler: Optional[Callable] = None) -> widgets.Button:
    """Build an ipywidgets Button from an ActionDef."""
    btn = widgets.Button(
        description=action.label,
        button_style=action.button_style or "",
        icon=action.icon or "",
        layout=widgets.Layout(width=action.layout_width),
    )
    if handler:
        btn.on_click(handler)
    return btn


def build_section(section: SectionDef) -> widgets.Widget:
    """Build a label / heading / HTML / divider from a SectionDef."""
    if section.kind == "heading":
        tag = f"h{max(1, min(6, section.level))}"
        return widgets.HTML(f"<{tag}>{section.content}</{tag}>")
    if section.kind == "info":
        return widgets.HTML(
            f'<div style="padding:6px 0;color:#666;font-size:0.9em">'
            f"{section.content}</div>"
        )
    if section.kind == "html":
        return widgets.HTML(section.content)
    if section.kind == "divider":
        return widgets.HTML("<hr>")
    return widgets.HTML()


def build_group(group: GroupDef, children: List[widgets.Widget]) -> widgets.Widget:
    """Build a container (Accordion / HBox / VBox) from a GroupDef."""
    if group.kind == "accordion":
        acc = widgets.Accordion(children=[widgets.VBox(children)])
        acc.set_title(0, group.title)
        acc.selected_index = None if group.collapsible else 0
        return acc
    if group.kind == "hbox":
        return widgets.HBox(children)
    return widgets.VBox(children)


def plugin_ui(plugin, state: Optional[Dict[str, Any]] = None) -> Dict[str, widgets.Widget]:
    """Generate a full UI dict {name: widget} from a plugin instance.

    Sets widget values from *state* if provided, then returns the dict.
    Handles VisibilityRule-based show/hide via a callback.
    """
    from .visibility import VisibilityRuleEngine

    widgets_dict: Dict[str, widgets.Widget] = {}
    param_map: Dict[str, ParamDef] = {}

    for p in plugin.params_schema:
        param_map[p.name] = p
        w = build_widget(p)
        if state and p.name in state:
            try:
                w.value = state[p.name]
            except Exception as e:
                logger.warning("Failed to set widget '%s' value from state: %s", p.name, e)
        widgets_dict[p.name] = w

    for a in plugin.actions_schema:
        def _make_action_handler(action_name: str, handler_name: str):
            def handler(btn):
                method = getattr(plugin, handler_name, None)
                if method:
                    method()
            return handler
        w = build_button(a, handler=_make_action_handler(a.name, a.handler_name))
        widgets_dict[a.name] = w

    for s in plugin.sections_schema:
        w = build_section(s)
        widgets_dict[s.content] = w

    if plugin.visibility_rules:
        engine = VisibilityRuleEngine(widgets_dict)
        engine.apply_all(plugin.visibility_rules)

    return widgets_dict
