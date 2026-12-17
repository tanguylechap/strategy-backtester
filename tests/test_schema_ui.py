"""Tests for ParamDef, build_widget, and schema serialization."""

import pytest

from quant_research.core.schema_types import (
    ParamDef, WidgetType,
    VisibilityCondition, VisibilityRule,
    ActionDef, SectionDef, GroupDef,
)
from quant_research.ui.schema_ui import build_widget, build_button, build_section, build_group, plugin_ui


class TestParamDef:
    def test_creation_defaults(self):
        p = ParamDef(name="test", dtype=int, default=5)
        assert p.name == "test"
        assert p.dtype is int
        assert p.default == 5
        assert p.min is None
        assert p.max is None
        assert p.step is None
        assert p.options is None
        assert p.multiline is False
        assert p.label == "test"  # __post_init__ defaults to name
        assert p.description == ""
        assert p.layout_width == "350px"
        assert p.description_width == "130px"
        assert p.visible_if is None

    def test_explicit_label(self):
        p = ParamDef(name="x", label="My Label", dtype=int)
        assert p.label == "My Label"

    def test_widget_type_int_slider(self):
        p = ParamDef(name="x", dtype=int, default=50, min=0, max=100)
        assert p.widget_type() == "IntSlider"

    def test_widget_type_int_text(self):
        p = ParamDef(name="x", dtype=int, default=5)
        assert p.widget_type() == "IntText"

    def test_widget_type_float_slider(self):
        p = ParamDef(name="y", dtype=float, default=0.5, min=0.0, max=1.0)
        assert p.widget_type() == "FloatSlider"

    def test_widget_type_float_text(self):
        p = ParamDef(name="y", dtype=float, default=0.5)
        assert p.widget_type() == "FloatText"

    def test_widget_type_checkbox(self):
        p = ParamDef(name="flag", dtype=bool, default=False)
        assert p.widget_type() == "Checkbox"

    def test_widget_type_text(self):
        p = ParamDef(name="msg", dtype=str, default="hello")
        assert p.widget_type() == "Text"

    def test_widget_type_textarea(self):
        p = ParamDef(name="msg", dtype=str, default="hello", multiline=True)
        assert p.widget_type() == "Textarea"

    def test_widget_type_dropdown(self):
        p = ParamDef(name="mode", dtype=str, default="a", options=["a", "b"])
        assert p.widget_type() == "Dropdown"

    def test_widget_type_int_dropdown(self):
        p = ParamDef(name="n", dtype=int, default=1, options=[1, 2, 3])
        assert p.widget_type() == "Dropdown"

    def test_widget_type_select_multiple(self):
        p = ParamDef(name="items", dtype=list, default=["a"])
        assert p.widget_type() == "SelectMultiple"

    def test_widget_type_fallback(self):
        p = ParamDef(name="x", dtype=type(None), default=None)
        assert p.widget_type() == "Text"


class TestParamDefSerialization:
    def test_to_dict_round_trip(self):
        p = ParamDef(name="test", dtype=int, default=42, min=0, max=100,
                     label="Test", description="A test param")
        d = p.to_dict()
        assert d["name"] == "test"
        assert d["dtype"] == "int"
        assert d["default"] == 42
        assert d["min"] == 0

    def test_from_dict_round_trip(self):
        original = ParamDef(name="x", dtype=float, default=1.5, min=0.0, max=10.0)
        d = original.to_dict()
        restored = ParamDef.from_dict(d)
        assert restored.name == original.name
        assert restored.dtype is float
        assert restored.default == original.default
        assert restored.min == original.min
        assert restored.max == original.max

    def test_to_dict_omits_defaults(self):
        p = ParamDef(name="simple", dtype=str, default="hello")
        d = p.to_dict()
        assert "min" not in d
        assert "max" not in d
        assert "step" not in d
        assert "options" not in d

    def test_to_yaml_round_trip(self):
        p = ParamDef(name="y", dtype=int, default=7, min=1, max=99)
        y = p.to_yaml()
        assert "y" in y
        restored = ParamDef.from_yaml(y)
        assert restored.name == "y"
        assert restored.dtype is int
        assert restored.default == 7

    def test_from_dict_handles_all_dtypes(self):
        from quant_research.core.schema_types import DTYPE_MAP
        for type_name, py_type in DTYPE_MAP.items():
            d = {"name": "t", "dtype": type_name, "default": None}
            p = ParamDef.from_dict(d)
            assert p.dtype is py_type, f"Mismatch for {type_name}: {p.dtype}"

    def test_to_dict_with_options(self):
        p = ParamDef(name="mode", dtype=str, default="fast", options=["fast", "slow"])
        d = p.to_dict()
        assert d["options"] == ["fast", "slow"]

    def test_to_dict_excludes_empty_strings(self):
        p = ParamDef(name="x", dtype=int, default=5)
        d = p.to_dict()
        assert "description" not in d

    def test_from_dict_preserves_label(self):
        d = {"name": "x", "dtype": "int", "default": 5, "label": "My Param"}
        p = ParamDef.from_dict(d)
        assert p.label == "My Param"


class TestBuildWidget:
    def test_build_int_slider(self):
        p = ParamDef(name="period", dtype=int, default=20, min=5, max=100)
        w = build_widget(p)
        assert w.value == 20
        assert w.min == 5
        assert w.max == 100

    def test_build_float_slider(self):
        p = ParamDef(name="threshold", dtype=float, default=0.5, min=0.0, max=1.0)
        w = build_widget(p)
        assert w.value == 0.5

    def test_build_checkbox(self):
        p = ParamDef(name="flag", dtype=bool, default=True)
        w = build_widget(p)
        assert w.value is True

    def test_build_text(self):
        p = ParamDef(name="name", dtype=str, default="hello")
        w = build_widget(p)
        assert w.value == "hello"

    def test_build_dropdown(self):
        p = ParamDef(name="mode", dtype=str, default="fast", options=["fast", "slow"])
        w = build_widget(p)
        assert w.value == "fast"
        assert list(w.options) == ["fast", "slow"]

    def test_build_select_multiple(self):
        p = ParamDef(name="tags", dtype=list, default=["a"], options=["a", "b", "c"])
        w = build_widget(p)
        assert w.value == ("a",)
        assert set(w.options) == {"a", "b", "c"}

    def test_build_with_label(self):
        p = ParamDef(name="p", dtype=int, default=10, label="Period")
        w = build_widget(p)
        assert w.description == "Period"

    def test_build_button(self):
        from quant_research.core.schema_types import ActionDef
        action = ActionDef(name="run", label="Run", handler_name="_on_run")
        btn = build_button(action)
        assert btn.description == "Run"

    def test_build_section_heading(self):
        section = SectionDef(kind="heading", content="Test", level=3)
        w = build_section(section)
        assert "<h3>Test</h3>" in w.value

    def test_build_section_divider(self):
        section = SectionDef(kind="divider")
        w = build_section(section)
        assert "<hr>" in w.value

    def test_build_group_accordion(self):
        import ipywidgets as widgets
        children = [widgets.HTML("child")]
        group = GroupDef(kind="accordion", title="Group")
        w = build_group(group, children)
        assert isinstance(w, widgets.Accordion)

    def test_build_group_hbox(self):
        import ipywidgets as widgets
        children = [widgets.HTML("child")]
        group = GroupDef(kind="hbox")
        w = build_group(group, children)
        assert isinstance(w, widgets.HBox)


class TestVisibilityTypes:
    def test_visibility_condition_creation(self):
        c = VisibilityCondition(field="mode", operator="eq", value="advanced")
        assert c.field == "mode"
        assert c.operator == "eq"
        assert c.value == "advanced"

    def test_visibility_rule_creation(self):
        rule = VisibilityRule(
            effect="hide",
            logic="and",
            conditions=[
                VisibilityCondition(field="mode", operator="eq", value="simple"),
            ],
        )
        assert rule.effect == "hide"
        assert len(rule.conditions) == 1

    def test_nested_visibility_rule(self):
        inner = VisibilityRule(
            effect="hide",
            conditions=[
                VisibilityCondition(field="a", operator="eq", value=1),
            ],
        )
        outer = VisibilityRule(
            effect="disable",
            conditions=[inner],
        )
        assert len(outer.conditions) == 1

    def test_action_def_creation(self):
        a = ActionDef(name="submit", label="Submit", handler_name="_on_submit")
        assert a.name == "submit"
        assert a.label == "Submit"

    def test_section_def_creation(self):
        s = SectionDef(kind="heading", content="Hello")
        assert s.kind == "heading"


class TestPluginUI:
    def test_plugin_ui_creates_widgets_from_params(self):
        """Basic param schema produces one widget per param."""
        from quant_research.core.plugin_base import BasePlugin

        plugin = type("_TestPlugin", (BasePlugin,), {
            "internal_name": "test_ui",
            "params_schema": [
                ParamDef(name="period", dtype=int, default=20, min=5, max=100),
                ParamDef(name="threshold", dtype=float, default=0.5, min=0.0, max=1.0),
            ],
            "actions_schema": [],
            "sections_schema": [],
            "visibility_rules": [],
        })
        wd = plugin_ui(plugin)
        assert "period" in wd
        assert "threshold" in wd
        assert wd["period"].value == 20
        assert wd["threshold"].value == 0.5

    def test_plugin_ui_applies_state(self):
        """State dict values override widget defaults."""
        from quant_research.core.plugin_base import BasePlugin

        plugin = type("_TestPlugin", (BasePlugin,), {
            "internal_name": "test_state",
            "params_schema": [
                ParamDef(name="period", dtype=int, default=20, min=5, max=100),
                ParamDef(name="threshold", dtype=float, default=0.5, min=0.0, max=1.0),
            ],
            "actions_schema": [],
            "sections_schema": [],
            "visibility_rules": [],
        })
        wd = plugin_ui(plugin, state={"period": 99, "threshold": 0.9})
        assert wd["period"].value == 99
        assert wd["threshold"].value == 0.9

    def test_plugin_ui_silent_error_on_bad_state(self):
        """Exception during state set is silently caught."""
        from quant_research.core.plugin_base import BasePlugin

        plugin = type("_TestPlugin", (BasePlugin,), {
            "internal_name": "test_silent",
            "params_schema": [
                ParamDef(name="period", dtype=int, default=20, min=5, max=100),
            ],
            "actions_schema": [],
            "sections_schema": [],
            "visibility_rules": [],
        })
        # Passing a string for an int widget would raise, but should be caught
        wd = plugin_ui(plugin, state={"period": "not_an_int_string"})
        assert wd["period"].value == 20  # default preserved after silent error

    def test_plugin_ui_applies_visibility_rules(self):
        """Visibility rules are applied to the generated widget dict."""
        from quant_research.core.plugin_base import BasePlugin

        plugin = type("_TestPlugin", (BasePlugin,), {
            "internal_name": "test_vis",
            "params_schema": [
                ParamDef(name="mode", dtype=str, default="simple", options=["simple", "advanced"]),
                ParamDef(name="threshold", dtype=float, default=0.5),
            ],
            "actions_schema": [],
            "sections_schema": [],
            "visibility_rules": [
                VisibilityRule(
                    effect="hide",
                    conditions=[
                        VisibilityCondition(field="mode", operator="eq", value="simple"),
                    ],
                ),
            ],
        })
        wd = plugin_ui(plugin)
        # Default mode is "simple" -> condition met -> hidden
        assert wd["threshold"].layout.visibility == "hidden"

    def test_plugin_ui_creates_action_buttons(self):
        """Action schema entries produce buttons."""
        from quant_research.core.plugin_base import BasePlugin

        plugin = type("_TestPlugin", (BasePlugin,), {
            "internal_name": "test_actions",
            "params_schema": [],
            "actions_schema": [
                ActionDef(name="run", label="Run", handler_name="_on_run"),
            ],
            "sections_schema": [],
            "visibility_rules": [],
        })
        wd = plugin_ui(plugin)
        assert "run" in wd
        assert wd["run"].description == "Run"

    def test_plugin_ui_creates_sections(self):
        """Section schema entries produce HTML widgets."""
        from quant_research.core.plugin_base import BasePlugin

        plugin = type("_TestPlugin", (BasePlugin,), {
            "internal_name": "test_sections",
            "params_schema": [],
            "actions_schema": [],
            "sections_schema": [
                SectionDef(kind="heading", content="My Section", level=3),
            ],
            "visibility_rules": [],
        })
        wd = plugin_ui(plugin)
        assert "My Section" in wd
