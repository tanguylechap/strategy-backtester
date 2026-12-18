"""Tests for VisibilityRuleEngine.

Rules without explicit targets affect dependent widgets but must leave the
condition-driving fields visible/enabled so the user can change the condition.
"""
import pytest
import ipywidgets as widgets

from quant_research.core.schema_types import VisibilityCondition, VisibilityRule
from quant_research.ui.visibility import VisibilityRuleEngine


@pytest.fixture
def widget_map():
    return {
        "mode": widgets.Dropdown(options=["simple", "advanced"], value="simple"),
        "threshold": widgets.FloatSlider(value=0.5, min=0, max=1),
        "enable_ml": widgets.Checkbox(value=False),
        "ml_lookback": widgets.IntSlider(value=100, min=10, max=500),
    }


class TestVisibilityRuleEngine:
    def test_initialization(self, widget_map):
        engine = VisibilityRuleEngine(widget_map)
        assert engine._widgets == widget_map

    def test_hide_rule_when_condition_met(self, widget_map):
        rule = VisibilityRule(
            effect="hide",
            conditions=[VisibilityCondition(field="mode", operator="eq", value="simple")],
        )
        engine = VisibilityRuleEngine(widget_map)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)

        assert widget_map["mode"].layout.visibility != "hidden"
        for name in ("threshold", "enable_ml", "ml_lookback"):
            assert widget_map[name].layout.visibility == "hidden", name

    def test_hide_rule_when_condition_not_met(self, widget_map):
        rule = VisibilityRule(
            effect="hide",
            conditions=[VisibilityCondition(field="mode", operator="eq", value="simple")],
        )
        widget_map["mode"].value = "advanced"
        engine = VisibilityRuleEngine(widget_map)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)

        for name in ("threshold", "enable_ml", "ml_lookback"):
            assert widget_map[name].layout.visibility == "visible", name

    def test_disable_rule_preserves_driver(self, widget_map):
        rule = VisibilityRule(
            effect="disable",
            conditions=[VisibilityCondition(field="enable_ml", operator="eq", value=False)],
        )
        engine = VisibilityRuleEngine(widget_map)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)

        assert widget_map["enable_ml"].disabled is False
        for name in ("mode", "threshold", "ml_lookback"):
            assert widget_map[name].disabled is True, name

    def test_disable_rule_when_condition_false(self, widget_map):
        rule = VisibilityRule(
            effect="disable",
            conditions=[VisibilityCondition(field="enable_ml", operator="eq", value=False)],
        )
        widget_map["enable_ml"].value = True
        engine = VisibilityRuleEngine(widget_map)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)

        for w in widget_map.values():
            assert w.disabled is False

    def test_rule_with_nested_conditions_preserves_all_drivers(self):
        inner = VisibilityRule(
            effect="hide",
            logic="and",
            conditions=[
                VisibilityCondition(field="enable_ml", operator="eq", value=True),
                VisibilityCondition(field="mode", operator="eq", value="advanced"),
            ],
        )
        wm = {
            "enable_ml": widgets.Checkbox(value=True),
            "mode": widgets.Dropdown(options=["simple", "advanced"], value="advanced"),
            "ml_param": widgets.IntSlider(value=50),
        }
        engine = VisibilityRuleEngine(wm)
        engine.add_rule(VisibilityRule(effect="hide", conditions=[inner]))
        engine._evaluate_rule(inner)
        engine._evaluate_rule(VisibilityRule(effect="hide", conditions=[inner]))
        assert wm["ml_param"].layout.visibility == "hidden"
        assert wm["enable_ml"].layout.visibility != "hidden"
        assert wm["mode"].layout.visibility != "hidden"

    def test_apply_all_rules(self, widget_map):
        rules = [
            VisibilityRule(
                effect="hide",
                conditions=[VisibilityCondition(field="mode", operator="eq", value="simple")],
            ),
            VisibilityRule(
                effect="disable",
                conditions=[VisibilityCondition(field="enable_ml", operator="eq", value=False)],
            ),
        ]
        VisibilityRuleEngine(widget_map).apply_all(rules)
        assert widget_map["mode"].layout.visibility != "hidden"
        assert widget_map["enable_ml"].disabled is False
        assert widget_map["threshold"].layout.visibility == "hidden"
        assert widget_map["threshold"].disabled is True

    def test_targeted_rule_can_override_driver(self):
        wm = {
            "mode": widgets.Dropdown(options=["simple", "advanced"], value="simple"),
            "threshold": widgets.FloatSlider(value=0.5),
        }
        rule = VisibilityRule(
            effect="hide",
            targets=["threshold"],
            conditions=[VisibilityCondition(field="mode", operator="eq", value="simple")],
        )
        VisibilityRuleEngine(wm).apply_all([rule])
        assert wm["threshold"].layout.visibility == "hidden"
        assert wm["mode"].layout.visibility != "hidden"

    def test_observer_fires_on_widget_change(self):
        wm = {
            "mode": widgets.Dropdown(options=["simple", "advanced"], value="simple"),
            "threshold": widgets.FloatSlider(value=0.5),
        }
        rule = VisibilityRule(
            effect="hide",
            conditions=[VisibilityCondition(field="mode", operator="eq", value="simple")],
        )
        VisibilityRuleEngine(wm).apply_all([rule])
        assert wm["threshold"].layout.visibility == "hidden"
        wm["mode"].value = "advanced"
        assert wm["threshold"].layout.visibility == "visible"

    def test_unknown_condition_field_does_not_hide_dependents(self):
        wm = {"threshold": widgets.FloatSlider(value=0.5)}
        rule = VisibilityRule(
            effect="hide",
            conditions=[VisibilityCondition(field="missing", operator="eq", value=1)],
        )
        VisibilityRuleEngine(wm).apply_all([rule])
        assert wm["threshold"].layout.visibility != "hidden"

    def test_empty_targets_leave_driver_enabled(self):
        wm = {
            "mode": widgets.Dropdown(options=["simple", "advanced"], value="simple"),
            "extra": widgets.FloatSlider(value=1.0),
        }
        rule = VisibilityRule(
            effect="disable",
            targets=[],
            conditions=[VisibilityCondition(field="mode", operator="eq", value="simple")],
        )
        VisibilityRuleEngine(wm).apply_all([rule])
        assert wm["mode"].disabled is False
        assert wm["extra"].disabled is True
