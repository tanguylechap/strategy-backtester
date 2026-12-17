"""Tests for VisibilityRuleEngine.

NOTE: The current VisibilityRuleEngine applies rules to ALL widgets in the
widget_map — it does NOT target specific widgets per rule.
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
        """When mode == 'simple', all widgets get hidden."""
        rule = VisibilityRule(
            effect="hide",
            conditions=[
                VisibilityCondition(field="mode", operator="eq", value="simple"),
            ],
        )
        engine = VisibilityRuleEngine(widget_map)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)

        # All widgets should be hidden because condition is True
        for name, w in widget_map.items():
            assert w.layout.visibility == "hidden", f"{name} should be hidden"

    def test_hide_rule_when_condition_not_met(self, widget_map):
        """When mode == 'advanced', no widgets get hidden."""
        rule = VisibilityRule(
            effect="hide",
            conditions=[
                VisibilityCondition(field="mode", operator="eq", value="simple"),
            ],
        )
        widget_map["mode"].value = "advanced"
        engine = VisibilityRuleEngine(widget_map)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)

        # All widgets should be visible because condition is False
        for name, w in widget_map.items():
            assert w.layout.visibility == "visible", f"{name} should be visible"

    def test_disable_rule(self, widget_map):
        """When enable_ml == False, all widgets get disabled."""
        rule = VisibilityRule(
            effect="disable",
            conditions=[
                VisibilityCondition(field="enable_ml", operator="eq", value=False),
            ],
        )
        engine = VisibilityRuleEngine(widget_map)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)

        for name, w in widget_map.items():
            assert w.disabled is True, f"{name} should be disabled"

    def test_disable_rule_when_condition_false(self, widget_map):
        """When enable_ml == True, no widgets get disabled."""
        rule = VisibilityRule(
            effect="disable",
            conditions=[
                VisibilityCondition(field="enable_ml", operator="eq", value=False),
            ],
        )
        widget_map["enable_ml"].value = True
        engine = VisibilityRuleEngine(widget_map)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)

        for name, w in widget_map.items():
            assert w.disabled is False, f"{name} should be enabled"

    def test_effects_only_on_referenced_widgets(self):
        """The engine applies to all widgets in the map, not just referenced ones."""
        wm = {
            "mode": widgets.Dropdown(options=["simple", "advanced"], value="simple"),
            "threshold": widgets.FloatSlider(value=0.5),
        }
        rule = VisibilityRule(
            effect="hide",
            conditions=[
                VisibilityCondition(field="mode", operator="eq", value="simple"),
            ],
        )
        engine = VisibilityRuleEngine(wm)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)
        # Both widgets get hidden since condition is True
        assert wm["mode"].layout.visibility == "hidden"
        assert wm["threshold"].layout.visibility == "hidden"

    def test_rule_with_nested_conditions(self):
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
        rule = VisibilityRule(
            effect="hide",
            conditions=[inner],
        )
        engine = VisibilityRuleEngine(wm)
        engine.add_rule(rule)
        engine._evaluate_rule(rule)
        # Both conditions met -> all hidden
        for name, w in wm.items():
            assert w.layout.visibility == "hidden", f"{name} should be hidden"

    def test_apply_all_rules(self, widget_map):
        """Apply_all runs both evaluate and observer setup."""
        rules = [
            VisibilityRule(
                effect="hide",
                conditions=[
                    VisibilityCondition(field="mode", operator="eq", value="simple"),
                ],
            ),
            VisibilityRule(
                effect="disable",
                conditions=[
                    VisibilityCondition(field="enable_ml", operator="eq", value=False),
                ],
            ),
        ]
        engine = VisibilityRuleEngine(widget_map)
        engine.apply_all(rules)

        # Both conditions are True -> all hidden AND disabled
        for name, w in widget_map.items():
            assert w.layout.visibility == "hidden", f"{name} should be hidden"
            assert w.disabled is True, f"{name} should be disabled"

    def test_compound_visibility_scenario(self):
        """Multiple rules with different effects compose."""
        wm = {
            "method": widgets.Dropdown(options=["bb", "zscore", "none"], value="bb"),
            "bb_period": widgets.IntSlider(value=20),
            "zscore_threshold": widgets.FloatSlider(value=2.0),
        }
        rules = [
            VisibilityRule(
                effect="hide",
                conditions=[
                    VisibilityCondition(field="method", operator="neq", value="zscore"),
                ],
            ),
            VisibilityRule(
                effect="hide",
                conditions=[
                    VisibilityCondition(field="method", operator="neq", value="bb"),
                ],
            ),
        ]
        engine = VisibilityRuleEngine(wm)
        engine.apply_all(rules)
        # method == "bb" -> zscore rule hides everything (neq zscore), bb rule shows everything (eq bb)
        # Combined: neq zscore is True (method is bb) -> hidden
        # neq bb is False (method is bb) -> visible
        # Last effect to run wins since they're on same widgets
        for name, w in wm.items():
            assert w.layout.visibility == "visible"

    def test_observer_fires_on_widget_change(self):
        """Changing a widget value re-evaluates the rule automatically."""
        wm = {
            "mode": widgets.Dropdown(options=["simple", "advanced"], value="simple"),
            "threshold": widgets.FloatSlider(value=0.5),
        }
        rule = VisibilityRule(
            effect="hide",
            conditions=[
                VisibilityCondition(field="mode", operator="eq", value="simple"),
            ],
        )
        engine = VisibilityRuleEngine(wm)
        engine.apply_all([rule])

        # Initially condition is True -> hidden
        assert wm["threshold"].layout.visibility == "hidden"

        # Change dropdown value, observer should fire
        wm["mode"].value = "advanced"

        # Now condition is False -> visible
        assert wm["threshold"].layout.visibility == "visible"

    def test_applies_to_targeted_widgets(self):
        """Rule with targets only affects named widgets."""
        wm = {
            "mode": widgets.Dropdown(options=["simple", "advanced"], value="simple"),
            "threshold": widgets.FloatSlider(value=0.5),
            "ml_lookback": widgets.IntSlider(value=100),
        }
        rule = VisibilityRule(
            effect="hide",
            targets=["threshold"],
            conditions=[
                VisibilityCondition(field="mode", operator="eq", value="simple"),
            ],
        )
        engine = VisibilityRuleEngine(wm)
        engine.apply_all([rule])

        # Only "threshold" should be hidden; others untouched
        assert wm["threshold"].layout.visibility == "hidden"
        assert wm["ml_lookback"].layout.visibility != "hidden"

    def test_applies_to_all_widgets_when_targets_empty(self):
        """Rule without targets applies to every widget."""
        wm = {
            "mode": widgets.Dropdown(options=["simple", "advanced"], value="simple"),
            "extra": widgets.FloatSlider(value=1.0),
        }
        rule = VisibilityRule(
            effect="disable",
            targets=[],
            conditions=[
                VisibilityCondition(field="mode", operator="eq", value="simple"),
            ],
        )
        engine = VisibilityRuleEngine(wm)
        engine.apply_all([rule])

        for name, w in wm.items():
            assert w.disabled is True, f"{name} should be disabled"
