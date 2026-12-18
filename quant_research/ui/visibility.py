from __future__ import annotations

from typing import Dict, List

import ipywidgets as widgets

from quant_research.core.schema_types import (
    VisibilityCondition,
    VisibilityRule,
)


class VisibilityRuleEngine:
    """Evaluates VisibilityRule trees against widget values and applies effects."""

    def __init__(self, widget_map: Dict[str, widgets.Widget]):
        self._widgets = widget_map
        self._observers: List[tuple] = []
        self._setup_observers()

    def _setup_observers(self):
        self._rule_handlers: Dict[str, List] = {}
        self._rules: List[VisibilityRule] = []

    def add_rule(self, rule: VisibilityRule):
        self._rules.append(rule)
        fields = self._collect_fields(rule)
        for fname in fields:
            w = self._widgets.get(fname)
            if w is None:
                continue
            if hasattr(w, "observe"):
                handler = self._make_rule_handler(rule)
                w.observe(handler, names="value")
                if fname not in self._rule_handlers:
                    self._rule_handlers[fname] = []
                self._rule_handlers[fname].append(handler)

    def apply_all(self, rules: List[VisibilityRule]):
        for rule in rules:
            self.add_rule(rule)
        for rule in rules:
            self._evaluate_rule(rule)

    def _collect_fields(self, rule: VisibilityRule) -> List[str]:
        fields = []
        for c in rule.conditions:
            if isinstance(c, VisibilityCondition):
                fields.append(c.field)
            elif isinstance(c, VisibilityRule):
                fields.extend(self._collect_fields(c))
        return fields

    def _make_rule_handler(self, rule: VisibilityRule):
        def handler(change):
            self._evaluate_rule(rule)
        return handler

    def _evaluate_rule(self, rule: VisibilityRule):
        for target_name in self._widgets:
            if self._applies_to(target_name, rule):
                conditions_met = self._evaluate_conditions(rule)
                tw = self._widgets[target_name]
                if rule.effect == "hide":
                    tw.layout.visibility = "hidden" if conditions_met else "visible"
                    tw.layout.display = "none" if conditions_met else ""
                elif rule.effect == "disable":
                    tw.disabled = conditions_met

    def _applies_to(self, target_name: str, rule: VisibilityRule) -> bool:
        if rule.targets:
            return target_name in rule.targets
        # Never hide/disable the fields that drive a rule; otherwise the user
        # cannot change the condition to recover the dependent widgets.
        return target_name not in set(self._collect_fields(rule))

    def _evaluate_conditions(self, rule: VisibilityRule) -> bool:
        results = []
        for c in rule.conditions:
            if isinstance(c, VisibilityCondition):
                results.append(self._evaluate_condition(c))
            elif isinstance(c, VisibilityRule):
                results.append(self._evaluate_conditions(c))

        if not results:
            return True
        if rule.logic == "and":
            return all(results)
        elif rule.logic == "or":
            return any(results)
        return all(results)

    def _evaluate_condition(self, cond: VisibilityCondition) -> bool:
        w = self._widgets.get(cond.field)
        if w is None:
            return False
        val = w.value
        op = cond.operator
        target = cond.value

        if op == "eq":
            return val == target
        if op == "neq":
            return val != target
        if op == "in":
            return val in target if isinstance(target, (list, tuple, set)) else val == target
        if op == "not_in":
            return val not in target if isinstance(target, (list, tuple, set)) else val != target
        if op == "contains":
            return str(target) in str(val)
        if op == "gt":
            return val > target
        if op == "gte":
            return val >= target
        if op == "lt":
            return val < target
        if op == "lte":
            return val <= target
        return True
