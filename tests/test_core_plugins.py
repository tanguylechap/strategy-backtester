"""Tests for core plugin system — PluginMeta, BasePlugin, StrategyPlugin, PluginRegistry."""

import pytest

from quant_research.core.plugin_base import (
    BasePlugin, StrategyPlugin, PluginMeta, StrategyComposer,
)
from quant_research.core.registry import PluginRegistry
from quant_research.core.schema_types import ParamDef, VisibilityCondition, VisibilityRule


class TestPluginMeta:
    def test_is_abcmeta_subclass(self):
        assert issubclass(PluginMeta, type)

    def test_plugin_subclass_uses_plugin_meta(self):
        assert type(BasePlugin) is PluginMeta

    def test_auto_registers_subclasses(self):
        class _AutoRegTest(BasePlugin):
            internal_name = "auto_reg_test"
            params_schema = []

        assert 'auto_reg_test' in PluginMeta.plugins

    def test_auto_registration_simple_plugin(self):
        class SimplePlugin(BasePlugin):
            internal_name = "simple_plugin"

        instance = SimplePlugin()
        assert instance.internal_name == "simple_plugin"


class TestBasePlugin:
    def test_has_default_schema(self):
        """BasePlugin subclasses have empty schemas by default."""
        my_plugin = type("_Tmp", (BasePlugin,), {"internal_name": "tmp"})
        assert my_plugin.params_schema == []
        assert my_plugin.actions_schema == []
        assert my_plugin.sections_schema == []
        assert my_plugin.visibility_rules == []

    def test_can_set_params_schema_on_subclass(self):
        class PluginWithSchema(BasePlugin):
            internal_name = "with_schema"
            params_schema = [
                ParamDef(name="x", dtype=int, default=5),
                ParamDef(name="y", dtype=str, default="hello"),
            ]

        p = PluginWithSchema()
        assert len(p.params_schema) == 2

    def test_visibility_rule_on_plugin(self):
        rule = VisibilityRule(
            effect="hide",
            conditions=[
                VisibilityCondition(field="mode", operator="eq", value="simple"),
            ],
        )
        class PluginWithVisibility(BasePlugin):
            internal_name = "with_vis"
            params_schema = [
                ParamDef(name="mode", dtype=str, default="simple"),
                ParamDef(name="threshold", dtype=float, default=0.5),
            ]
            visibility_rules = [rule]

        assert len(PluginWithVisibility.visibility_rules) == 1


class TestStrategyPlugin:
    def test_requires_concrete_run_method(self):
        """StrategyPlugin is abstract — cannot instantiate without run()."""
        with pytest.raises(TypeError):
            StrategyPlugin()

    def test_concrete_plugin_works(self):
        class MyStrat(StrategyPlugin):
            internal_name = "my_strat"
            params_schema = [ParamDef(name="period", dtype=int, default=20)]

            def run(self, data, capital=1_000_000, **params):
                return {"returns": [0.01], "equity_curve": [100]}

        instance = MyStrat()
        res = instance.run({"SPY": None}, 100_000)
        assert res["returns"] == [0.01]

    def test_validate_params(self):
        class MyStrat(StrategyPlugin):
            internal_name = "test_validate"
            params_schema = [
                ParamDef(name="fast", dtype=int, default=10),
                ParamDef(name="threshold", dtype=float, default=0.5),
                ParamDef(name="enabled", dtype=bool, default=False),
            ]

            def run(self, data, capital=1_000_000, **params):
                return {}

        instance = MyStrat()
        validated = instance.validate_params(fast=5, threshold="0.75", enabled=1)
        assert validated["fast"] == 5
        assert validated["threshold"] == 0.75
        assert validated["enabled"] is True

    def test_get_default_params(self):
        class MyStrat(StrategyPlugin):
            internal_name = "test_defaults"
            params_schema = [
                ParamDef(name="a", dtype=int, default=10),
                ParamDef(name="b", dtype=str, default="hello"),
            ]

            def run(self, data, capital=1_000_000, **params):
                return {}

        instance = MyStrat()
        defaults = instance.get_default_params()
        assert defaults["a"] == 10
        assert defaults["b"] == "hello"


class TestStrategyComposer:
    def test_can_subclass(self):
        class MyComposer(StrategyComposer):
            internal_name = "my_composer"

            def compose(self, data, signals, **params):
                return signals

        c = MyComposer()
        assert c.internal_name == "my_composer"


class TestPluginRegistry:
    def test_register_and_retrieve(self):
        reg = PluginRegistry()

        class P1(StrategyPlugin):
            internal_name = "p1"
            def run(self, data, capital=1_000_000, **params):
                return {}

        class P2(StrategyPlugin):
            internal_name = "p2"
            def run(self, data, capital=1_000_000, **params):
                return {}

        reg.register(P1)
        reg.register(P2)
        assert reg.get_strategy("p1") is P1
        assert reg.get_strategy("p2") is P2

    def test_get_strategy_not_found(self):
        reg = PluginRegistry()
        assert reg.get_strategy("nonexistent") is None

    def test_list_strategies(self):
        reg = PluginRegistry()
        before = len(reg.list_strategies())
        class P(StrategyPlugin):
            internal_name = "list_test"
            def run(self, data, capital=1_000_000, **params):
                return {}
        reg.register(P)
        assert len(reg.list_strategies()) == before + 1
        assert "list_test" in reg.list_strategies()

    def test_register_requires_strategyplugin_subclass(self):
        reg = PluginRegistry()
        with pytest.raises((TypeError, AttributeError)):
            reg.register(str)

    def test_register_duplicate_raises(self):
        reg = PluginRegistry()
        class P1(StrategyPlugin):
            internal_name = "dup"
            def run(self, data, capital=1_000_000, **params):
                return {}
        class P2(StrategyPlugin):
            internal_name = "dup"
            def run(self, data, capital=1_000_000, **params):
                return {}
        reg.register(P1)
        with pytest.raises(ValueError, match="already registered"):
            reg.register(P2)

    def test_get_strategy_by_class_name_fallback(self):
        """If no explicit internal_name, register uses class name."""
        reg = PluginRegistry()
        class MyUniquePlugin(StrategyPlugin):
            def run(self, data, capital=1_000_000, **params):
                return {}
        reg.register(MyUniquePlugin)
        assert reg.get_strategy("MyUniquePlugin") is MyUniquePlugin

    def test_registry_auto_loaded_from_plugin_meta(self):
        """PluginRegistry doesn't auto-load from PluginMeta — requires manual register()."""
        reg = PluginRegistry()
        class _AutoCheck(StrategyPlugin):
            internal_name = "auto_check"
            def run(self, data, capital=1_000_000, **params):
                return {}
        # Class is in PluginMeta.plugins via metaclass...
        assert "auto_check" in PluginMeta.plugins
        # ...but not in registry until explicitly registered
        assert reg.get_strategy("auto_check") is None
        reg.register(_AutoCheck)
        assert reg.get_strategy("auto_check") is _AutoCheck
