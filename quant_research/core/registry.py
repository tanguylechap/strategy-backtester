from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Type

from .plugin_base import BasePlugin

logger = logging.getLogger(__name__)


class PluginRegistry:
    """Central registry of all discovered plugins."""

    def __init__(self):
        self._strategies: Dict[str, Type[BasePlugin]] = {}
        self._data_providers: Dict[str, Type[BasePlugin]] = {}
        self._alpha_plugins: Dict[str, Type[BasePlugin]] = {}
        self._risk_plugins: Dict[str, Type[BasePlugin]] = {}
        self._composers: Dict[str, Type[BasePlugin]] = {}

    def register(self, plugin_cls: Type[BasePlugin], **init_kwargs):
        from .plugin_base import (
            AlphaPlugin, DataProviderPlugin, RiskPlugin,
            StrategyComposer, StrategyPlugin,
        )

        plugin_types = (
            StrategyPlugin, DataProviderPlugin, AlphaPlugin,
            RiskPlugin, StrategyComposer,
        )
        if not isinstance(plugin_cls, type) or not issubclass(plugin_cls, plugin_types):
            raise TypeError(
                f"{plugin_cls!r} is not a supported plugin class")

        internal_name = getattr(plugin_cls, "internal_name", None)
        if not internal_name:
            internal_name = getattr(plugin_cls, "name", None) or plugin_cls.__name__
        plugin_cls.internal_name = internal_name

        if issubclass(plugin_cls, StrategyPlugin):
            reg_map: Dict[str, Any] = self._strategies
        elif issubclass(plugin_cls, DataProviderPlugin):
            reg_map = self._data_providers
        elif issubclass(plugin_cls, AlphaPlugin):
            reg_map = self._alpha_plugins
        elif issubclass(plugin_cls, RiskPlugin):
            reg_map = self._risk_plugins
        else:
            reg_map = self._composers

        if internal_name in reg_map:
            raise ValueError(f"Plugin '{internal_name}' already registered")
        reg_map[internal_name] = plugin_cls

    def get_strategy(self, name: str) -> Optional[Type[BasePlugin]]:
        return self._strategies.get(name)

    def get_data_provider(self, name: str) -> Optional[Type[BasePlugin]]:
        return self._data_providers.get(name)

    def get_alpha(self, name: str) -> Optional[Type[BasePlugin]]:
        return self._alpha_plugins.get(name)

    def get_risk(self, name: str) -> Optional[Type[BasePlugin]]:
        return self._risk_plugins.get(name)

    def get_composer(self, name: str) -> Optional[Type[BasePlugin]]:
        return self._composers.get(name)

    def list_strategies(self) -> List[str]:
        return list(self._strategies.keys())

    def list_data_providers(self) -> List[str]:
        return list(self._data_providers.keys())

    def list_alpha(self) -> List[str]:
        return list(self._alpha_plugins.keys())

    def list_risk(self) -> List[str]:
        return list(self._risk_plugins.keys())

    def list_composers(self) -> List[str]:
        return list(self._composers.keys())

    def all_plugins(self) -> Dict[str, Dict[str, Type[BasePlugin]]]:
        return {
            "strategies": self._strategies,
            "data_providers": self._data_providers,
            "alpha": self._alpha_plugins,
            "risk": self._risk_plugins,
            "composers": self._composers,
        }


_default_registry = PluginRegistry()


def get_registry() -> PluginRegistry:
    return _default_registry


def register(plugin_cls=None, *, registry: Optional[PluginRegistry] = None, **init_kwargs):
    """Decorator to auto-register a plugin class."""
    if registry is None:
        registry = _default_registry

    def wrapper(cls):
        registry.register(cls, **init_kwargs)
        return cls

    if plugin_cls is None:
        return wrapper
    return wrapper(plugin_cls)
