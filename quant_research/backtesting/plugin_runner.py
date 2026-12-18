"""Compatibility plugin-registry runner backed by the canonical BacktestRunner.

The actual execution/optimisation implementation lives in
:class:`quant_research.backtesting.runner.BacktestRunner`; this class only
binds a plugin registry for backwards-compatible imports.
"""
from typing import Optional

from ..core.registry import PluginRegistry, get_registry
from .runner import BacktestRunner, DISPLAY_TO_INTERNAL


class PluginBacktestRunner(BacktestRunner):
    """Backtest runner dispatching through a PluginRegistry."""

    def __init__(self, registry: Optional[PluginRegistry] = None):
        if registry is None:
            registry = get_registry()
        if not getattr(registry, '_plugins_discovered', False):
            from ..plugins.loader import discover_plugins
            discover_plugins(registry)
            registry._plugins_discovered = True
        self.registry = registry
        super().__init__(plugin_registry=self.registry)

    @staticmethod
    def _prepare_multi_ticker_data(data_dict, composite_signal):
        """Inject composite_signal into all tickers for long-short strategies."""
        if composite_signal is None:
            return
        from ._shared import inject_composite_signal
        for t in list(data_dict.keys()):
            data_dict[t] = inject_composite_signal(data_dict[t], t, composite_signal)


__all__ = ["PluginBacktestRunner", "DISPLAY_TO_INTERNAL"]
