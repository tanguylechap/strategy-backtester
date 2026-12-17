"""Canonical result containers for the backtesting runners.

Both are ``dict`` subclasses so every existing consumer keeps working
unchanged, while new code gets attribute access and explicit converters.
"""
from typing import Any, Dict

from ..core.signals import StrategyResult


class TickerResult(dict):
    """Per-ticker entry: ``{'results': ..., 'metrics': ...}``."""

    def __init__(self, results: Any = None, metrics: Dict[str, Any] = None,
                 **extra: Any):
        super().__init__()
        if results is not None:
            self['results'] = results
        if metrics is not None:
            self['metrics'] = metrics
        self.update(extra)

    def __getattr__(self, name: str) -> Any:
        if name.startswith('__'):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__} has no key {name!r}") from None

    @classmethod
    def from_legacy(cls, result: Dict[str, Any]) -> "TickerResult":
        return cls(**dict(result))

    def to_legacy_dict(self) -> Dict[str, Any]:
        return dict(self)


class BacktestResult(dict):
    """Top-level runner output (``results_dict``, ``raw_returns``, extras)."""

    _STANDARD_KEYS = ('results_dict', 'raw_returns', 'monte_carlo_results',
                      'last_ml_gen', 'last_orchestrator_regimes',
                      'last_orchestrator_raw_returns')

    def __init__(self, mapping: Dict[str, Any] = None, **extra: Any):
        super().__init__()
        if mapping:
            self.update(mapping)
        self.update(extra)

    def __getattr__(self, name: str) -> Any:
        if name.startswith('__'):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(
                f"{type(self).__name__} has no key {name!r}") from None

    def __setattr__(self, name: str, value: Any) -> None:
        if name in self._STANDARD_KEYS:
            self[name] = value
        else:
            super().__setattr__(name, value)

    @classmethod
    def from_legacy(cls, result: Dict[str, Any]) -> "BacktestResult":
        data = dict(result)
        results_dict = data.get('results_dict')
        if isinstance(results_dict, dict):
            wrapped = {}
            for key, entry in results_dict.items():
                if isinstance(entry, dict) and 'results' in entry:
                    if not isinstance(entry['results'], StrategyResult):
                        entry = dict(entry)
                        entry['results'] = StrategyResult.from_legacy(entry['results'])
                    entry = TickerResult.from_legacy(entry)
                wrapped[key] = entry
            data['results_dict'] = wrapped
        return cls(data)

    def to_legacy_dict(self) -> Dict[str, Any]:
        return dict(self)
