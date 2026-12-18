"""Strong strategy-result types (Phase 3b).

``StrategyResult`` is a ``dict`` subclass replacing the informal
``Dict[str, Any]`` contract of ``StrategyPlugin.run``. Because it *is* a
dict, every existing consumer (``backtesting/_shared.py``,
``fund/book.py``, ``ui/notebook.py`` callbacks/views, validation,
optimisation, ``isinstance(x, dict)`` checks) works unchanged, while new
code gets attribute access plus ``to/from_legacy_dict`` converters.

Standard keys: ``returns``, ``equity_curve`` (required for truthy
results); ``gross_returns``, ``signals``, ``trades``, ``raw_returns``
(optional). Strategy-specific extras (e.g. long-short ``avg_trade_return``)
ride along as plain entries. An empty ``StrategyResult`` (or one built
from ``{}``) is falsy, exactly like the legacy empty-dict convention.

``Signal`` / ``TargetPosition`` are forward declarations for the
Phase 4 portfolio constructor; nothing consumes them yet.
"""
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd


# ------------------------------------------------------------------
@dataclass(frozen=True)
class Signal:
    """One alpha observation: expected-direction score in [-1, 1]."""
    timestamp: datetime
    symbol: str
    score: float
    confidence: float = 1.0
    horizon_days: int = 21


@dataclass(frozen=True)
class TargetPosition:
    """Desired portfolio weight for one symbol, in [-1, 1]."""
    symbol: str
    weight: float
    timestamp: Optional[datetime] = None


# ------------------------------------------------------------------
class StrategyResult(dict):
    """Dict-subclass strategy output (see module docstring)."""

    _STANDARD_KEYS = ('returns', 'equity_curve', 'gross_returns',
                      'signals', 'trades', 'raw_returns')

    def __init__(self, returns=None, equity_curve=None,
                 gross_returns=None, signals=None, trades=None,
                 raw_returns=None, diagnostics: Optional[Dict[str, Any]] = None,
                 **extra: Any):
        super().__init__()
        if returns is not None:
            self['returns'] = returns
        if equity_curve is not None:
            self['equity_curve'] = equity_curve
        if gross_returns is not None:
            self['gross_returns'] = gross_returns
        if signals is not None:
            self['signals'] = signals
        # Trades default to an empty frame (legacy convention); an
        # explicitly-passed frame (even empty) is stored as-is.
        self['trades'] = trades if trades is not None else pd.DataFrame()
        if raw_returns is not None:
            self['raw_returns'] = raw_returns
        for key, value in (diagnostics or {}).items():
            self[key] = value
        for key, value in extra.items():
            self[key] = value

    def __bool__(self) -> bool:
        return (self.get('returns') is not None
                and self.get('equity_curve') is not None)

    def __getattr__(self, name: str) -> Any:
        # Read-only attribute access for standard keys and extras.
        # (Dunder/private names fall through to the default lookup.)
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

    # -- conversions --
    def to_legacy_dict(self) -> Dict[str, Any]:
        """Plain-dict view for adjacency code during migration."""
        return dict(self)

    @classmethod
    def from_legacy(cls, result: Dict[str, Any]) -> "StrategyResult":
        """Wrap a legacy engine result dict (never mutates the input)."""
        known = {k: result[k] for k in cls._STANDARD_KEYS if k in result}
        extra = {k: v for k, v in result.items() if k not in cls._STANDARD_KEYS}
        return cls(diagnostics=extra, **known)

    def __repr__(self) -> str:
        n = len(self['returns']) if 'returns' in self else 0
        return f"StrategyResult(rows={n}, keys={sorted(self)})"


# Re-exported field for type checks without importing pandas everywhere.
RESULT_REQUIRED_KEYS = ('returns', 'equity_curve')
