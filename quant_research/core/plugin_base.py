from __future__ import annotations

import logging
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import pandas as pd

from ..config.constants import TRADING_DAYS
from .schema_types import ActionDef, GroupDef, ParamDef, SectionDef, VisibilityRule

from .signals import StrategyResult

logger = logging.getLogger(__name__)


@dataclass
class DataRequirement:
    signal_column: str = "Signal"
    min_history: int = TRADING_DAYS
    require_benchmark: bool = False
    require_factors: bool = False


class PluginMeta(ABCMeta):
    plugins: Dict[str, type] = {}

    def __new__(mcs, name, bases, namespace):
        cls = super().__new__(mcs, name, bases, namespace)
        if name not in ("StrategyPlugin", "DataProviderPlugin",
                        "AlphaPlugin", "RiskPlugin", "StrategyComposer",
                        "BasePlugin", "_SingleTickerAdapter",
                        "_MultiTickerAdapter"):
            internal_name = namespace.get("internal_name") or namespace.get("name", name)
            if internal_name in PluginMeta.plugins:
                logger.warning("PluginMeta: '%s' already registered by %s, overwriting",
                               internal_name, PluginMeta.plugins[internal_name])
            PluginMeta.plugins[internal_name] = cls
        return cls


class BasePlugin(metaclass=PluginMeta):
    name: str = ""
    internal_name: str = ""
    description: str = ""
    tags: List[str] = []
    asset_class: str = ""  # New: asset class support (equity, prediction_market, etc.)

    params_schema: List[ParamDef] = []
    actions_schema: List[ActionDef] = []
    sections_schema: List[SectionDef] = []
    visibility_rules: List[VisibilityRule] = []
    group_defs: List[GroupDef] = []

    data_requirements: Optional[DataRequirement] = None
    output_signal_type: str = "binary"
    optimisable: bool = False
    optimisation_schema: Dict[str, Any] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        for attr in ('tags', 'params_schema', 'actions_schema', 'sections_schema',
                      'visibility_rules', 'group_defs'):
            val = getattr(cls, attr, None)
            if val is not None and isinstance(val, list):
                setattr(cls, attr, list(val))
        val = getattr(cls, 'optimisation_schema', None)
        if val is not None and isinstance(val, dict):
            setattr(cls, 'optimisation_schema', dict(val))


class StrategyPlugin(BasePlugin):
    """Plugin interface for backtesting strategies.

    Implementations return a ``StrategyResult`` (a dict subclass, so all
    legacy mapping access keeps working). Falsy results (``{}`` or an
    empty ``StrategyResult``) signal strategy failure, as before.
    """

    @abstractmethod
    def run(self, data: Dict[str, pd.DataFrame],
            capital: float = 1_000_000.0,
            **params) -> "StrategyResult":
        ...

    def validate_params(self, **params) -> Dict[str, Any]:
        """Validate and coerce incoming parameters against schema."""
        schema = {p.name: p for p in self.params_schema}
        validated = {}
        for name, p in schema.items():
            if name in params:
                val = params[name]
                if p.dtype is int:
                    val = int(val)
                elif p.dtype is float:
                    val = float(val)
                elif p.dtype is bool:
                    if isinstance(val, bool):
                        pass
                    elif isinstance(val, str):
                        val = val.lower() == 'true'
                    else:
                        val = bool(val)
                elif p.dtype is str:
                    val = str(val)
                validated[name] = val
            else:
                validated[name] = p.default
        return validated

    def get_default_params(self) -> Dict[str, Any]:
        return {p.name: p.default for p in self.params_schema}


class DataProviderPlugin(BasePlugin):
    """Plugin interface for external data sources."""

    @abstractmethod
    def fetch(self, tickers: List[str],
              start_date: str,
              end_date: str,
              **params) -> Dict[str, pd.DataFrame]:
        ...

    @abstractmethod
    def fetch_benchmark(self, ticker: str,
                        start_date: str,
                        end_date: str,
                        **params) -> pd.DataFrame:
        ...


class AlphaPlugin(BasePlugin):
    """Plugin interface for alpha / signal generation."""

    @abstractmethod
    def generate(self, data: Dict[str, pd.DataFrame],
                 **params) -> Dict[str, pd.DataFrame]:
        ...


class RiskPlugin(BasePlugin):
    """Plugin interface for risk estimation."""

    @abstractmethod
    def estimate(self, data: Dict[str, pd.DataFrame],
                 portfolio: Optional[pd.DataFrame] = None,
                 **params) -> Dict[str, Any]:
        ...


class StrategyComposer(BasePlugin):
    """Plugin interface for composing multiple strategies."""

    @abstractmethod
    def compose(self, data: Dict[str, pd.DataFrame],
                signals: Dict[str, pd.DataFrame],
                **params) -> pd.DataFrame:
        ...
