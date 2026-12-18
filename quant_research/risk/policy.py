"""Single risk-policy facade over ``LimitConfig``.

All risk consumers (strategy/book/fund monitors, pre-trade constructor and
fund management) resolve their limits and risk-metric primitives here so
there is one source of truth for both configuration and math.
"""
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

from .limits import (
    BookLimits, DEFAULT_LIMITS, FundLimits, LimitConfig, StrategyLimits,
)
from .gates import RiskGatePipeline


@dataclass(frozen=True)
class ExposureBreakdown:
    """Long/short/gross/net exposure derived from signed weights."""
    long_exposure: float
    short_exposure: float
    gross_exposure: float
    net_exposure: float

    @property
    def total_exposure(self) -> float:
        return self.gross_exposure

    @property
    def leverage(self) -> float:
        return self.gross_exposure


class RiskPolicy:
    """One limits object + shared risk-metric primitives.

    Accepts a ``LimitConfig`` (canonical) or any legacy per-level limits
    dataclass, and defaults to an independent copy of ``DEFAULT_LIMITS``.
    """

    def __init__(self, limits=None):
        if isinstance(limits, RiskPolicy):
            limits = limits.limits
        elif isinstance(limits, StrategyLimits):
            limits = LimitConfig(strategy=limits)
        elif isinstance(limits, BookLimits):
            limits = LimitConfig(book=limits)
        elif isinstance(limits, FundLimits):
            limits = LimitConfig(fund=limits)
        elif limits is None:
            limits = deepcopy(DEFAULT_LIMITS)
        elif not isinstance(limits, LimitConfig):
            raise TypeError(
                f"Unsupported risk policy/limits type: {type(limits).__name__}")
        self.limits = limits

    @classmethod
    def from_any(cls, value=None) -> "RiskPolicy":
        if isinstance(value, RiskPolicy):
            return value
        if value is None:
            return cls()
        if isinstance(value, LimitConfig):
            return cls(value)
        if isinstance(value, StrategyLimits):
            return cls(LimitConfig(strategy=value))
        if isinstance(value, BookLimits):
            return cls(LimitConfig(book=value))
        if isinstance(value, FundLimits):
            return cls(LimitConfig(fund=value))
        raise TypeError(f"Unsupported risk policy/limits type: {type(value).__name__}")

    def pipeline(self, level: str) -> RiskGatePipeline:
        """Gate pipeline built from this policy's limits at ``level``."""
        return RiskGatePipeline.from_limits(self.limits, level=level)

    # -- shared risk-metric primitives (legacy semantics) ---------------
    @staticmethod
    def drawdown_series(returns: pd.Series) -> pd.Series:
        clean = returns.dropna()
        cumulative = (1 + clean).cumprod()
        peak = cumulative.expanding().max()
        return (cumulative - peak) / peak

    @classmethod
    def max_drawdown(cls, returns: pd.Series) -> float:
        return float(cls.drawdown_series(returns).min())

    @staticmethod
    def annualized_volatility(returns: pd.Series, trading_days: int) -> float:
        return returns.std() * np.sqrt(trading_days)

    @staticmethod
    def historical_var(returns: pd.Series, confidence: float = 0.05,
                       min_obs: int = 20) -> Optional[float]:
        clean = returns.dropna()
        if len(clean) < min_obs:
            return None
        return float(np.percentile(clean, confidence * 100))

    @staticmethod
    def exposure_breakdown(weights: pd.Series) -> ExposureBreakdown:
        long_exposure = float(weights.clip(lower=0).sum())
        short_exposure = float(-weights.clip(upper=0).sum())
        gross = long_exposure + short_exposure
        return ExposureBreakdown(
            long_exposure=long_exposure,
            short_exposure=short_exposure,
            gross_exposure=gross,
            net_exposure=float(weights.sum()),
        )

    @staticmethod
    def concentration(weights: pd.Series, gross_exposure: float) -> Dict[str, float]:
        if gross_exposure <= 0:
            return {}
        return (weights.abs() / gross_exposure).to_dict()

    @staticmethod
    def benchmark_correlation(portfolio_returns: pd.Series,
                              benchmark_returns: Optional[pd.Series],
                              min_overlap: int = 10) -> Optional[float]:
        if benchmark_returns is None:
            return None
        common = portfolio_returns.index.intersection(benchmark_returns.index)
        if len(common) < min_overlap:
            return None
        return portfolio_returns.loc[common].corr(benchmark_returns.loc[common])
