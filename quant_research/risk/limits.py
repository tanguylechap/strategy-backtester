"""Risk limits configuration for multi-strategy fund."""
import logging
from dataclasses import dataclass, field
from typing import Dict, Optional

logger = logging.getLogger(__name__)


@dataclass
class StrategyLimits:
    """Risk limits for a single strategy."""
    max_drawdown: float = -0.20
    max_position_size: float = 0.30
    max_volatility: float = 0.30
    max_var_95: float = -0.05
    max_leverage: float = 1.0
    max_holding_period_days: int = 365


@dataclass
class BookLimits:
    """Risk limits for a book (group of strategies)."""
    max_drawdown: float = -0.15
    max_concentration: float = 0.50
    max_correlation: float = 0.70
    max_volatility: float = 0.25
    max_var_95: float = -0.04
    max_leverage: float = 1.5


@dataclass
class FundLimits:
    """Fund-level risk limits."""
    max_drawdown: float = -0.10
    max_net_exposure: float = 1.0
    max_leverage: float = 2.0
    max_volatility: float = 0.20
    max_var_95: float = -0.03
    max_correlation_with_benchmark: float = 0.80
    min_liquidity_ratio: float = 0.10


@dataclass
class LimitConfig:
    """Complete limit configuration for the fund."""
    strategy: StrategyLimits = field(default_factory=StrategyLimits)
    book: BookLimits = field(default_factory=BookLimits)
    fund: FundLimits = field(default_factory=FundLimits)
    custom_limits: Dict[str, float] = field(default_factory=dict)


DEFAULT_LIMITS = LimitConfig()


def load_limits(overrides: Optional[Dict] = None) -> LimitConfig:
    """Load limit configuration with optional overrides."""
    config = LimitConfig()

    if overrides is None:
        return config

    if 'strategy' in overrides:
        for k, v in overrides['strategy'].items():
            if hasattr(config.strategy, k):
                setattr(config.strategy, k, v)

    if 'book' in overrides:
        for k, v in overrides['book'].items():
            if hasattr(config.book, k):
                setattr(config.book, k, v)

    if 'fund' in overrides:
        for k, v in overrides['fund'].items():
            if hasattr(config.fund, k):
                setattr(config.fund, k, v)

    if 'custom_limits' in overrides:
        config.custom_limits.update(overrides['custom_limits'])

    return config
