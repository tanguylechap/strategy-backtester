"""Strategy type definitions for multi-strategy hedge fund."""
from enum import Enum


class SignalType(Enum):
    """Signal output types."""
    LONG_ONLY = "long_only"
    LONG_SHORT = "long_short"
    BINARY = "binary"
    MULTI_LEVEL = "multi_level"


class PositionType(Enum):
    """Position sizing types."""
    CASH = "cash"
    MARGIN = "margin"
    SYNTHETIC = "synthetic"


class StrategyCategory(Enum):
    """Strategy categories organized by signal type."""
    MOMENTUM = "momentum"
    MEAN_REVERSION = "mean_reversion"
    PAIRS = "pairs"
    FACTOR = "factor"
    TECHNICAL = "technical"
    ML_ALPHA = "ml_alpha"
    PREDICTION_MARKET = "prediction_market"
    EVENT_DRIVEN = "event_driven"
    MULTI_STRATEGY = "multi_strategy"
