"""Strategy registry - single source of truth for strategy metadata."""
from enum import Enum
from typing import TYPE_CHECKING, Type

if TYPE_CHECKING:
    from .engine import (
        BaseStrategy,
        BuyAndHoldStrategy,
        MACrossoverStrategy,
        RSIStrategy,
        MeanReversionStrategy,
        MomentumStrategy,
        MACDCrossoverStrategy,
        CompositeAlphaStrategy,
        LongShortPortfolioStrategy,
        MLAlphaStrategy,
        RankingAlphaStrategy,
    )
    from .polymarket_strategies import (
        PolymarketArbStrategy,
        PolymarketMeanRevStrategy,
    )

# Lazy import to avoid circular dependency
def _get_strategy_classes():
    from .engine import (
        BuyAndHoldStrategy,
        MACrossoverStrategy,
        RSIStrategy,
        MeanReversionStrategy,
        MomentumStrategy,
        MACDCrossoverStrategy,
        CompositeAlphaStrategy,
        LongShortPortfolioStrategy,
        MLAlphaStrategy,
        RankingAlphaStrategy,
    )
    from .polymarket_strategies import (
        PolymarketArbStrategy,
        PolymarketMeanRevStrategy,
    )
    return {
        'BuyAndHoldStrategy': BuyAndHoldStrategy,
        'MACrossoverStrategy': MACrossoverStrategy,
        'RSIStrategy': RSIStrategy,
        'MeanReversionStrategy': MeanReversionStrategy,
        'MomentumStrategy': MomentumStrategy,
        'MACDCrossoverStrategy': MACDCrossoverStrategy,
        'CompositeAlphaStrategy': CompositeAlphaStrategy,
        'LongShortPortfolioStrategy': LongShortPortfolioStrategy,
        'MLAlphaStrategy': MLAlphaStrategy,
        'RankingAlphaStrategy': RankingAlphaStrategy,
        'PolymarketArbStrategy': PolymarketArbStrategy,
        'PolymarketMeanRevStrategy': PolymarketMeanRevStrategy,
    }

_STRATEGY_CLASSES = None

def _get_strategy_class(name: str):
    global _STRATEGY_CLASSES
    if _STRATEGY_CLASSES is None:
        _STRATEGY_CLASSES = _get_strategy_classes()
    return _STRATEGY_CLASSES[name]


class StrategyType(Enum):
    """Strategy type enum - single source of truth for all strategy metadata."""
    
    BUY_HOLD = ('buy_hold', 'Buy & Hold', 'BuyAndHoldStrategy')
    MA_CROSSOVER = ('ma_crossover', 'Moving Average Crossover', 'MACrossoverStrategy')
    RSI = ('rsi_strategy', 'RSI Strategy', 'RSIStrategy')
    MEAN_REVERSION = ('mean_reversion', 'Mean Reversion (BB)', 'MeanReversionStrategy')
    MOMENTUM = ('momentum', 'Momentum', 'MomentumStrategy')
    MACD_CROSSOVER = ('macd_crossover', 'MACD Crossover', 'MACDCrossoverStrategy')
    COMPOSITE = ('composite', 'Composite Alpha', 'CompositeAlphaStrategy')
    LONG_SHORT = ('long_short', 'Long-Short Portfolio', 'LongShortPortfolioStrategy')
    ML_ALPHA = ('ml_alpha', 'ML Alpha', 'MLAlphaStrategy')
    RANKING_ALPHA = ('ranking_alpha', 'Ranking Alpha', 'RankingAlphaStrategy')
    POLYMARKET_ARB = ('polymarket_arb', 'Polymarket Arb', 'PolymarketArbStrategy')
    POLYMARKET_MEANREV = ('polymarket_meanrev', 'Polymarket Mean Rev', 'PolymarketMeanRevStrategy')
    
    def __init__(self, internal: str, display: str, cls_name: str):
        self.internal = internal
        self.display = display
        self._cls_name = cls_name
    
    @property
    def cls(self):
        return _get_strategy_class(self._cls_name)
    
    @property
    def instance(self):
        """Get a new instance of the strategy."""
        return self.cls()
    
    @classmethod
    def from_internal(cls, internal: str) -> 'StrategyType':
        """Get StrategyType by internal name."""
        for s in cls:
            if s.internal == internal:
                return s
        raise ValueError(f"Unknown internal strategy name: {internal}")
    
    @classmethod
    def from_display(cls, display: str) -> 'StrategyType':
        """Get StrategyType by display name."""
        for s in cls:
            if s.display == display:
                return s
        raise ValueError(f"Unknown display strategy name: {display}")
    
    @classmethod
    def get_all_internal_names(cls) -> list:
        return [s.internal for s in cls]
    
    @classmethod
    def get_all_display_names(cls) -> list:
        return [s.display for s in cls]


# Backwards compatibility exports
STRATEGIES = {s.internal: s.display for s in StrategyType}

_strategy_registry = {}

def get_strategy_instance(display_name: str):
    """Get a strategy instance by display name."""
    # Lazy initialization to avoid circular imports
    if not _strategy_registry:
        for s in StrategyType:
            _strategy_registry[s.display] = s.instance
    return _strategy_registry.get(display_name)

def get_all_strategy_displays() -> list:
    return [s.display for s in StrategyType]
