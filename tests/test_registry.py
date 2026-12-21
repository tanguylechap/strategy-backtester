"""Tests for strategy registry."""

import pytest


class TestStrategyRegistry:
    def test_strategies_has_all_13(self):
        from quant_research.strategies.registry import STRATEGIES
        expected_display = [
            'Buy & Hold',
            'Moving Average Crossover',
            'RSI Strategy',
            'Mean Reversion (BB)',
            'Momentum',
            'MACD Crossover',
            'Composite Alpha',
            'Long-Short Portfolio',
            'ML Alpha',
            'Ranking Alpha',
            'Polymarket Arb',
            'Polymarket Mean Rev',
            'Hull Suite',
        ]
        # STRATEGIES maps internal name -> display name
        assert len(STRATEGIES) == 13
        display_names = list(STRATEGIES.values())
        for d in expected_display:
            assert d in display_names, f"Missing display name: {d}"

    def test_get_strategy_instance_returns_correct_class(self):
        from quant_research.strategies.registry import get_strategy_instance
        from quant_research.strategies.engine import (
            BuyAndHoldStrategy, MACrossoverStrategy, RSIStrategy,
            MeanReversionStrategy, MomentumStrategy, MACDCrossoverStrategy,
            CompositeAlphaStrategy, LongShortPortfolioStrategy,
            MLAlphaStrategy, RankingAlphaStrategy, HullSuiteStrategy,
        )
        from quant_research.strategies.polymarket_strategies import (
            PolymarketArbStrategy, PolymarketMeanRevStrategy,
        )
        mapping = {
            'Buy & Hold': BuyAndHoldStrategy,
            'Moving Average Crossover': MACrossoverStrategy,
            'RSI Strategy': RSIStrategy,
            'Mean Reversion (BB)': MeanReversionStrategy,
            'Momentum': MomentumStrategy,
            'MACD Crossover': MACDCrossoverStrategy,
            'Composite Alpha': CompositeAlphaStrategy,
            'Long-Short Portfolio': LongShortPortfolioStrategy,
            'ML Alpha': MLAlphaStrategy,
            'Ranking Alpha': RankingAlphaStrategy,
            'Polymarket Arb': PolymarketArbStrategy,
            'Polymarket Mean Rev': PolymarketMeanRevStrategy,
            'Hull Suite': HullSuiteStrategy,
        }
        for display_name, expected_class in mapping.items():
            instance = get_strategy_instance(display_name)
            assert instance is not None, f"None for {display_name}"
            assert isinstance(instance, expected_class), (
                f"{display_name}: expected {expected_class.__name__}, got {type(instance).__name__}"
            )

    def test_get_strategy_instance_unknown_returns_none(self):
        from quant_research.strategies.registry import get_strategy_instance
        assert get_strategy_instance("Nonexistent Strategy") is None
        assert get_strategy_instance("") is None

    def test_get_all_strategy_displays(self):
        from quant_research.strategies.registry import get_all_strategy_displays
        displays = get_all_strategy_displays()
        assert len(displays) == 13
        assert 'Buy & Hold' in displays
        assert 'Long-Short Portfolio' in displays
        assert 'Ranking Alpha' in displays
        assert 'Polymarket Arb' in displays
        assert 'Polymarket Mean Rev' in displays
        assert 'Hull Suite' in displays

    def test_strategy_type_enum_from_display(self):
        from quant_research.strategies.registry import StrategyType
        st = StrategyType.from_display('Buy & Hold')
        assert st.internal == 'buy_hold'
        with pytest.raises(ValueError):
            StrategyType.from_display('Fake Strategy')
