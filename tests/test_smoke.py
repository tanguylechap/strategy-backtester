"""Quick smoke tests to verify the package imports and basic execution."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


class TestImports:
    """Verify that all subpackages import correctly."""

    def test_config(self):
        from quant_research.config import TA_AVAILABLE
        assert isinstance(TA_AVAILABLE, bool)

    def test_data_manager(self):
        from quant_research.data.manager import DataManager
        dm = DataManager()
        assert dm is not None

    def test_strategy_engine(self):
        from quant_research.strategies.engine import StrategyEngine
        assert hasattr(StrategyEngine, "STRATEGIES")

    def test_backtest_runner(self):
        from quant_research.backtesting.runner import BacktestRunner
        assert BacktestRunner is not None

    def test_analytics(self):
        from quant_research.analytics.engine import AnalyticsEngine
        assert AnalyticsEngine is not None

    def test_alpha(self):
        from quant_research.alpha.ml_generator import MLAlphaGenerator
        assert MLAlphaGenerator is not None

    def test_visualization(self):
        from quant_research.visualization.engine import VisualizationEngine
        assert VisualizationEngine is not None

    def test_core_imports(self):
        """Core package imports work."""
        from quant_research.data.manager import DataManager
        from quant_research.backtesting.runner import BacktestRunner
        from quant_research.strategies.engine import StrategyEngine
        assert DataManager is not None
        assert BacktestRunner is not None
        assert StrategyEngine is not None

    def test_strategies_package(self):
        from quant_research.strategies.engine import (
            BuyAndHoldStrategy, MACrossoverStrategy, RSIStrategy,
            MeanReversionStrategy, MomentumStrategy, MACDCrossoverStrategy,
            CompositeAlphaStrategy, LongShortPortfolioStrategy,
            MLAlphaStrategy, RankingAlphaStrategy,
        )
        assert BuyAndHoldStrategy is not None


class TestSmokeRun:
    """Minimal execution test."""

    def test_buy_and_hold(self):
        from quant_research.backtesting.runner import BacktestRunner
        from quant_research.data.manager import DataManager

        dates = pd.date_range("2022-01-01", "2023-12-31", freq="B")
        n = len(dates)
        prices = 100 + np.cumsum(np.random.randn(n) * 0.5)
        returns = pd.Series(prices).pct_change().fillna(0).values
        df = pd.DataFrame({
            "Adj Close": prices,
            "Open": 100 + np.cumsum(np.random.randn(n) * 0.5),
            "High": 100 + np.cumsum(np.random.randn(n) * 0.5),
            "Low": 100 + np.cumsum(np.random.randn(n) * 0.5),
            "Close": 100 + np.cumsum(np.random.randn(n) * 0.5),
            "Volume": np.random.randint(1_000_000, 10_000_000, n),
            "Returns": returns,
        }, index=dates)

        runner = BacktestRunner()
        result = runner.run(
            strategy="Buy & Hold",
            tickers=["SPY"],
            data_dict={"SPY": df},
            capital=100000,
            params={},
            regimes_dict={},
            benchmark_data=None,
            factor_data=None,
            composite_signal=None,
        )

        assert "results_dict" in result
        assert "raw_returns" in result
        assert isinstance(result["results_dict"], dict)
        assert len(result["raw_returns"]) > 0
        for ticker, rd in result["results_dict"].items():
            assert "metrics" in rd
            assert "results" in rd
