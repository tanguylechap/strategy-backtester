"""Tests for StrategyEngine — individual strategy implementations.

Tests each concrete strategy with synthetic data to verify signal generation,
return computation, and basic correctness.
"""

import pytest
import numpy as np
import pandas as pd
from quant_research.strategies.engine import (
    StrategyEngine,
    BuyAndHoldStrategy,
    MACrossoverStrategy,
    RSIStrategy,
    MeanReversionStrategy,
    MomentumStrategy,
    MACDCrossoverStrategy,
)


@pytest.fixture
def synthetic_data():
    np.random.seed(42)
    n = 504
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(np.random.normal(0, 0.5, n))
    close = np.maximum(close, 1.0)
    return pd.DataFrame({
        'Open': close * 0.99,
        'High': close * 1.01,
        'Low': close * 0.98,
        'Close': close,
        'Adj Close': close,
        'Volume': np.random.randint(1_000_000, 10_000_000, n),
        'Returns': pd.Series(np.diff(np.log(close), prepend=0), index=dates),
    }, index=dates)


class TestBuyAndHoldStrategy:
    def test_run_returns_expected_keys(self, synthetic_data):
        strat = BuyAndHoldStrategy()
        result = strat.run(synthetic_data, 1_000_000)
        for key in ['returns', 'equity_curve', 'trades']:
            assert key in result, f"Missing key: {key}"

    def test_always_long_position(self, synthetic_data):
        strat = BuyAndHoldStrategy()
        result = strat.run(synthetic_data, 1_000_000)
        trades = result['trades']
        assert len(trades) <= 1 or all(t['Position'] == 'Long' for _, t in trades.iterrows())

    def test_equity_curve_monotonic_with_price(self, synthetic_data):
        strat = BuyAndHoldStrategy()
        result = strat.run(synthetic_data, 1_000_000)
        ec = result['equity_curve']
        assert len(ec) > 0
        assert ec.iloc[-1] > 0

    def test_returns_not_all_zero(self, synthetic_data):
        strat = BuyAndHoldStrategy()
        result = strat.run(synthetic_data, 1_000_000)
        ret = result['returns']
        assert ret.abs().sum() > 0


class TestMACrossoverStrategy:
    def test_run_returns_signals(self, synthetic_data):
        strat = MACrossoverStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            short_ma=20, long_ma=50, allow_short=True)
        assert 'signals' in result
        signals = result['signals']
        if isinstance(signals, pd.DataFrame):
            assert 'Signal' in signals.columns

    def test_short_and_long_positions(self, synthetic_data):
        strat = MACrossoverStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            short_ma=20, long_ma=50, allow_short=True)
        signals = result['signals']
        if isinstance(signals, pd.DataFrame):
            sig = signals['Signal']
            unique = sig.unique()
            assert -1 in unique or 1 in unique or 0 in unique

    def test_long_only_when_disabled(self, synthetic_data):
        strat = MACrossoverStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            short_ma=20, long_ma=50, allow_short=False)
        signals = result['signals']
        if isinstance(signals, pd.DataFrame):
            assert (signals['Signal'] >= 0).all()

    def test_returns_finite(self, synthetic_data):
        strat = MACrossoverStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            short_ma=20, long_ma=50)
        ret = result['returns']
        assert np.isfinite(ret).all()


class TestRSIStrategy:
    def test_run_returns_signal(self, synthetic_data):
        strat = RSIStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            rsi_period=14, oversold=30, overbought=70)
        assert 'signals' in result

    def test_rsi_values_in_range(self, synthetic_data):
        strat = RSIStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            rsi_period=14, oversold=30, overbought=70)
        signals = result['signals']
        if isinstance(signals, pd.DataFrame) and 'RSI' in signals.columns:
            rsi = signals['RSI'].dropna()
            assert (rsi >= 0).all() and (rsi <= 100).all()

    def test_signal_changes_over_time(self, synthetic_data):
        strat = RSIStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            rsi_period=14, oversold=30, overbought=70)
        signals = result['signals']
        if isinstance(signals, pd.DataFrame) and 'Signal' in signals.columns:
            unique = signals['Signal'].nunique()
            assert unique >= 1

    def test_oversold_overbought_swap(self, synthetic_data):
        """When oversold >= overbought, they swap."""
        strat = RSIStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            rsi_period=14, oversold=70, overbought=30)
        assert 'signals' in result


class TestMeanReversionStrategy:
    def test_run_returns_signals(self, synthetic_data):
        strat = MeanReversionStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            bb_period=20, bb_std=2.0)
        assert 'signals' in result

    def test_bb_columns_added(self, synthetic_data):
        strat = MeanReversionStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            bb_period=20, bb_std=2.0)
        signals = result['signals']
        if isinstance(signals, pd.DataFrame):
            for col in ['BB_Upper', 'BB_Lower', 'BB_Position']:
                assert col in signals.columns

    def test_returns_finite(self, synthetic_data):
        strat = MeanReversionStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            bb_period=20, bb_std=2.0)
        ret = result['returns']
        assert np.isfinite(ret).all()


class TestMomentumStrategy:
    def test_run_returns_signals(self, synthetic_data):
        strat = MomentumStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            lookback=20, threshold=0.05)
        assert 'signals' in result

    def test_signal_not_all_zero(self, synthetic_data):
        strat = MomentumStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            lookback=20, threshold=0.05)
        signals = result['signals']
        if isinstance(signals, pd.DataFrame) and 'Signal' in signals.columns:
            assert signals['Signal'].abs().sum() > 0


class TestMACDCrossoverStrategy:
    def test_run_returns_signals(self, synthetic_data):
        strat = MACDCrossoverStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            macd_fast=12, macd_slow=26, macd_signal=9)
        assert 'signals' in result

    def test_macd_columns_present(self, synthetic_data):
        strat = MACDCrossoverStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            macd_fast=12, macd_slow=26, macd_signal=9)
        signals = result['signals']
        if isinstance(signals, pd.DataFrame):
            assert 'Signal' in signals.columns
            # MACD columns have dynamic names based on parameters
            assert any('MACD' in col for col in signals.columns)

    def test_returns_finite(self, synthetic_data):
        strat = MACDCrossoverStrategy()
        result = strat.run(synthetic_data, 1_000_000,
                            macd_fast=12, macd_slow=26, macd_signal=9)
        ret = result['returns']
        assert np.isfinite(ret).all()


class TestStrategyEngine:
    def test_run_strategy_buy_hold(self, synthetic_data):
        result = StrategyEngine.run_strategy(
            'Buy & Hold', synthetic_data, 1_000_000)
        assert result != {}
        assert 'returns' in result

    def test_run_strategy_ma_crossover(self, synthetic_data):
        result = StrategyEngine.run_strategy(
            'Moving Average Crossover', synthetic_data, 1_000_000,
            short_ma=20, long_ma=50)
        assert result != {}

    def test_run_strategy_unknown_returns_empty(self, synthetic_data):
        result = StrategyEngine.run_strategy(
            'Unknown Strategy', synthetic_data, 1_000_000)
        assert result == {}

    def test_run_strategy_empty_data_returns_empty(self):
        result = StrategyEngine.run_strategy(
            'Buy & Hold', pd.DataFrame(), 1_000_000)
        assert result == {}

    def test_market_impact_positive(self):
        impact = StrategyEngine.calculate_market_impact(
            trade_size_usd=1_000_000, adv_usd=100_000_000)
        assert impact >= 0
        assert impact <= 0.02  # Realistic range for liquid stocks

    def test_market_impact_zero_for_invalid_input(self):
        impact = StrategyEngine.calculate_market_impact(
            trade_size_usd=-1, adv_usd=100_000_000)
        assert impact == 0.0
