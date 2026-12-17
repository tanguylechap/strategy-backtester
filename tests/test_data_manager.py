"""Tests for DataManager — data fetching, indicators, validation.

Uses synthetic data where possible to avoid network dependencies.
"""

import pytest
import numpy as np
import pandas as pd
from quant_research.data.manager import DataManager
from quant_research import config

ta_skip = pytest.mark.skipif(not config.TA_AVAILABLE, reason="pandas_ta not installed")


@pytest.fixture
def synthetic_ohlcv():
    np.random.seed(42)
    n = 504
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    close = 100 + np.cumsum(np.random.normal(0, 0.5, n))
    return pd.DataFrame({
        'Open': close - np.random.uniform(0, 0.5, n),
        'High': close + np.random.uniform(0, 0.5, n),
        'Low': close - np.random.uniform(0, 0.5, n),
        'Close': close,
        'Adj Close': close,
        'Volume': np.random.randint(1_000_000, 10_000_000, n),
    }, index=dates)


class TestDataManagerAddIndicators:
    def test_empty_indicators_returns_data_unchanged(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, [], verbose=False)
        assert list(result.columns) == list(synthetic_ohlcv.columns)
        assert len(result) == len(synthetic_ohlcv)

    @ta_skip
    def test_sma_indicators_added(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, ['SMA'], verbose=False)
        assert 'SMA_20' in result.columns
        assert 'SMA_50' in result.columns
        assert not result['SMA_20'].isna().all()

    @ta_skip
    def test_ema_indicators_added(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, ['EMA'], verbose=False)
        assert 'EMA_12' in result.columns
        assert 'EMA_26' in result.columns

    @ta_skip
    def test_rsi_indicator_added(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, ['RSI'], verbose=False)
        assert 'RSI' in result.columns
        valid = result['RSI'].dropna()
        assert len(valid) > 0
        assert valid.between(0, 100).all()

    @ta_skip
    def test_macd_indicator_added(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, ['MACD'], verbose=False)
        assert 'MACD' in result.columns
        assert 'MACD_Signal' in result.columns

    @ta_skip
    def test_bb_indicator_added(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, ['BB'], verbose=False,
                                            bb_period=20, bb_std=2.0)
        assert 'BB_Upper' in result.columns
        assert 'BB_Middle' in result.columns
        assert 'BB_Lower' in result.columns

    @ta_skip
    def test_multiple_indicators_at_once(self, synthetic_ohlcv):
        result = DataManager.add_indicators(
            synthetic_ohlcv, ['SMA', 'RSI', 'MACD'], verbose=False)
        for col in ['SMA_20', 'SMA_50', 'RSI', 'MACD', 'MACD_Signal']:
            assert col in result.columns

    @ta_skip
    def test_atr_indicator_added(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, ['ATR'], verbose=False)
        assert 'ATR' in result.columns
        valid = result['ATR'].dropna()
        assert len(valid) > 0
        assert (valid >= 0).all()

    @ta_skip
    def test_vwap_indicator_added(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, ['VWAP'], verbose=False)
        assert 'VWAP' in result.columns

    @ta_skip
    def test_indicators_not_nan_for_most_rows(self, synthetic_ohlcv):
        result = DataManager.add_indicators(synthetic_ohlcv, ['SMA', 'RSI', 'BB'], verbose=False)
        tail = result.iloc[100:]
        for col in ['SMA_20', 'RSI', 'BB_Upper']:
            assert tail[col].notna().sum() >= len(tail) * 0.9, f"{col} has too many NaNs"

    @ta_skip
    def test_all_indicators_specified(self, synthetic_ohlcv):
        all_indicators = ['SMA', 'EMA', 'RSI', 'MACD', 'BB', 'ATR', 'VWAP', 'OBV']
        result = DataManager.add_indicators(synthetic_ohlcv, all_indicators, verbose=False)
        for ind in all_indicators:
            if ind == 'OBV':
                assert 'OBV' in result.columns


class TestDataManagerValidateAndClean:
    def test_clean_data_passes_through(self, synthetic_ohlcv):
        df = synthetic_ohlcv.copy()
        df['Returns'] = df['Adj Close'].pct_change()
        result = DataManager.validate_and_clean(df, 'TEST', verbose=False)
        assert len(result) > 0

    def test_zero_volume_rows_removed(self):
        np.random.seed(42)
        dates = pd.date_range("2020-01-01", periods=200, freq="B")
        df = pd.DataFrame({
            'Adj Close': 100 + np.cumsum(np.random.normal(0, 0.5, 200)),
            'Volume': [0] * 50 + [1_000_000] * 150,
        }, index=dates)
        df['Returns'] = df['Adj Close'].pct_change()
        result = DataManager.validate_and_clean(df, 'TEST', verbose=False)
        assert len(result) <= 150

    def test_extreme_returns_capped(self):
        np.random.seed(42)
        dates = pd.date_range("2020-01-01", periods=200, freq="B")
        close = 100 + np.cumsum(np.random.normal(0, 1, 200))
        returns = close / np.roll(close, 1) - 1
        returns[0] = 0
        returns[50] = 5.0  # extreme return
        close = 100 * (1 + returns).cumprod()
        df = pd.DataFrame({'Adj Close': close, 'Volume': 1_000_000}, index=dates)
        df['Returns'] = returns
        result = DataManager.validate_and_clean(df, 'TEST', verbose=False, max_return_cap=0.5)
        assert abs(result['Returns'].iloc[50]) <= 0.5

    def test_empty_df_returns_empty(self):
        result = DataManager.validate_and_clean(pd.DataFrame(), 'TEST', verbose=False)
        assert result.empty

    def test_no_volume_column_keeps_all_rows(self):
        np.random.seed(42)
        dates = pd.date_range("2020-01-01", periods=100, freq="B")
        df = pd.DataFrame({
            'Adj Close': 100 + np.cumsum(np.random.normal(0, 0.5, 100)),
            'Returns': np.random.normal(0.001, 0.01, 100),
        }, index=dates)
        result = DataManager.validate_and_clean(df, 'TEST', verbose=False)
        assert len(result) == len(df)
