"""Data fetching, caching, indicator addition, and validation."""
import os
import sys
import hashlib
import json
import traceback
import logging
import numpy as np
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any

from .. import config
from .features import FeatureEngineer

CACHE_VERSION = 1

logger = logging.getLogger(__name__)

# Try to import pandas_ta - use local variable, config flag is read-only
try:
    import pandas_ta as ta
except ImportError:
    try:
        import pandas_ta_classic as ta
    except ImportError:
        ta = None

# Helper function (unchanged)
def _date_to_str(dt):
    """Convert datetime or date object to YYYY-MM-DD string."""
    if isinstance(dt, (datetime, pd.Timestamp)):
        return dt.strftime('%Y-%m-%d')
    if isinstance(dt, str):
        return dt
    if hasattr(dt, 'strftime'):
        return dt.strftime('%Y-%m-%d')
    return str(dt)


class DataManager:
    """Handles all data operations with robust error handling and consistency.

    Can be instantiated with a custom cache directory.
    The static methods delegate to the module-level ``default_manager`` instance,
    so existing code continues to work unchanged.
    """

    def __init__(self, cache_dir: str = "cache"):
        if not os.path.isabs(cache_dir):
            cache_dir = os.path.abspath(cache_dir)
        self.cache_dir = cache_dir

    # ---- Cache path helper ----
    def _get_cache_path(self, ticker: str, start_date: str, end_date: str,
                        max_return_cap: float = 0.5, is_index: bool = False) -> str:
        os.makedirs(self.cache_dir, exist_ok=True)
        safe_ticker = ticker.replace('/', '_').replace('\\', '_')
        param_str = f"{CACHE_VERSION}_{max_return_cap}_{is_index}"
        param_tag = hashlib.md5(param_str.encode()).hexdigest()[:8]
        filename = f"{safe_ticker}_{start_date}_{end_date}_{param_tag}.parquet"
        cache_path = os.path.join(self.cache_dir, filename)
        # Clean up orphaned .pkl from pickle→Parquet migration
        old_pkl = cache_path.replace('.parquet', '.pkl')
        if os.path.isfile(old_pkl):
            try:
                os.remove(old_pkl)
            except OSError:
                pass
        return cache_path

    # =================================================================
    #  GENERIC FETCH – used by all three public fetch methods
    # =================================================================
    def _fetch_data(self, ticker: str, start_date, end_date,
                    use_cache: bool = True, verbose: bool = True,
                    max_return_cap: float = 0.5,
                    is_index: bool = False) -> pd.DataFrame:
        """
        Core fetch logic shared by stock, benchmark, and index data.

        Parameters
        ----------
        is_index : bool
            If True, Volume is forced to 0 to avoid validation issues,
            and Dollar_Volume / ADV are set to NaN (replicating the
            original `fetch_index_data` behaviour exactly).
        """
        # Custom exception for data fetch errors
        class DataFetchError(Exception):
            pass

        start_ts = pd.to_datetime(start_date, errors='coerce')
        end_ts = pd.to_datetime(end_date, errors='coerce')
        if pd.isna(start_ts) or pd.isna(end_ts):
            if verbose:
                logger.warning("Invalid start or end date for %s: start=%s, end=%s", ticker, start_date, end_date)
            return pd.DataFrame()

        now = pd.Timestamp.now(tz=end_ts.tz if end_ts.tz is not None else None)
        if end_ts > now:
            end_ts = now
        start_date_str = start_ts.strftime('%Y-%m-%d')
        end_date_str = end_ts.strftime('%Y-%m-%d')

        # 1. Cache
        if use_cache:
            cache_path = self._get_cache_path(ticker, start_date_str, end_date_str,
                                              max_return_cap, is_index)
            if os.path.exists(cache_path):
                try:
                    df = pd.read_parquet(cache_path)
                    # Validate cached data
                    required_cols = {'Adj Close', 'Volume', 'Returns', 'Log_Returns', 'Dollar_Volume', 'ADV_dollar'}
                    if not required_cols.issubset(df.columns):
                        if verbose:
                            logger.warning("Cache schema mismatch for %s: missing %s. Re-downloading.", ticker, required_cols - set(df.columns))
                    elif df.empty:
                        if verbose:
                            logger.warning("Empty cache for %s. Re-downloading.", ticker)
                    elif df.index.tz is not None:
                        if verbose:
                            logger.warning("Cache has tz-aware index for %s. Re-downloading.", ticker)
                    else:
                        if verbose:
                            logger.info("Loaded %s from cache (%d trading days)", ticker, len(df))
                        return df
                except Exception as e:
                    if verbose:
                        logger.warning("Failed to load cache for %s: %s. Re-downloading.", ticker, e)

        # 2. Download
        try:
            ticker_obj = yf.Ticker(ticker)
            df = ticker_obj.history(start=start_date_str, end=end_date_str, auto_adjust=True)
            if df is None:
                raise ValueError("Ticker.history() returned None")
            if len(df) == 0:
                raise ValueError("Empty data from Ticker.history()")
        except Exception as e:
            logger.error("ERROR in %s with start='%s', end='%s': %s", ticker, start_date_str, end_date_str, e)
            try:
                logger.warning("Retrying with yf.download (multi_level_index=False)...")
                df = yf.download(ticker, start=start_date_str, end=end_date_str,
                                 progress=False, auto_adjust=True,
                                 multi_level_index=False)
                if df is None or len(df) == 0:
                    raise ValueError("Empty data from yf.download")
            except Exception as e2:
                logger.warning("Fallback also failed: %s", e2)
                raise DataFetchError(f"Failed to fetch {ticker}") from e2

        # 3. Clean columns & index
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            if verbose:
                logger.info("Flattened MultiIndex columns for %s", ticker)

        df = df[~df.index.duplicated()].copy()
        if df.index.tz is not None:
            df.index = df.index.tz_convert('UTC').tz_localize(None)

        # 4. Ensure Adj Close
        if 'Adj Close' not in df.columns:
            if 'Close' in df.columns:
                if verbose:
                    logger.warning("'Adj Close' not found for %s. Using 'Close'.", ticker)
                df['Adj Close'] = df['Close']
            else:
                logger.error("No 'Close' column for %s. Columns: %s", ticker, list(df.columns))
                raise DataFetchError(f"No 'Close' column for {ticker}")

        # 5. Returns
        df['Returns'] = df['Adj Close'].pct_change()
        df['Log_Returns'] = np.log(df['Adj Close'] / df['Adj Close'].shift(1))

        # 6. Volume (different for indices – exactly replicating original code)
        if is_index:
            # Indices have no meaningful Volume – force to 0 to avoid validation issues
            df['Volume'] = 0
            df['Dollar_Volume'] = np.nan
            df['ADV_dollar'] = np.nan
        else:
            if 'Volume' in df.columns:
                df['Dollar_Volume'] = df['Volume'] * df['Adj Close']
                # Shift(1): today's full-day volume is not known until the
                # close; ADV must be computable at market open point-in-time.
                df['ADV_dollar'] = df['Dollar_Volume'].rolling(
                    window=252, min_periods=20).mean().shift(1)
            else:
                df['Dollar_Volume'] = np.nan
                df['ADV_dollar'] = np.nan

        # 7. Validation
        df = self._validate_and_clean(df, ticker, verbose, max_return_cap)

        # 8. Cache the result
        if use_cache and not df.empty:
            try:
                df.to_parquet(cache_path)
                if verbose:
                    logger.info("Cached %s (%d trading days)", ticker, len(df))
            except Exception as e:
                if verbose:
                    logger.warning("Failed to cache %s: %s", ticker, e)

        if verbose:
            logger.info("Data fetched: %s (%d trading days)", ticker, len(df))
        return df

    # =================================================================
    #  Private instance methods – thin wrappers around _fetch_data
    # =================================================================
    def _fetch_stock_data(self, ticker: str, start_date, end_date,
                          use_cache: bool = True, verbose: bool = True,
                          max_return_cap: float = 0.5) -> pd.DataFrame:
        return self._fetch_data(ticker, start_date, end_date, use_cache, verbose,
                                max_return_cap, is_index=False)

    def _fetch_benchmark_data(self, benchmark_ticker: str, start_date, end_date,
                              use_cache: bool = True, verbose: bool = True,
                              max_return_cap: float = 0.5) -> pd.DataFrame:
        return self._fetch_data(benchmark_ticker, start_date, end_date, use_cache, verbose,
                                max_return_cap, is_index=False)

    def _fetch_index_data(self, ticker: str, start_date, end_date,
                          use_cache: bool = True, verbose: bool = True,
                          max_return_cap: float = 0.5) -> pd.DataFrame:
        return self._fetch_data(ticker, start_date, end_date, use_cache, verbose,
                                max_return_cap, is_index=True)

    # =================================================================
    #  Other data methods (French factors, VIX, fundamentals, intraday)
    # =================================================================
    def _fetch_french_factors(self, start_date: str, end_date: str) -> pd.DataFrame:
        try:
            from pandas_datareader import DataReader
            from pandas_datareader._utils import RemoteDataError
        except ImportError as e:
            logger.warning("pandas_datareader not installed. Run: pip install pandas-datareader")
            logger.warning("Factor analysis (risk attribution, factor exposures) will be unavailable.")
            return pd.DataFrame()
        except Exception as e:
            logger.warning("pandas_datareader import failed due to a library error: %s", e)
            logger.warning("This is likely a version conflict. Try: pip install --upgrade pandas-datareader")
            logger.warning("Factor analysis will be skipped.")
            return pd.DataFrame()

        # Try multiple sources in order
        sources = [
            ('F-F_Research_Data_5_Factors_2x3_daily', 'famafrench'),
            ('F-F_Research_Data_Factors_daily', 'famafrench'),  # 3-factor fallback
        ]
        
        for dataset, source in sources:
            try:
                ff = DataReader(dataset, source, start=start_date, end=end_date)
                df = ff[0].copy()
                df = df / 100
                # Normalize ALL column names to snake_case
                rename_map = {
                    'Mkt-RF': 'mkt_rf', 'Mkt_RF': 'mkt_rf',
                    'SMB': 'smb', 'HML': 'hml', 'RMW': 'rmw', 'CMA': 'cma', 'RF': 'rf'
                }
                df = df.rename(columns=rename_map)
                return df
            except RemoteDataError as e:
                logger.warning("French factors source %s failed (RemoteDataError): %s", dataset, e)
                continue
            except Exception as e:
                logger.warning("French factors source %s failed: %s", dataset, e)
                continue
        
        logger.error("All French factor sources failed")
        return pd.DataFrame()

    def _fetch_vix_data(self, start_date, end_date, use_cache=True, verbose=True,
                        max_return_cap: float = 0.5):
        return self._fetch_index_data('^VIX', start_date, end_date, use_cache, verbose,
                                      max_return_cap=max_return_cap)

    def _fetch_fundamentals(self, ticker: str, freq: str = 'annual') -> Dict[str, pd.DataFrame]:
        try:
            t = yf.Ticker(ticker)
            if freq == 'annual':
                inc = t.financials
                bal = t.balance_sheet
                cf = t.cashflow
            else:
                inc = t.quarterly_financials
                bal = t.quarterly_balance_sheet
                cf = t.quarterly_cashflow
            return {'income': inc, 'balance': bal, 'cashflow': cf}
        except Exception as e:
            logger.warning("Could not fetch fundamentals for %s: %s", ticker, e)
            return {}

    def _fetch_intraday_data(self, ticker: str, interval: str = '1m', period: str = '5d') -> pd.DataFrame:
        cache_path = self._get_intraday_cache_path(ticker, interval, period)
        if os.path.exists(cache_path):
            try:
                df = pd.read_parquet(cache_path)
                logger.info("Loaded %s intraday from cache (%d rows)", ticker, len(df))
                return df
            except Exception as e:
                logger.warning("Failed to load intraday cache for %s: %s. Re-downloading.", ticker, e)

        try:
            t = yf.Ticker(ticker)
            df = t.history(interval=interval, period=period)
            if df.empty:
                logger.warning("No intraday data for %s", ticker)
                return pd.DataFrame()
            if df.index.tz is not None:
                df.index = df.index.tz_convert('UTC').tz_localize(None)
            df.to_parquet(cache_path)
            logger.info("Cached %s intraday (%d rows)", ticker, len(df))
            return df
        except Exception as e:
            logger.error("Error fetching intraday data for %s: %s", ticker, e)
            return pd.DataFrame()

    def _get_intraday_cache_path(self, ticker: str, interval: str, period: str) -> str:
        os.makedirs(self.cache_dir, exist_ok=True)
        safe_ticker = ticker.replace('/', '_').replace('\\', '_')
        filename = f"{safe_ticker}_{interval}_{period}_intraday.parquet"
        cache_path = os.path.join(self.cache_dir, filename)
        # Clean up orphaned .pkl from pickle→Parquet migration
        old_pkl = cache_path.replace('.parquet', '.pkl')
        if os.path.isfile(old_pkl):
            try:
                os.remove(old_pkl)
            except OSError:
                pass
        return cache_path

    # =================================================================
    #  Validation & indicators
    # =================================================================
    def _validate_and_clean(self, df: pd.DataFrame, ticker: str, verbose: bool = True,
                            max_return_cap: float = 0.5) -> pd.DataFrame:
        if df.empty:
            return df
        df = df.copy()

        if 'Volume' in df.columns:
            non_zero_vol = (df['Volume'] > 0).sum()
            total_rows = len(df)
            if non_zero_vol > 0 and non_zero_vol >= total_rows * 0.1:
                zero_vol = total_rows - non_zero_vol
                if zero_vol > 0:
                    if verbose:
                        logger.info("%s: removing %d zero-volume rows", ticker, zero_vol)
                    df = df[df['Volume'] > 0]
            else:
                if verbose and non_zero_vol == 0:
                    logger.info("%s: index data (no volume) - keeping all %d rows", ticker, len(df))
        else:
            if verbose:
                logger.info("%s: no Volume column - keeping all %d rows", ticker, len(df))

        if 'Returns' in df.columns and max_return_cap is not None and max_return_cap > 0:
            cap = max_return_cap
            extreme = (df['Returns'].abs() > cap).sum()
            if extreme > 0:
                if verbose:
                    logger.info("%s: %d extreme returns >%d%% - capping to ±%d%%",
                               ticker, extreme, int(cap * 100), int(cap * 100))
                df['Returns'] = df['Returns'].clip(-cap, cap)
                if 'Log_Returns' in df.columns:
                    df['Log_Returns'] = np.log1p(df['Returns'])

        full_range = pd.date_range(df.index.min(), df.index.max(), freq='D')
        missing = full_range.difference(df.index)
        if len(missing) > 0:
            if verbose:
                logger.info("%s: %d missing calendar days (normal for weekends/holidays)",
                           ticker, len(missing))

        return df

    def _add_indicators(self, data: pd.DataFrame, indicators: List[str],
                        macd_fast: int = 12, macd_slow: int = 26, macd_signal: int = 9,
                        bb_period: int = 20, bb_std: float = 2.0,
                        verbose: bool = True) -> pd.DataFrame:
        engineer = FeatureEngineer()
        return engineer.add_indicators(data, indicators,
                                       macd_fast=macd_fast,
                                       macd_slow=macd_slow,
                                       macd_signal=macd_signal,
                                       bb_period=bb_period,
                                       bb_std=bb_std,
                                       verbose=verbose)

    # =================================================================
    #  Static wrappers – keep the original public API unchanged
    # =================================================================
    @staticmethod
    def fetch_stock_data(ticker: str, start_date, end_date,
                         use_cache: bool = True, verbose: bool = True,
                         max_return_cap: float = 0.5) -> pd.DataFrame:
        return default_manager._fetch_stock_data(ticker, start_date, end_date,
                                                  use_cache, verbose, max_return_cap)

    @staticmethod
    def fetch_benchmark_data(benchmark_ticker: str, start_date, end_date,
                             use_cache: bool = True, verbose: bool = True,
                             max_return_cap: float = 0.5) -> pd.DataFrame:
        return default_manager._fetch_benchmark_data(benchmark_ticker, start_date, end_date,
                                                      use_cache, verbose, max_return_cap)

    @staticmethod
    def fetch_french_factors(start_date: str, end_date: str) -> pd.DataFrame:
        return default_manager._fetch_french_factors(start_date, end_date)

    @staticmethod
    def fetch_vix_data(start_date, end_date, use_cache=True, verbose=True,
                       max_return_cap: float = 0.5):
        return default_manager._fetch_vix_data(start_date, end_date, use_cache, verbose, max_return_cap)

    @staticmethod
    def fetch_index_data(ticker: str, start_date, end_date,
                         use_cache: bool = True, verbose: bool = True,
                         max_return_cap: float = 0.5) -> pd.DataFrame:
        return default_manager._fetch_index_data(ticker, start_date, end_date,
                                                  use_cache, verbose, max_return_cap)

    @staticmethod
    def fetch_fundamentals(ticker: str, freq: str = 'annual') -> Dict[str, pd.DataFrame]:
        return default_manager._fetch_fundamentals(ticker, freq)

    @staticmethod
    def fetch_intraday_data(ticker: str, interval: str = '1m', period: str = '5d') -> pd.DataFrame:
        return default_manager._fetch_intraday_data(ticker, interval, period)

    @staticmethod
    def validate_and_clean(df: pd.DataFrame, ticker: str, verbose: bool = True,
                           max_return_cap: float = 0.5) -> pd.DataFrame:
        return default_manager._validate_and_clean(df, ticker, verbose, max_return_cap)

    @staticmethod
    def add_indicators(data: pd.DataFrame, indicators: List[str],
                       macd_fast: int = 12, macd_slow: int = 26, macd_signal: int = 9,
                       bb_period: int = 20, bb_std: float = 2.0,
                       verbose: bool = True) -> pd.DataFrame:
        return default_manager._add_indicators(data, indicators,
                                                macd_fast=macd_fast,
                                                macd_slow=macd_slow,
                                                macd_signal=macd_signal,
                                                bb_period=bb_period,
                                                bb_std=bb_std,
                                                verbose=verbose)



# Default instance used by all static wrappers
default_manager = DataManager()