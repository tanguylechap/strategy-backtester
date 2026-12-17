"""Unified feature engineering – basic indicators and advanced ML features."""
import logging
import numpy as np
import pandas as pd
from typing import List
from .. import config

# Try to import pandas_ta (for basic indicators)
try:
    import pandas_ta as ta
except ImportError:
    try:
        import pandas_ta_classic as ta
    except ImportError:
        ta = None

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Central place for adding technical indicators and ML features to a DataFrame.

    All methods work on a copy of the input DataFrame, so the caller's data
    is never modified.
    """

    @staticmethod
    def cross_sectional_normalize(long_df: pd.DataFrame) -> pd.DataFrame:
        """Z-score normalize each feature across tickers per date.

        Expects a long-format DataFrame with a MultiIndex (date, ticker)
        and numeric feature columns. Returns same shape with normalized values.
        """
        if long_df.index.nlevels < 2:
            return long_df
        try:
            date_level = long_df.index.names.index('date')
        except ValueError:
            date_level = 0
            for i, name in enumerate(long_df.index.names):
                if name is not None and 'date' in str(name).lower():
                    date_level = i
                    break
        numeric = long_df.select_dtypes(include='number')
        grouped = numeric.groupby(level=date_level)
        std_ = grouped.transform('std').replace(0, float('nan'))
        normalized = (numeric - grouped.transform('mean')) / std_
        result = long_df.copy()
        result[numeric.columns] = normalized.fillna(0)
        return result

    def add_indicators(self, data: pd.DataFrame, indicators: List[str],
                       macd_fast: int = 12, macd_slow: int = 26,
                       macd_signal: int = 9, bb_period: int = 20,
                       bb_std: float = 2.0, verbose: bool = True) -> pd.DataFrame:
        """Basic TA indicators (same as the original DataManager.add_indicators)."""
        if data.empty or not config.TA_AVAILABLE or ta is None:
            if not config.TA_AVAILABLE and verbose:
                logger.warning("pandas_ta not installed – skipping indicators.")
            return data

        df = data.copy()

        required_columns = {
            'VWAP': ['Volume', 'High', 'Low', 'Close'],
            'OBV':  ['Volume', 'Close'],
            'Stoch': ['High', 'Low', 'Adj Close'],
            'CCI':  ['High', 'Low', 'Adj Close'],
            'ADX':  ['High', 'Low', 'Adj Close'],
            'MFI':  ['High', 'Low', 'Adj Close', 'Volume'],
            'ATR':  ['High', 'Low', 'Adj Close'],
        }

        indicator_groups = {
            'SMA': ['SMA_20', 'SMA_50'],
            'EMA': ['EMA_12', 'EMA_26'],
        }

        indicator_functions = {
            'SMA_20': lambda d: ta.sma(d['Adj Close'], length=20),
            'SMA_50': lambda d: ta.sma(d['Adj Close'], length=50),
            'EMA_12': lambda d: ta.ema(d['Adj Close'], length=12),
            'EMA_26': lambda d: ta.ema(d['Adj Close'], length=26),
            'RSI':    lambda d: ta.rsi(d['Adj Close'], length=14),
            'MACD':   lambda d, f=macd_fast, s=macd_slow, sig=macd_signal: ta.macd(
                d['Adj Close'], fast=f, slow=s, signal=sig),
            'BB':     lambda d: ta.bbands(d['Adj Close'], length=bb_period,
                                           std=bb_std),
            'ATR':    lambda d: ta.atr(d['High'], d['Low'], d['Adj Close'],
                                       length=14),
            'VWAP':   lambda d: (
                (d['Volume'] * (d['High'] + d['Low'] + d['Close']) / 3)
                .rolling(14, min_periods=1).sum()
                / d['Volume'].rolling(14, min_periods=1).sum()),
            'OBV':    lambda d: ta.obv(d['Close'], d['Volume']),
            'Stoch':  lambda d: ta.stoch(d['High'], d['Low'], d['Adj Close'],
                                         k=14, d=3),
            'CCI':    lambda d: ta.cci(d['High'], d['Low'], d['Adj Close'],
                                       length=20),
            'ADX':    lambda d: ta.adx(d['High'], d['Low'], d['Adj Close'],
                                       length=14),
            'MFI':    lambda d: ta.mfi(d['High'], d['Low'], d['Adj Close'],
                                       d['Volume'], length=14),
        }

        for indicator in indicators:
            # Expand grouped indicators (e.g., 'SMA' -> ['SMA_20', 'SMA_50'])
            sub_indicators = indicator_groups.get(indicator, [indicator])
            for ind in sub_indicators:
                if ind not in indicator_functions:
                    if verbose:
                        logger.warning("Indicator %s not recognized", ind)
                    continue

                req = required_columns.get(ind, ['Adj Close'])
                missing = [col for col in req if col not in df.columns]
                if missing:
                    if verbose:
                        logger.warning("Cannot add %s: missing columns %s", ind, missing)
                    continue

                try:
                    result = indicator_functions[ind](df)
                    if isinstance(result, pd.DataFrame):
                        for col in result.columns:
                            df[col] = result[col]
                    elif isinstance(result, pd.Series):
                        df[ind] = result

                    # Normalize column names from pandas-ta-classic to match
                    # the naming convention used by the original pandas_ta
                    col_map = {}
                    if ind == 'MACD':
                        for c in df.columns:
                            if c.startswith('MACD_') and 'h_' not in c and 's_' not in c:
                                col_map[c] = 'MACD'
                            elif c.startswith('MACDh_'):
                                col_map[c] = 'MACD_Hist'
                            elif c.startswith('MACDs_'):
                                col_map[c] = 'MACD_Signal'
                    elif ind == 'BB':
                        for c in df.columns:
                            if c.startswith('BBL_'):
                                col_map[c] = 'BB_Lower'
                            elif c.startswith('BBM_'):
                                col_map[c] = 'BB_Middle'
                            elif c.startswith('BBU_'):
                                col_map[c] = 'BB_Upper'
                            elif c.startswith('BBB_'):
                                col_map[c] = 'BB_Bandwidth'
                            elif c.startswith('BBP_'):
                                col_map[c] = 'BB_Percent'
                    if col_map:
                        df.rename(columns=col_map, inplace=True)
                except Exception as e:
                    if verbose:
                        logger.warning("Could not add indicator %s: %s", ind, e)

        return df

    def add_technical_features(self, df: pd.DataFrame,
                               factors: pd.DataFrame = None,
                               vol_window: int = 20) -> None:
        """
        Add all ML features to ``df`` **in place**.

        This method reproduces exactly the logic that was in
        ``MLAlphaGenerator._add_technical_features``.
        """
        # --- Volatility features ---
        if 'Returns' in df.columns:
            vol = df['Returns'].rolling(vol_window, min_periods=5).std()
            df['delta_vol_5d']     = vol.diff(5)
            df['delta_vol_5d_pct'] = (vol.pct_change(5)
                                      .replace([np.inf, -np.inf], np.nan)
                                      .fillna(0))
            vol_75 = vol.rolling(vol_window * 3,
                                 min_periods=vol_window).quantile(0.75)
            vol_25 = vol.rolling(vol_window * 3,
                                 min_periods=vol_window).quantile(0.25)
            df['vol_regime'] = 0
            df.loc[vol > vol_75, 'vol_regime'] =  1
            df.loc[vol < vol_25, 'vol_regime'] = -1
            df['vol_regime'] = df['vol_regime'].ffill().fillna(0)

        # --- JT momentum features ---
        if 'Returns' in df.columns:
            df['ret_1m']  = df['Returns'].rolling(21,  min_periods=15).sum()
            df['ret_3m']  = df['Returns'].rolling(63,  min_periods=40).sum()
            df['ret_6m']  = df['Returns'].rolling(126, min_periods=80).sum()
            df['ret_12m'] = df['Returns'].rolling(252, min_periods=200).sum()
            df['ret_mom'] = df['ret_12m'] - df['ret_1m']
            df['ret_rev'] = -df['ret_1m']

        # --- Amihud illiquidity ---
        if 'Returns' in df.columns and 'Dollar_Volume' in df.columns:
            dv = df['Dollar_Volume'].replace(0, np.nan)
            amihud_raw = df['Returns'].abs() / dv
            df['amihud_10d']   = amihud_raw.rolling(10, min_periods=5).mean()
            df['amihud_21d']   = amihud_raw.rolling(21, min_periods=10).mean()
            df['amihud_trend'] = (df['amihud_10d']
                                  / df['amihud_21d'].replace(0, np.nan) - 1).fillna(0)

        # --- Overnight / intraday split ---
        if all(c in df.columns for c in ['Open', 'Close']):
            df['ret_overnight'] = df['Open'] / df['Close'].shift(1) - 1
            df['ret_intraday']  = df['Close'] / df['Open'] - 1
            df['gap_avg_21d']   = df['ret_overnight'].rolling(21, min_periods=10).mean()
            df['gap_vol_21d']   = df['ret_overnight'].rolling(21, min_periods=10).std()
            df['gap_ratio']     = (df['ret_overnight'].abs()
                                   / (df['ret_intraday'].abs() + 1e-6)).clip(0, 10)

        # --- Abnormal volume with direction ---
        if 'Returns' in df.columns and 'Volume' in df.columns:
            vol_avg = (df['Volume'].rolling(21, min_periods=10).mean()
                       .replace(0, np.nan))
            df['abnormal_vol']  = (df['Volume'] / vol_avg).fillna(1.0)
            df['vol_direction'] = df['abnormal_vol'] * np.sign(df['Returns'])
            up_c = df['abnormal_vol'] * (df['Returns'] > 0).astype(float)
            dn_c = df['abnormal_vol'] * (df['Returns'] < 0).astype(float)
            df['vol_up_streak'] = up_c.rolling(5, min_periods=3).sum()
            df['vol_dn_streak'] = dn_c.rolling(5, min_periods=3).sum()

        # --- Rolling autocorrelation ---
        if 'Returns' in df.columns:
            for lag in [1, 5, 21]:
                s_lag   = df['Returns'].shift(lag)
                r_cov   = df['Returns'].rolling(63, min_periods=30).cov(s_lag)
                r_std1  = df['Returns'].rolling(63, min_periods=30).std()
                r_std2  = s_lag.rolling(63, min_periods=30).std()
                ac = (r_cov / (r_std1 * r_std2 + 1e-10)).clip(-1, 1).fillna(0)
                df[f'ac_lag{lag}'] = ac
            df['ac_regime'] = np.sign(df['ac_lag1'])

        # --- Parkinson volatility ---
        if all(c in df.columns for c in ['High', 'Low', 'Returns']):
            pk_raw = (np.log(df['High'] / df['Low'].replace(0, np.nan))**2
                      / (4 * np.log(2)))
            df['vol_parkinson'] = np.sqrt(pk_raw.rolling(21, min_periods=10).mean())
            cc_vol = df['Returns'].rolling(21, min_periods=10).std()
            df['vol_pk_ratio'] = (df['vol_parkinson']
                                  / cc_vol.replace(0, np.nan)).fillna(1.0).clip(0.5, 5.0)

        # --- Volatility of volatility ---
        if 'Returns' in df.columns:
            roll_vol = df['Returns'].rolling(21, min_periods=10).std()
            df['vov_21d']   = roll_vol.rolling(21, min_periods=10).std()
            df['vov_ratio'] = (df['vov_21d']
                               / roll_vol.replace(0, np.nan)).fillna(1.0).clip(0, 5)

        # --- Rolling skewness / kurtosis ---
        if 'Returns' in df.columns:
            df['ret_skew_63d'] = df['Returns'].rolling(63, min_periods=30).skew()
            df['ret_kurt_63d'] = df['Returns'].rolling(63, min_periods=30).kurt()
            df['ret_skew_21d'] = df['Returns'].rolling(21, min_periods=15).skew()
            df['skew_flag']    = (df['ret_skew_63d'] < -1.0).astype(float)

        # --- FF factor momentum contributions ---
        if factors is not None and not factors.empty and 'Returns' in df.columns:
            for fname, fcol in [('mkt_rf', 'Mkt_RF'), ('smb', 'SMB'),
                                ('hml', 'HML')]:
                if fname in factors.columns:
                    # Keep leading NaNs: filling 0.0 fabricates factor returns
                    # before factor coverage, contaminating the rolling
                    # covariance/momentum and yielding spurious non-zero
                    # betas where there is no estimate.
                    f_aligned = factors[fname].reindex(df.index,
                                                       method='ffill').shift(1)
                    roll_cov = df['Returns'].rolling(63, min_periods=30).cov(f_aligned)
                    roll_var = (f_aligned.rolling(63, min_periods=30).var()
                                .replace(0, np.nan))
                    beta_est = roll_cov / roll_var
                    f_mom_21d = f_aligned.rolling(21, min_periods=10).sum()
                    # Column names must match the ml_generator feature set
                    # ('beta_Mkt_RF', 'fmom_Mkt_RF', 'fexp_Mkt_RF' ...).
                    df[f'beta_{fcol}'] = beta_est
                    df[f'fmom_{fcol}'] = f_mom_21d
                    df[f'fexp_{fcol}'] = beta_est * f_mom_21d