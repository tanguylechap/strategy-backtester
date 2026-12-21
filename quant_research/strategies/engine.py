"""Core strategy implementations and risk management."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from .. import config
from ..config.constants import TRADING_DAYS
from ..execution.costs import CostModel

# scipy availability – use local variable, config flag is read-only
try:
    import scipy.stats as stats
except ImportError:
    stats = config.DummyStats()

# pandas_ta may be used directly here
try:
    import pandas_ta as ta
except ImportError:
    try:
        import pandas_ta_classic as ta
    except ImportError:
        ta = None

logger = logging.getLogger(__name__)


# =====================================================================
#  Base class for all strategies
# =====================================================================
class BaseStrategy:
    """All strategies inherit from this and implement `run`."""
    def run(self, data, capital: float, **params) -> Dict[str, Any]:
        raise NotImplementedError


# =====================================================================
#  StrategyEngine – shared utilities and dispatcher
# =====================================================================
class StrategyEngine:
    """Core strategy dispatcher with transaction cost helpers."""

    # Import from registry for single source of truth
    from .registry import STRATEGIES, StrategyType, get_strategy_instance, get_all_strategy_displays

    @staticmethod
    def run_strategy(strategy_name: str, data, capital: float = 1_000_000,
                     **params) -> Dict[str, Any]:
        """Dispatch to the appropriate strategy class and apply risk management."""
        if isinstance(data, pd.DataFrame):
            if data.empty:
                return {}
        elif isinstance(data, dict):
            if not data:
                return {}
        else:
            return {}

        # Map internal names to display names for registry lookup
        display_name = StrategyEngine.STRATEGIES.get(strategy_name, strategy_name)
        strategy_instance = StrategyEngine.get_strategy_instance(display_name)
        if strategy_instance is None:
            logger.error("Strategy '%s' not found", strategy_name)
            return {}

        # Load strategy defaults from YAML config (config files use internal names)
        try:
            internal_name = StrategyEngine.StrategyType.from_display(display_name).internal
        except (ValueError, KeyError):
            internal_name = display_name
        global_defaults = config.load_defaults().get('strategy', {}) or {}
        strategy_defaults = config.load_strategy_config(internal_name).get('params', {})
        
        # Merge: code defaults < global defaults < strategy YAML < caller params
        merged_params = {**global_defaults, **strategy_defaults, **params}

        result = strategy_instance.run(data, capital, **merged_params)
        if not result:
            return {}

        # --- Apply universal risk management ---
        use_stop   = merged_params.get('use_trailing_stop', False)
        use_sizing = merged_params.get('use_confidence_sizing', False)
        if (use_stop or use_sizing) and 'signals' in result and isinstance(data, pd.DataFrame) and 'Returns' in data.columns:
            sig = result['signals']
            if isinstance(sig, pd.DataFrame) and 'Signal' in sig.columns:
                signal_series = sig['Signal']
            elif isinstance(sig, pd.Series):
                signal_series = sig
            else:
                signal_series = None

            if signal_series is not None:
                original_signal = signal_series.copy()
                if use_sizing:
                    signal_series = RiskManager.scale_signal_by_confidence(
                        signal_series,
                        data['Returns'],
                        target_vol=merged_params.get('sizing_target_vol', 0.15),
                        dd_sensitivity=merged_params.get('sizing_dd_sensitivity', 2.0)
                    )
                if use_stop:
                    signal_series = RiskManager.apply_trailing_stop(
                        signal_series,
                        data['Returns'],
                        stop_pct=merged_params.get('trailing_stop_pct', 0.20)
                    )

                if isinstance(result['signals'], pd.DataFrame):
                    result['signals']['Signal'] = signal_series
                else:
                    result['signals'] = signal_series

                if not signal_series.equals(original_signal):
                    data_temp = data.copy()
                    data_temp['Signal'] = signal_series
                    new_gross = (signal_series.shift(1) * data['Returns']).fillna(0)
                    new_trades = StrategyEngine._extract_trades(data_temp, capital, merged_params)
                    new_net = StrategyEngine._apply_trade_costs(new_gross, new_trades, data, capital, merged_params)
                    result['returns'] = new_net
                    result['gross_returns'] = new_gross
                    result['equity_curve'] = capital * (1 + new_net).cumprod()
                    if not new_trades.empty:
                        result['trades'] = new_trades

        return result

    # ---------- shared cost / trade helpers (unchanged) ----------
    @staticmethod
    def calculate_market_impact(trade_size_usd: float,
                                adv_usd: float,
                                impact_coef: float = 0.1) -> float:
        if adv_usd <= 0 or trade_size_usd <= 0:
            return 0.0
        participation = min(trade_size_usd / adv_usd, 0.20)
        return impact_coef * np.sqrt(participation)

    @staticmethod
    def _net_return(entry_price: float, exit_price: float, position: int,
                    cost_pct: float) -> float:
        return CostModel.round_trip_return(entry_price, exit_price, position, cost_pct)

    @staticmethod
    def _cost_model(params: dict) -> CostModel:
        return CostModel.from_cost_pct(
            params.get('cost_pct', 0.001),
            impact_coef=params.get('market_impact_coef', 0.1),
            max_adv_fraction=params.get('max_adv_fraction', 0.1),
        )

    @staticmethod
    def _compute_trade_cost(data, date, trade_value, params):
        return StrategyEngine._cost_model(params).trade_cost_rate(
            data, date, trade_value,
            use_market_impact=params.get('use_market_impact', False),
        )

    @staticmethod
    def _apply_trade_costs(gross_returns: pd.Series, trades: pd.DataFrame,
                           data: pd.DataFrame, capital: float, params: dict) -> pd.Series:
        net = gross_returns.copy()
        if trades.empty:
            return net

        gross_cum           = capital * (1 + gross_returns).cumprod()
        start_of_day_equity = gross_cum.shift(1).fillna(capital)

        for _, trade in trades.iterrows():
            entry     = trade['Entry_Date']
            exit_date = trade['Exit_Date']

            # Shift cost one business day forward: signal-based returns use
            # .shift(1), so the first return from a trade appears on day k+1.
            # Align the cost to the same day as the corresponding return.
            cost_entry = entry + pd.tseries.offsets.BDay(1)
            if cost_entry not in net.index:
                cost_entry = entry

            if cost_entry in net.index:
                trade_value_entry = float(start_of_day_equity.loc[entry]) * (1.0 + float(gross_returns.loc[cost_entry]))
                net.loc[cost_entry] -= StrategyEngine._compute_trade_cost(
                    data, cost_entry, trade_value_entry, params)

            if exit_date in net.index:
                trade_value_exit = float(start_of_day_equity.loc[exit_date]) * (1.0 + float(gross_returns.loc[exit_date]))
                net.loc[exit_date] -= StrategyEngine._compute_trade_cost(
                    data, exit_date, trade_value_exit, params)

        return net

    @staticmethod
    def _extract_trades(data: pd.DataFrame, capital: float, params: dict) -> pd.DataFrame:
        if 'Signal' not in data.columns or data.empty:
            return pd.DataFrame()

        raw_sig = data['Signal']
        if isinstance(raw_sig.iloc[0], pd.Series):
            raw_sig = raw_sig.apply(lambda x: x.iloc[0])
        signals = pd.to_numeric(raw_sig, errors='coerce').fillna(0).values

        raw_price = data['Adj Close']
        if isinstance(raw_price.iloc[0], pd.Series):
            raw_price = raw_price.apply(lambda x: x.iloc[0])
        prices = pd.to_numeric(raw_price, errors='coerce').values

        dates   = data.index
        n       = len(dates)

        trades      = []
        position    = 0
        entry_date  = None
        entry_price = 0.0
        entry_cost  = 0.0
        equity      = capital

        for i in range(n):
            signal      = float(signals[i])
            close_price = float(prices[i])
            if np.isnan(close_price):
                continue
            date = dates[i]

            if position == 0 and signal != 0:
                position    = 1 if signal > 0 else -1
                entry_date  = date
                entry_price = close_price
                entry_cost  = StrategyEngine._compute_trade_cost(data, date, equity, params)

            elif position != 0 and (signal == 0 or position * signal < 0):
                exit_cost = StrategyEngine._compute_trade_cost(data, date, equity, params)
                net_ret = CostModel.round_trip_return(
                    entry_price, close_price, position, entry_cost, exit_cost)
                equity *= (1 + net_ret)

                trades.append({
                    'Entry_Date':   entry_date,
                    'Exit_Date':    date,
                    'Entry_Price':  entry_price,
                    'Exit_Price':   close_price,
                    'Position':     'Long' if position > 0 else 'Short',
                    'Net_Return':   net_ret,
                    'Holding_Days': (date - entry_date).days,
                    'Trading_Days': len(data.loc[entry_date:date]),
                })

                entry_cost = 0.0
                if signal != 0:
                    position    = 1 if signal > 0 else -1
                    entry_date  = date
                    entry_price = close_price
                    entry_cost  = StrategyEngine._compute_trade_cost(data, date, equity, params)
                else:
                    position    = 0
                    entry_date  = None
                    entry_price = 0.0

        if position != 0 and entry_date is not None:
            last_date  = dates[-1]
            last_price = float(prices[-1])
            exit_cost  = StrategyEngine._compute_trade_cost(data, last_date, equity, params)
            if position > 0:
                net_ret = (last_price * (1 - exit_cost)) / (entry_price * (1 + entry_cost)) - 1
            else:
                net_ret = (entry_price * (1 - entry_cost)) / (last_price * (1 + exit_cost)) - 1

            trades.append({
                'Entry_Date':   entry_date,
                'Exit_Date':    last_date,
                'Entry_Price':  entry_price,
                'Exit_Price':   last_price,
                'Position':     'Long' if position > 0 else 'Short',
                'Net_Return':   net_ret,
                'Holding_Days': (last_date - entry_date).days,
                'Trading_Days': len(data.loc[entry_date:last_date]),
            })

        return pd.DataFrame(trades)


# =====================================================================
#  Concrete strategy classes
# =====================================================================

class BuyAndHoldStrategy(BaseStrategy):
    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()

        gross_returns = data['Returns'].fillna(0)

        entry_price = float(data['Adj Close'].iloc[0])
        exit_price  = float(data['Adj Close'].iloc[-1])

        entry_cost = StrategyEngine._compute_trade_cost(data, data.index[0], capital, params)
        exit_cost = StrategyEngine._compute_trade_cost(data, data.index[-1], capital, params)

        net_returns = gross_returns.copy()
        if len(net_returns) >= 2:
            net_returns.iloc[0]  = gross_returns.iloc[0]  - entry_cost
            net_returns.iloc[-1] = gross_returns.iloc[-1] - exit_cost
        elif len(net_returns) == 1:
            net_returns.iloc[0] = gross_returns.iloc[0] - entry_cost - exit_cost

        equity_curve = capital * (1 + net_returns).cumprod()

        net_ret_trade_display = CostModel.round_trip_return(
            entry_price, exit_price, 1, entry_cost, exit_cost)

        trades = pd.DataFrame([{
            'Entry_Date':    data.index[0],
            'Exit_Date':     data.index[-1],
            'Entry_Price':   entry_price,
            'Exit_Price':    exit_price,
            'Position':      'Long',
            'Gross_Return':  (exit_price / entry_price) - 1,
            'Net_Return':    net_ret_trade_display,
            'Holding_Days':  (data.index[-1] - data.index[0]).days,
            'Trading_Days':  len(data),
        }])

        signals = pd.DataFrame(index=data.index)
        signals['Signal'] = 1

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       signals,
        }


class MACrossoverStrategy(BaseStrategy):
    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        short_ma    = params.get('short_ma', 20)
        long_ma     = params.get('long_ma', 50)
        allow_short = params.get('allow_short', True)

        if short_ma >= long_ma:
            logger.error("MA Crossover: short_ma (%d) must be < long_ma (%d)", short_ma, long_ma)
            return {}

        data['SMA_Short'] = data['Adj Close'].rolling(window=short_ma).mean()
        data['SMA_Long']  = data['Adj Close'].rolling(window=long_ma).mean()
        data['Signal']    = 0
        data.loc[data['SMA_Short'] > data['SMA_Long'], 'Signal'] = 1
        if allow_short:
            data.loc[data['SMA_Short'] < data['SMA_Long'], 'Signal'] = -1

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)

        trades = StrategyEngine._extract_trades(data, capital, params)
        net_returns = StrategyEngine._apply_trade_costs(gross_returns, trades, data, capital, params)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       data[['Signal', 'SMA_Short', 'SMA_Long']],
        }


class RSIStrategy(BaseStrategy):
    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        rsi_period  = params.get('rsi_period', 14)
        oversold    = params.get('oversold', 30)
        overbought  = params.get('overbought', 70)
        allow_short = params.get('allow_short', True)

        if oversold >= overbought:
            logger.warning("oversold (%d) >= overbought (%d). Swapping.", oversold, overbought)
            oversold, overbought = overbought, oversold

        if 'RSI' in data.columns:
            logger.debug("Overwriting pre-computed RSI with strategy's rsi_period=%d", rsi_period)
        delta    = data['Adj Close'].diff()
        gain     = delta.where(delta > 0, 0.0)
        loss     = (-delta.where(delta < 0, 0.0))
        avg_gain = gain.ewm(alpha=1.0 / rsi_period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / rsi_period, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        data['RSI'] = 100 - (100 / (1 + rs))
        data['RSI'] = data['RSI'].fillna(50.0)

        data['Signal'] = 0
        data.loc[data['RSI'] < oversold, 'Signal'] = 1
        if allow_short:
            data.loc[data['RSI'] > overbought, 'Signal'] = -1

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)

        trades = StrategyEngine._extract_trades(data, capital, params)
        net_returns = StrategyEngine._apply_trade_costs(gross_returns, trades, data, capital, params)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       data[['Signal', 'RSI']],
        }


class MeanReversionStrategy(BaseStrategy):
    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        bb_period = params.get('bb_period', 20)
        bb_std    = params.get('bb_std', 2.0)

        def manual_fallback():
            close = data['Adj Close']
            data['BB_Middle'] = close.rolling(window=bb_period).mean()
            std = close.rolling(window=bb_period).std()
            data['BB_Upper'] = data['BB_Middle'] + (std * bb_std)
            data['BB_Lower'] = data['BB_Middle'] - (std * bb_std)
            bb_range = (data['BB_Upper'] - data['BB_Lower']).replace(0, np.nan)
            data['BB_Position'] = (close - data['BB_Lower']) / bb_range
            data['BB_Position'] = data['BB_Position'].fillna(0.5)

        if config.TA_AVAILABLE and ta is not None:
            bb = ta.bbands(data['Adj Close'], length=bb_period, std=float(bb_std))
            if bb is not None and not bb.empty:
                std_str = f"{float(bb_std):.1f}"
                base_upper = f'BBU_{bb_period}_{std_str}'
                base_middle = f'BBM_{bb_period}_{std_str}'
                base_lower = f'BBL_{bb_period}_{std_str}'

                upper_cols = [col for col in bb.columns if col.startswith(base_upper)]
                middle_cols = [col for col in bb.columns if col.startswith(base_middle)]
                lower_cols = [col for col in bb.columns if col.startswith(base_lower)]

                if upper_cols and middle_cols and lower_cols:
                    exp_upper = upper_cols[0]
                    exp_middle = middle_cols[0]
                    exp_lower = lower_cols[0]

                    bb = bb.reindex(data.index, method='ffill')

                    data['BB_Upper'] = bb[exp_upper]
                    data['BB_Middle'] = bb[exp_middle]
                    data['BB_Lower'] = bb[exp_lower]

                    bb_range = (data['BB_Upper'] - data['BB_Lower']).replace(0, np.nan)
                    data['BB_Position'] = (data['Adj Close'] - data['BB_Lower']) / bb_range
                    data['BB_Position'] = data['BB_Position'].fillna(0.5)
                else:
                    logger.warning("Expected BB columns not found. Available: %s. Using manual fallback.", list(bb.columns))
                    manual_fallback()
            else:
                logger.warning("ta.bbands() returned empty. Using manual fallback.")
                manual_fallback()
        else:
            manual_fallback()

        lower_thresh = params.get('bb_lower_thresh', 0.2)
        upper_thresh = params.get('bb_upper_thresh', 0.8)
        data['Signal'] = 0
        data.loc[data['BB_Position'] < lower_thresh, 'Signal'] = 1
        data.loc[data['BB_Position'] > upper_thresh, 'Signal'] = -1

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)
        trades = StrategyEngine._extract_trades(data, capital, params)
        net_returns = StrategyEngine._apply_trade_costs(gross_returns, trades, data, capital, params)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       data[['Signal', 'BB_Position', 'BB_Lower', 'BB_Upper']],
        }


class MomentumStrategy(BaseStrategy):
    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        lookback    = params.get('lookback', 20)
        threshold   = params.get('threshold', 0.05)
        allow_short = params.get('allow_short', True)

        if threshold <= 0:
            logger.warning("Threshold must be positive. Using 0.05.")
            threshold = 0.05

        raw_mom = data['Adj Close'].pct_change(periods=lookback)

        if 'Returns' in data.columns:
            roll_vol = (data['Returns']
                        .rolling(lookback, min_periods=5)
                        .std()
                        .replace(0, np.nan)
                        .ffill()
                        .fillna(0.01))
        else:
            roll_vol = (raw_mom.rolling(lookback, min_periods=5)
                        .std()
                        .replace(0, np.nan)
                        .ffill()
                        .fillna(0.01))

        data['Momentum']  = raw_mom / (roll_vol * np.sqrt(lookback))
        vol_adj_threshold = threshold
        logger.info("Momentum: lookback=%d, sensitivity input=%d%%, effective vol-adjusted threshold=%.3f",
                    lookback, int(threshold * 100), vol_adj_threshold)

        data['Signal'] = 0
        data.loc[data['Momentum'] >  vol_adj_threshold, 'Signal'] = 1
        if allow_short:
            data.loc[data['Momentum'] < -vol_adj_threshold, 'Signal'] = -1

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)

        trades = StrategyEngine._extract_trades(data, capital, params)
        net_returns = StrategyEngine._apply_trade_costs(gross_returns, trades, data, capital, params)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       data[['Signal', 'Momentum']],
        }


class MACDCrossoverStrategy(BaseStrategy):
    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        fast     = params.get('macd_fast', 12)
        slow     = params.get('macd_slow', 26)
        signal   = params.get('macd_signal', 9)

        if config.TA_AVAILABLE and ta is not None:
            macd_df = ta.macd(data['Adj Close'], fast=fast, slow=slow, signal=signal)
        else:
            macd_df = self._manual_macd(data['Adj Close'], fast=fast, slow=slow, signal=signal)
        if macd_df is None or macd_df.empty:
            logger.warning("MACD calculation failed.")
            return {}

        macd_col   = f'MACD_{fast}_{slow}_{signal}'
        signal_col = f'MACDs_{fast}_{slow}_{signal}'

        if macd_col not in macd_df.columns or signal_col not in macd_df.columns:
            logger.warning("MACD columns not found. Expected %s and %s. Available: %s",
                          macd_col, signal_col, list(macd_df.columns))
            return {}
        data[macd_col]   = macd_df[macd_col]
        data[signal_col] = macd_df[signal_col]

        # Detect MACD cross at CURRENT bar: MACD now vs previous bar
        macd_above = (data[macd_col] > data[signal_col]).astype(float)
        macd_above_prev = macd_above.shift(1)

        cross_up   = (macd_above == 1) & (macd_above_prev == 0)
        cross_down = (macd_above == 0) & (macd_above_prev == 1)

        data['Signal'] = 0
        data.loc[cross_up,   'Signal'] = 1
        data.loc[cross_down, 'Signal'] = -1

        # Forward fill: position persists until next cross
        data['Signal'] = (data['Signal']
                          .replace(0, np.nan)
                          .ffill()
                          .fillna(0)
                          .astype(int))

        # Returns: signal(t) * returns(t+1) — enter NEXT bar after signal
        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)

        trades = StrategyEngine._extract_trades(data, capital, params)
        net_returns = StrategyEngine._apply_trade_costs(gross_returns, trades, data, capital, params)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       data[['Signal', macd_col, signal_col]],
        }

    @staticmethod
    def _manual_macd(close, fast=12, slow=26, signal=9):
        """Manual MACD calculation fallback when pandas_ta is not available."""
        ema_fast = close.ewm(span=fast, adjust=False).mean()
        ema_slow = close.ewm(span=slow, adjust=False).mean()
        macd = ema_fast - ema_slow
        macd_signal = macd.ewm(span=signal, adjust=False).mean()
        macd_hist = macd - macd_signal
        return pd.DataFrame({
            f'MACD_{fast}_{slow}_{signal}': macd,
            f'MACDs_{fast}_{slow}_{signal}': macd_signal,
            f'MACDh_{fast}_{slow}_{signal}': macd_hist
        })


class HullSuiteStrategy(BaseStrategy):
    """Hull Suite (Hull Moving Average) long/short trend strategy.

    Mirrors the TradingView "Hull Suite by InSilico" study:
    green when HULL > HULL[2], red when HULL <= HULL[2]. Long when green,
    short when red (or flat when shorting is disabled).
    """

    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        mode = str(params.get('mode', 'hma')).strip().lower()
        length = int(params.get('length', 55))
        length_multiplier = float(params.get('length_multiplier', 1.0))
        allow_short = bool(params.get('allow_short', True))

        if mode not in ('hma', 'ehma', 'thma'):
            logger.error("Hull Suite: unsupported mode '%s' (expected hma, ehma, or thma)", mode)
            return {}
        if length < 2:
            logger.error("Hull Suite: length must be >= 2 (got %d)", length)
            return {}
        if not np.isfinite(length_multiplier) or length_multiplier <= 0:
            logger.error("Hull Suite: length_multiplier must be > 0 (got %s)", length_multiplier)
            return {}

        effective_length = int(length * length_multiplier)
        min_length = 6 if mode == 'thma' else 2
        if effective_length < min_length:
            logger.error(
                "Hull Suite: effective length must be >= %d for %s (got %d)",
                min_length, mode, effective_length,
            )
            return {}

        if 'Adj Close' not in data.columns or 'Returns' not in data.columns:
            logger.error("Hull Suite: data must contain 'Adj Close' and 'Returns' columns")
            return {}

        source = pd.to_numeric(data['Adj Close'], errors='coerce')
        hull = self._compute_hull(source, mode, effective_length)
        if hull is None or hull.notna().sum() == 0:
            logger.warning(
                "Hull Suite: not enough data to compute Hull (effective length=%d)",
                effective_length,
            )
            return {}

        hull_lag2 = hull.shift(2)
        valid = hull.notna() & hull_lag2.notna()
        green = valid & (hull > hull_lag2)

        data['HULL'] = hull
        data['HULL_Lag2'] = hull_lag2
        data['Signal'] = 0
        data.loc[green, 'Signal'] = 1
        if allow_short:
            data.loc[valid & ~green, 'Signal'] = -1

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)
        trades = StrategyEngine._extract_trades(data, capital, params)
        net_returns = StrategyEngine._apply_trade_costs(gross_returns, trades, data, capital, params)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       data[['Signal', 'HULL', 'HULL_Lag2']],
        }

    @staticmethod
    def _wma(series: pd.Series, length: int) -> pd.Series:
        length = int(length)
        if length < 1:
            raise ValueError("WMA length must be >= 1")
        weights = np.arange(1, length + 1, dtype=float)
        weights /= weights.sum()
        return series.rolling(window=length, min_periods=length).apply(
            lambda window: float(np.dot(window, weights)), raw=True)

    @staticmethod
    def _ema(series: pd.Series, length: int) -> pd.Series:
        length = int(length)
        if length < 1:
            raise ValueError("EMA length must be >= 1")
        return series.ewm(span=length, adjust=False).mean()

    @classmethod
    def _compute_hull(cls, source: pd.Series, mode: str, length: int) -> Optional[pd.Series]:
        if mode == 'hma':
            half = length // 2
            root = int(round(np.sqrt(length)))
            raw = 2 * cls._wma(source, half) - cls._wma(source, length)
            return cls._wma(raw, root)
        if mode == 'ehma':
            half = length // 2
            root = int(round(np.sqrt(length)))
            raw = 2 * cls._ema(source, half) - cls._ema(source, length)
            return cls._ema(raw, root)
        if mode == 'thma':
            thma_len = length // 2
            inner = (cls._wma(source, thma_len // 3) * 3
                     - cls._wma(source, thma_len // 2)
                     - cls._wma(source, thma_len))
            return cls._wma(inner, thma_len)
        raise ValueError(f"Unsupported Hull mode: {mode}")


class CompositeAlphaStrategy(BaseStrategy):
    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        cost_pct = params.get('cost_pct', 0.001)

        if 'composite_signal' not in data.columns:
            raise ValueError("DataFrame must contain 'composite_signal' column.")

        signal = data['composite_signal'].clip(-1, 1)
        data['Signal'] = signal

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)

        # Position at t is Signal[t-1], so the position change charged at t
        # is Signal[t-1] - Signal[t-2]; Signal.diff() would charge it a day
        # early.
        position_changes = data['Signal'].shift(1).diff().fillna(0).abs()
        net_returns  = CostModel.from_cost_pct(cost_pct).net_returns(
            gross_returns, position_changes)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        pd.DataFrame(),
            'signals':       data[['Signal']],
        }


class LongShortPortfolioStrategy(BaseStrategy):
    def run(self, data_dict: Dict[str, pd.DataFrame], capital: float, **params) -> Dict[str, Any]:
        # This is the full _long_short_portfolio method, unchanged
        cost_pct         = params.get('cost_pct', 0.001)
        rebalance_freq   = params.get('rebalance_freq', 'W')
        top_pct          = params.get('top_pct', 0.1)
        weighting        = params.get('weighting', 'equal')
        stability_filter = params.get('stability_filter', False)
        min_change       = params.get('min_weight_change', 0.0)
        beta_neutral     = params.get('beta_neutral', False)
        benchmark_returns = params.get('benchmark_returns', None)
        max_weight       = params.get('ls_max_weight', 0.2)

        combined = pd.concat(data_dict, names=['ticker', 'date']).swaplevel().sort_index()
        required = ['Returns', 'composite_signal']
        if not all(col in combined.columns for col in required):
            raise ValueError(f"Data must contain columns: {required}")

        signal_pivot = combined['composite_signal'].unstack('ticker')
        ret_pivot    = combined['Returns'].unstack('ticker').fillna(0)

        if rebalance_freq == 'W':
            freq = 'W'
        elif rebalance_freq == 'M':
            freq = 'ME'
        elif rebalance_freq == 'Q':
            freq = 'QE'
        elif rebalance_freq == 'Y':
            freq = 'YE'
        else:
            freq = 'D'

        if freq in ('W', 'ME', 'QE', 'YE'):
            resampled        = signal_pivot.resample(freq).last()
            signal_pivot = resampled.reindex(signal_pivot.index, method='ffill')
        else:
            signal_pivot = signal_pivot

        logger.info("Signal-return correlation (first 5 tickers):")
        for tkr in signal_pivot.columns[:5]:
            sig = signal_pivot[tkr].dropna()
            ret = ret_pivot[tkr].shift(-1).loc[sig.index]
            if len(sig) > 10:
                logger.info("   %s: %.3f", tkr, sig.corr(ret))

        stocks_per_day = signal_pivot.count(axis=1)
        logger.info("Signal pivot shape: %s", signal_pivot.shape)
        logger.info("   Days with <10 stocks: %d / %d", (stocks_per_day < 10).sum(), len(stocks_per_day))
        logger.info("   Average stocks per day: %.1f", stocks_per_day.mean())

        def get_simple_weights(signals: pd.Series, long_idx, short_idx, as_of_date=None):
            n_long  = len(long_idx)
            n_short = len(short_idx)
            w = pd.Series(0.0, index=signals.index)

            if weighting == 'vol_parity':
                def _get_vol(ticker):
                    if ticker not in data_dict:
                        return 0.01
                    ret = data_dict[ticker]['Returns'].dropna()
                    if as_of_date is not None:
                        ret = ret.loc[:as_of_date]
                    if len(ret) < 5:
                        return 0.01
                    v_short = float(ret.rolling(21, min_periods=5).std().iloc[-1])
                    v_long  = float(ret.rolling(63, min_periods=20).std().iloc[-1])
                    v = 0.5 * v_short + 0.5 * v_long
                    if not np.isfinite(v) or v <= 0:
                        return max(v_short, 1e-4)
                    return max(v, 1e-4)

                for idx in long_idx:
                    w[idx] = 1.0 / _get_vol(idx)
                for idx in short_idx:
                    w[idx] = -1.0 / _get_vol(idx)

                long_sum  = w[w > 0].sum()
                short_sum = w[w < 0].abs().sum()
                if long_sum  > 0: w[w > 0] = w[w > 0] / long_sum
                if short_sum > 0: w[w < 0] = w[w < 0] / short_sum

            elif weighting == 'equal':
                if n_long  > 0: w[long_idx]  =  1.0 / n_long
                if n_short > 0: w[short_idx] = -1.0 / n_short

            else:
                if n_long > 0 and n_short > 0:
                    ranks      = signals.rank()
                    long_ranks  = ranks[long_idx]
                    short_ranks = ranks[short_idx]
                    w[long_idx]  = long_ranks  / long_ranks.sum()
                    w[short_idx] = -short_ranks / short_ranks.sum()
                elif n_long  > 0: w[long_idx]  =  1.0 / n_long
                elif n_short > 0: w[short_idx] = -1.0 / n_short

            return w

        weights = pd.DataFrame(np.nan, index=signal_pivot.index, columns=signal_pivot.columns)
        col_pos_map = {col: i for i, col in enumerate(weights.columns)}
        date_index_arr = signal_pivot.index

        for date_pos, date in enumerate(date_index_arr):
            sig = signal_pivot.iloc[date_pos].dropna()
            n = len(sig)
            if n < 2:
                continue

            sorted_idx    = sig.sort_values(ascending=False).index
            n_leg         = max(1, int(n * top_pct))
            long_tickers  = sorted_idx[:n_leg]
            short_tickers = sorted_idx[-n_leg:]

            w = get_simple_weights(sig, long_tickers, short_tickers, as_of_date=date)
            if max_weight < 1.0:
                w = w.clip(-max_weight, max_weight)

            for tkr, val in w.items():
                if tkr in col_pos_map:
                    weights.iloc[date_pos, col_pos_map[tkr]] = val

        weights = weights.fillna(0.0)
        if max_weight < 1.0:
            long_mask = weights > 0
            short_mask = weights < 0
            long_sums = weights.where(long_mask, 0).sum(axis=1).replace(0, np.nan)
            short_sums = weights.where(short_mask, 0).abs().sum(axis=1).replace(0, np.nan)
            weights = weights.copy()
            weights[long_mask] = weights.where(long_mask, 0).div(long_sums, axis=0).fillna(0)
            weights[short_mask] = weights.where(short_mask, 0).div(short_sums, axis=0).fillna(0)
            weights = weights.fillna(0)
            weights = weights.clip(-max_weight, max_weight)

        regimes    = params.get('regimes', None)
        multipliers = params.get('multipliers', {})
        if regimes is not None and multipliers:
            logger.info("Applying regime multipliers to weights...")
            regimes_aligned = regimes.reindex(weights.index, fill_value='Unknown')
            multiplier_series = pd.Series(1.0, index=weights.index)
            for regime, mult in multipliers.items():
                mask = (regimes_aligned == regime)
                if mask.any():
                    multiplier_series[mask] = mult
            weights = weights.multiply(multiplier_series, axis=0)
            if max_weight < 1.0:
                weights = weights.clip(-max_weight, max_weight)
            weights = weights.fillna(0)

        if beta_neutral and benchmark_returns is not None and not benchmark_returns.empty:
            logger.info("Applying exact beta neutrality...")
            adjusted_weights = weights.copy()
            for date in weights.index:
                active = weights.loc[date][weights.loc[date] != 0].index
                if len(active) == 0:
                    continue
                hist_ret = ret_pivot.loc[:date].iloc[:-1]
                if len(hist_ret) < 60:
                    continue
                bench = benchmark_returns.reindex(hist_ret.index).dropna()
                if len(bench) < 60:
                    continue
                betas = {}
                for ticker in active:
                    stock_ret = hist_ret[ticker].dropna()
                    common = stock_ret.index.intersection(bench.index)
                    if len(common) < 60:
                        continue
                    cov = np.cov(stock_ret[common], bench[common])[0,1]
                    var = np.var(bench[common], ddof=1)
                    betas[ticker] = cov / var if var != 0 else 1.0
                if not betas:
                    continue

                w_current = weights.loc[date][list(betas.keys())]
                beta_vec  = np.array(list(betas.values()))

                long_mask  = w_current > 0
                short_mask = w_current < 0
                if not long_mask.any() or not short_mask.any():
                    continue

                w_long  = w_current[long_mask].values
                w_short = -w_current[short_mask].values
                b_long  = beta_vec[long_mask]
                b_short = beta_vec[short_mask]

                num = - (np.dot(w_long, b_long) - np.dot(w_short, b_short))
                den = np.dot(w_long, b_long) + np.dot(w_short, b_short)
                k = num / den if abs(den) > 1e-10 else 0.0

                new_long  = w_long + k * w_long
                new_short = w_short - k * w_short
                new_long  = np.clip(new_long, 0, None)
                new_short = np.clip(new_short, 0, None)

                w_new = w_current.copy()
                w_new[long_mask]  = new_long
                w_new[short_mask] = -new_short
                if date in adjusted_weights.index:
                    adjusted_weights.loc[date, w_new.index] = w_new

            weights = adjusted_weights

        if stability_filter:
            prev_weights = weights.shift(1)
            same_sign = (
                (np.sign(weights) == np.sign(prev_weights))
                & (weights != 0)
                & (prev_weights != 0)
            )
            weights = weights.where(~same_sign, prev_weights).fillna(0)

        if min_change > 0:
            prev_weights   = weights.shift(1)
            weight_diff    = (weights - prev_weights).abs()
            mask_small     = weight_diff < min_change
            n_before       = (weight_diff > 1e-8).sum().sum()
            weights        = weights.where(~mask_small, prev_weights).fillna(0)
            n_after        = (weights.diff().abs() > 1e-8).sum().sum()
            if n_after == 0 and n_before > 0:
                logger.warning("min_weight_change=%.4f suppressed all weight changes. Consider lowering this value.", min_change)
            long_mask  = weights > 0
            short_mask = weights < 0
            long_sums  = weights.where(long_mask,  0).sum(axis=1).replace(0, np.nan)
            short_sums = weights.where(short_mask, 0).abs().sum(axis=1).replace(0, np.nan)
            weights = weights.copy()
            weights[long_mask]  = weights.where(long_mask,  0).div(long_sums,  axis=0).fillna(0)
            weights[short_mask] = weights.where(short_mask, 0).div(short_sums, axis=0).fillna(0)
            weights = weights.fillna(0)

        long_count  = (weights > 0).sum(axis=1)
        short_count = (weights < 0).sum(axis=1)
        logger.info("Average long  positions/day: %.1f", long_count.mean())
        logger.info("Average short positions/day: %.1f", short_count.mean())
        logger.info("Expected (top_pct=%s): %.1f", top_pct, weights.shape[1] * top_pct)

        daily_turnover  = weights.diff().abs().sum(axis=1).mean()
        annual_turnover = (daily_turnover / 2) * TRADING_DAYS
        logger.info("Average daily turnover: %.4f", daily_turnover)
        logger.info("Annualized (per-side) turnover: %.1fx", annual_turnover)

        gross_returns = (weights.shift(1) * ret_pivot).sum(axis=1).fillna(0.0)

        weight_changes = weights.shift(1).diff().abs().sum(axis=1).fillna(0)
        weight_changes = weight_changes.reindex(gross_returns.index, fill_value=0)
        net_returns    = CostModel.from_cost_pct(cost_pct).net_returns(
            gross_returns, weight_changes)
        raw_returns    = net_returns.copy()
        equity_curve   = capital * (1 + net_returns).cumprod()

        active_mask  = weights.loc[net_returns.index].abs().sum(axis=1) > 0
        trade_metrics = {}
        if active_mask.any():
            active_returns = net_returns[active_mask]
            avg_active     = active_returns.mean()
            std_active     = active_returns.std()
            rf_annual      = params.get('risk_free_rate', 0.0)
            rf_daily       = (1 + rf_annual) ** (1 / TRADING_DAYS) - 1
            excess_active  = active_returns - rf_daily
            trade_sharpe   = (np.sqrt(TRADING_DAYS) * excess_active.mean() / std_active
                              if std_active != 0 else 0)
            trade_metrics  = {
                'avg_trade_return': avg_active,
                'trade_sharpe':     trade_sharpe,
                'n_trade_days':     len(active_returns),
            }
            logger.info("Avg daily portfolio return (active days): %.6f", avg_active)
            logger.info("Annualized: %.4f", avg_active * TRADING_DAYS)
            logger.info("Trade Sharpe: %.2f", trade_sharpe)
            logger.info("Active trade days: %d", len(active_returns))
        else:
            logger.warning("No active trading days found.")

        n_rows = min(3, len(weights))
        n_cols = min(5, weights.shape[1])
        logger.info("Sample weights (first %d rows / first %d tickers):", n_rows, n_cols)
        logger.info("\n%s", weights.iloc[:n_rows, :n_cols].to_string())

        result = {
            'returns':       net_returns,
            'raw_returns':   raw_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        pd.DataFrame(),
            'signals':       weights,
        }
        result.update(trade_metrics)
        return result


class MLAlphaStrategy(BaseStrategy):
    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        cost_pct = params.get('cost_pct', 0.001)

        if 'ml_signal' in data.columns:
            signal = data['ml_signal'].clip(-1, 1)
        elif 'signal' in params:
            signal = params['signal'].reindex(data.index, method='ffill').fillna(0).clip(-1, 1)
        else:
            raise ValueError("ML Alpha strategy requires 'ml_signal' column or 'signal' in params.")

        data['Signal'] = signal

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)

        position_changes = data['Signal'].shift(1).diff().fillna(0).abs()
        net_returns = CostModel.from_cost_pct(cost_pct).net_returns(
            gross_returns, position_changes)
        equity_curve = capital * (1 + net_returns).cumprod()

        trades = pd.DataFrame()

        return {
            'returns': net_returns,
            'gross_returns': gross_returns,
            'equity_curve': equity_curve,
            'trades': trades,
            'signals': data[['Signal']],
        }


class RankingAlphaStrategy(MLAlphaStrategy):
    """Ranking variant — inherits MLAlphaStrategy.run verbatim (Phase 1 dedup)."""
    pass





# =====================================================================
#  RiskManager – unchanged
# =====================================================================
class RiskManager:
    """Centralised risk management for any strategy."""

    @staticmethod
    def apply_trailing_stop(signal: pd.Series,
                            returns: pd.Series,
                            stop_pct: float = 0.20) -> pd.Series:
        result = signal.copy().astype(float)
        returns_aligned = returns.reindex(signal.index, fill_value=0.0)

        position     = 0.0
        stopped_side = 0.0
        trade_cum    = 1.0
        trade_peak   = 1.0

        for i in range(len(signal)):
            ret_val = float(returns_aligned.iloc[i])

            if position != 0.0:
                trade_cum  *= (1.0 + position * ret_val)
                trade_peak  = max(trade_peak, trade_cum)
                intra_dd = (trade_cum / trade_peak) - 1.0
                if intra_dd < -stop_pct:
                    result.iloc[i] = 0.0
                    stopped_side   = position
                    position       = 0.0
                    trade_cum      = 1.0
                    trade_peak     = 1.0
                    continue

            raw_pos = result.iloc[i]
            new_pos = 0.0 if pd.isna(raw_pos) else float(raw_pos)
            if new_pos != raw_pos:
                result.iloc[i] = new_pos
            if new_pos != position:
                if new_pos == 0.0:
                    position     = 0.0
                    stopped_side = 0.0
                elif new_pos != stopped_side:
                    trade_cum  = 1.0
                    trade_peak = 1.0
                    position   = new_pos
                else:
                    result.iloc[i] = 0.0

        return result

    @staticmethod
    def scale_signal_by_confidence(signal: pd.Series,
                                   returns: pd.Series,
                                   target_vol: float = 0.15,
                                   dd_sensitivity: float = 2.0) -> pd.Series:
        if signal.empty or returns.empty:
            return signal
        if signal.index.max() > returns.index.max():
            tail_mask = signal.index > returns.index.max()
            n_tail = int(tail_mask.sum())
            logger.warning("scale_signal_by_confidence: signal has %d rows beyond the returns index; "
                           "those rows get zero signal.", n_tail)
            signal = signal.copy()
            signal.loc[tail_mask] = 0.0
            returns_aligned = returns.reindex(signal.index, method='ffill')
            returns_aligned.loc[tail_mask] = 0.0
        else:
            returns_aligned = returns.reindex(signal.index, method='ffill')
        returns_aligned = returns_aligned.fillna(0.0)

        realized_vol = (returns_aligned
                        .rolling(21, min_periods=10)
                        .std()
                        .ffill()
                        .fillna(0.01)
                        * np.sqrt(TRADING_DAYS))
        vol_scalar = (target_vol / realized_vol.replace(0, 0.01)).clip(0.1, 3.0)

        cum_rets = (1 + returns_aligned.fillna(0)).cumprod()
        peak     = cum_rets.cummax()
        drawdown = (cum_rets / peak.replace(0, 1.0)) - 1.0
        dd_scalar = (1.0 + drawdown * dd_sensitivity).clip(0.1, 1.0)

        scaled = signal.astype(float) * vol_scalar * dd_scalar
        return scaled.clip(-1.0, 1.0)