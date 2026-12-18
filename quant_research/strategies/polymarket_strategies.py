"""Polymarket-specific strategies for prediction market trading.

Rolling fair-value mean-reversion and crash-recovery strategies
for binary outcome markets (e.g. crypto up/down tokens).
"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional

from .engine import BaseStrategy, StrategyEngine

logger = logging.getLogger(__name__)

_DEFAULT_POLYMARKET_FEE = 0.002


class PolymarketArbStrategy(BaseStrategy):
    """Rolling fair-value mean reversion on binary prediction markets.

    Compares mid-price against a rolling SMA proxy for fair value and takes
    long/short signals on deviations, filtered by spread and volume.
    This is a time-series reversion proxy, not a true complement-parity arb.
    """

    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        if data.empty:
            return {}

        arb_threshold    = params.get('arb_threshold', 0.05)
        min_volume       = float(params.get('min_volume', 1000))
        max_spread       = params.get('max_spread', 0.10)
        lookback         = params.get('lookback', 20)
        use_liq_filter   = params.get('use_liquidity_filter', True)
        run_params = dict(params)
        run_params['cost_pct'] = _resolve_cost_pct(data, params)

        price_col = _resolve_price_col(data)
        if price_col is None:
            logger.error("PolymarketArb: no price column found")
            return {}

        data['Adj Close'] = data[price_col]
        data['Returns']   = data[price_col].pct_change()

        has_ob = 'best_bid' in data.columns and 'best_ask' in data.columns
        if has_ob:
            data['Mid']    = (data['best_bid'] + data['best_ask']) / 2
            data['Spread'] = ((data['best_ask'] - data['best_bid'])
                              / data['Mid'].replace(0, np.nan)).fillna(0)
        else:
            data['Mid']    = data[price_col]
            data['Spread'] = 0.0

        data['Fair'] = (data['Mid']
                        .rolling(window=lookback, min_periods=5)
                        .mean()
                        .fillna(data['Mid']))

        vol_col = _resolve_vol_col(data)
        liquid  = pd.Series(True, index=data.index)
        if use_liq_filter and vol_col:
            liquid = (data[vol_col] >= min_volume)

        data['Signal'] = 0
        long_cond  = (data['Mid'] < data['Fair'] * (1 - arb_threshold)) & (data['Spread'] < max_spread) & liquid
        short_cond = (data['Mid'] > data['Fair'] * (1 + arb_threshold)) & (data['Spread'] < max_spread) & liquid
        data.loc[long_cond,  'Signal'] =  1
        data.loc[short_cond, 'Signal'] = -1

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)

        trades       = StrategyEngine._extract_trades(data, capital, run_params)
        net_returns  = StrategyEngine._apply_trade_costs(gross_returns, trades, data, capital, run_params)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       data[['Signal', 'Fair', 'Mid', 'Spread']],
        }


class PolymarketMeanRevStrategy(BaseStrategy):
    """Mean reversion after crash events on Polymarket.

    Enters long when the token price drops more than *drop_threshold* from
    its recent rolling peak.  Exits when the profit target or stop-loss
    level is hit, then waits *cooldown_days* before the next entry.
    """

    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        data = data.copy()
        if data.empty:
            return {}

        drop_threshold  = params.get('drop_threshold', 0.20)
        profit_target   = params.get('profit_target', 0.10)
        stop_loss       = params.get('stop_loss', 0.10)
        peak_lookback   = params.get('peak_lookback', 30)
        cooldown_days   = params.get('cooldown_days', 5)
        run_params = dict(params)
        run_params['cost_pct'] = _resolve_cost_pct(data, params)

        price_col = _resolve_price_col(data)
        if price_col is None:
            logger.error("PolymarketMeanRev: no price column found")
            return {}

        data['Adj Close'] = data[price_col]
        data['Returns']   = data[price_col].pct_change()
        vol_col = _resolve_vol_col(data)

        data['Peak'] = (data[price_col]
                        .rolling(window=peak_lookback, min_periods=3)
                        .max())
        data['DD'] = (data[price_col] - data['Peak']) / data['Peak'].replace(0, np.nan)

        data['Signal'] = 0
        position     = 0
        entry_price  = 0.0
        cool_counter = 0

        for i in range(len(data)):
            if cool_counter > 0:
                cool_counter -= 1

            if position == 0:
                dd_ok = data['DD'].iloc[i] < -drop_threshold
                vol_ok = True
                if vol_col is not None:
                    vol_ok = data[vol_col].iloc[i] >= params.get('min_volume', 1000)
                if dd_ok and cool_counter == 0 and vol_ok:
                    position    = 1
                    entry_price = float(data[price_col].iloc[i])
                    data.iloc[i, data.columns.get_loc('Signal')] = 1
            else:
                cur = float(data[price_col].iloc[i])
                ret = cur / entry_price - 1
                if ret >= profit_target or ret <= -stop_loss:
                    position    = 0
                    entry_price = 0.0
                    cool_counter = cooldown_days
                    data.iloc[i, data.columns.get_loc('Signal')] = 0
                else:
                    data.iloc[i, data.columns.get_loc('Signal')] = 1

        gross_returns = (data['Signal'].shift(1) * data['Returns']).fillna(0)

        trades       = StrategyEngine._extract_trades(data, capital, run_params)
        net_returns  = StrategyEngine._apply_trade_costs(gross_returns, trades, data, capital, run_params)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns':       net_returns,
            'gross_returns': gross_returns,
            'equity_curve':  equity_curve,
            'trades':        trades,
            'signals':       data[['Signal', 'DD', 'Peak']],
        }


# ---------------------------------------------------------------------------
#  Shared helpers
# ---------------------------------------------------------------------------

def _resolve_price_col(df: pd.DataFrame) -> Optional[str]:
    for col in ('Adj Close', 'price', 'Close', 'last_price'):
        if col in df.columns:
            return col
    return None


def _resolve_vol_col(df: pd.DataFrame) -> Optional[str]:
    for col in ('volume', 'Volume'):
        if col in df.columns:
            return col
    return None


def _resolve_cost_pct(df: pd.DataFrame, params: Dict[str, Any]) -> float:
    """Use the market's metadata fee when available, else caller cost/default."""
    if params.get('use_market_fee', True) and 'fee_rate_bps' in df.columns:
        fees = pd.to_numeric(df['fee_rate_bps'], errors='coerce').dropna()
        if len(fees) > 0:
            return float(fees.iloc[-1]) / 10000.0
    return float(params.get('cost_pct', _DEFAULT_POLYMARKET_FEE))
