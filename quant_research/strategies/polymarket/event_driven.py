"""Event-Driven Polymarket strategy."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from ..engine import BaseStrategy
from ...execution.costs import CostModel

logger = logging.getLogger(__name__)


class EventDrivenPMStrategy(BaseStrategy):
    """Event-driven strategy for prediction markets.

    Trades based on event probability changes, time decay, and
    market sentiment shifts.

    Parameters
    ----------
    event_sensitivity : float
        Sensitivity to probability changes.
    time_decay : float
        Time decay factor for approaching expiry.
    liquidity_threshold : float
        Minimum liquidity required.
    lookback : int
        Lookback period for probability trends.
    max_holding_days : int
        Maximum number of days to hold a position.
    """

    def run(self, data: pd.DataFrame, capital: float, **params) -> Dict[str, Any]:
        event_sensitivity = params.get('event_sensitivity', 1.0)
        time_decay = params.get('time_decay', 0.1)
        liquidity_threshold = params.get('liquidity_threshold', 10000)
        lookback = params.get('lookback', 7)
        max_holding_days = params.get('max_holding_days', 30)
        cost_pct = params.get('cost_pct', 0.001)

        data = data.copy()
        if 'probability' not in data.columns and 'price' not in data.columns:
            return {}

        prob_col = 'probability' if 'probability' in data.columns else 'price'
        prob = data[prob_col]

        prob_change = prob.diff().fillna(0)
        prob_sma = prob.rolling(lookback).mean()
        prob_std = prob.rolling(lookback).std()
        z_score = (prob - prob_sma) / prob_std.replace(0, np.nan)
        z_score = z_score.fillna(0)

        days_to_expiry = None
        if 'days_to_expiry' in data.columns:
            days_to_expiry = data['days_to_expiry']
        elif 'expiry' in data.columns:
            expiry_dt = pd.to_datetime(data['expiry'])
            days_to_expiry = pd.Series(
                (expiry_dt.values - data.index.values).astype('timedelta64[D]').astype(int),
                index=data.index).clip(lower=1)

        signal = pd.Series(0.0, index=data.index)
        in_position = 0
        entry_date = None
        entry_idx = 0

        has_volume = 'volume' in data.columns
        volume = data['volume'] if has_volume else None

        for i in range(lookback, len(data)):
            z = z_score.iloc[i]
            p_change = prob_change.iloc[i]

            if has_volume and volume.iloc[i] < liquidity_threshold:
                if in_position != 0:
                    in_position = 0
                    entry_date = None
                signal.iloc[i] = 0
                continue

            if in_position == 0:
                if z < -event_sensitivity and p_change < 0:
                    in_position = 1
                    entry_date = data.index[i]
                    entry_idx = i
                elif z > event_sensitivity and p_change > 0:
                    in_position = -1
                    entry_date = data.index[i]
                    entry_idx = i
            else:
                days_held = i - entry_idx
                should_exit = False

                if days_held >= max_holding_days:
                    should_exit = True
                elif in_position == 1 and z > 0:
                    should_exit = True
                elif in_position == -1 and z < 0:
                    should_exit = True

                if days_to_expiry is not None and not should_exit:
                    dte = days_to_expiry.iloc[i]
                    if dte <= 7:
                        decay_factor = np.exp(-time_decay * dte)
                        if abs(z) < 0.5 * decay_factor:
                            should_exit = True

                if should_exit:
                    in_position = 0
                    entry_date = None

            signal.iloc[i] = in_position

        data['Signal'] = signal
        data['ZScore'] = z_score
        data['ProbChange'] = prob_change

        returns = prob.pct_change().fillna(0)
        gross_returns = (signal.shift(1) * returns).fillna(0)
        position_changes = signal.diff().fillna(0).abs()
        net_returns = CostModel.from_cost_pct(cost_pct).net_returns(
            gross_returns, position_changes)
        equity_curve = capital * (1 + net_returns).cumprod()

        return {
            'returns': net_returns,
            'gross_returns': gross_returns,
            'equity_curve': equity_curve,
            'trades': pd.DataFrame(),
            'signals': data[['Signal', 'ZScore', 'ProbChange']],
        }
