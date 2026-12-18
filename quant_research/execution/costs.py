"""Execution cost model.

``CostModel`` is the single home for trading friction math: the order-level
``Ledger`` uses it, and the vectorized strategies delegate their legacy
``cost_pct`` / market-impact calculations here as well. All frictions
default to values that reproduce the legacy
``ExecutionSimulator(commission_rate=0.001)`` exactly
(``commission_bps=10``, everything else zero, ``allow_short=False``);
see ``tests/test_ledger_parity.py``.
"""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CostModel:
    """Frictions applied by ``Ledger.execute`` and strategy return drags.

    commission_bps : per-trade commission in basis points of notional.
    spread_bps : half-spread paid on market orders, in bps of mid.
    slippage_bps_per_adv : slippage in bps of mid per unit participation.
    impact_coef : sqrt-participation impact coefficient (capped at 5%).
    borrow_rate_ann : annualized borrow rate charged on short market value.
    allow_short : when False, SELL is capped at the long position
        (legacy simulator semantics); when True, excess SELL opens a short.
    max_adv_fraction : participation above this logs a warning only.
    cash_borrow_rate_ann : annualized rate on negative cash (unused in 3a).
    """
    commission_bps: float = 10.0
    spread_bps: float = 0.0
    slippage_bps_per_adv: float = 0.0
    impact_coef: float = 0.0
    borrow_rate_ann: float = 0.0
    allow_short: bool = False
    max_adv_fraction: float = 0.1
    cash_borrow_rate_ann: float = 0.0

    @classmethod
    def legacy_simulator(cls, commission_rate: float = 0.001) -> "CostModel":
        """CostModel exactly matching ``ExecutionSimulator`` semantics."""
        return cls(commission_bps=commission_rate * 1e4,
                   spread_bps=0.0, slippage_bps_per_adv=0.0,
                   impact_coef=0.0, borrow_rate_ann=0.0,
                   allow_short=False)

    @classmethod
    def from_cost_pct(cls, cost_pct: float, *,
                      impact_coef: float = 0.0,
                      max_adv_fraction: float = 0.1) -> "CostModel":
        """Build the legacy vectorized cost model from a ``cost_pct`` fraction."""
        return cls(commission_bps=cost_pct * 1e4,
                   impact_coef=impact_coef,
                   max_adv_fraction=max_adv_fraction)

    @property
    def commission_rate(self) -> float:
        """Commission as a fraction of notional (``cost_pct`` equivalent)."""
        return self.commission_bps / 1e4

    def return_cost(self, position_changes: pd.Series) -> pd.Series:
        """Legacy daily cost drag: ``|position change| * commission_rate``."""
        return position_changes.fillna(0.0) * self.commission_rate

    def net_returns(self, gross_returns: pd.Series,
                    position_changes: pd.Series) -> pd.Series:
        """Legacy daily net returns: gross minus turnover cost drag."""
        return gross_returns - self.return_cost(position_changes)

    def trade_cost_rate(self, data: pd.DataFrame, date, trade_value: float,
                        use_market_impact: bool = False) -> float:
        """Per-trade cost fraction, including optional square-root impact.

        Reproduces the legacy ``_compute_trade_cost`` rule verbatim.
        """
        cost_pct = self.commission_rate
        if use_market_impact and 'ADV_dollar' in data.columns:
            if date not in data.index:
                return cost_pct
            adv_252 = data.loc[date, 'ADV_dollar']
            adv_21 = np.nan
            if 'Dollar_Volume' in data.columns:
                try:
                    loc = data.index.get_loc(date)
                    if isinstance(loc, int):
                        # Use completed prior sessions only (PIT at market open).
                        end_idx = loc if loc > 0 else 1
                        start_idx = max(0, end_idx - 20)
                        adv_21 = data['Dollar_Volume'].iloc[start_idx:end_idx].mean()
                    else:
                        adv_21 = data['Dollar_Volume'].rolling(
                            21, min_periods=5).mean().loc[date]
                except Exception as e:
                    logger.debug("Failed to compute rolling ADV for %s: %s", date, e)
            adv = np.nanmin([adv_252, adv_21]) if pd.notna(adv_21) else adv_252
            if pd.notna(adv) and adv > 0:
                participation = min(trade_value / adv, 0.20)
                impact = min(self.impact_coef * np.sqrt(participation), 0.05)
                if trade_value / adv > self.max_adv_fraction:
                    logger.warning(
                        "Trade on %s exceeds %.1f%% of ADV (%.2f%%). Impact may be underestimated.",
                        date.date(), self.max_adv_fraction * 100,
                        trade_value / adv * 100)
                return cost_pct + impact
            return cost_pct
        return cost_pct

    @staticmethod
    def round_trip_return(entry_price: float, exit_price: float,
                          position: int, entry_cost: float,
                          exit_cost: float = None) -> float:
        """Legacy round-trip net return after entry/exit cost fractions."""
        if exit_cost is None:
            exit_cost = entry_cost
        if position > 0:
            return ((exit_price * (1 - exit_cost))
                    / (entry_price * (1 + entry_cost)) - 1)
        return ((entry_price * (1 - entry_cost))
                / (exit_price * (1 + exit_cost)) - 1)
