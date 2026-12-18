"""Single-ledger execution state (Phase 3a, additive).

``Ledger`` merges ``ExecutionSimulator`` (fill simulation) and
``PortfolioTracker`` (cash/position ledger) into one state owner behind
an ``ExecutionVenue``. In 3a it lives *alongside* the old classes and no
production path uses it; parity with both is locked by
``tests/test_ledger_parity.py``:

- ``Ledger(CostModel.legacy_simulator(0.001))`` reproduces
  ``ExecutionSimulator(commission_rate=0.001)`` fill-for-fill;
- ``mark_to_market`` follows the ``PortfolioTracker`` price rule
  (``symbol`` column, else shared ``Close``, else average price).

Known legacy divergences (kept, documented):
- ``ExecutionSimulator.get_portfolio_value`` prefers ``{sym}_Close``;
  the ledger follows the tracker rule instead (the two old classes
  disagree with each other here).
"""
import logging
import math
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from .costs import CostModel
from .order import Fill, Order, OrderSide, OrderType, Position
from .venue import ExecutionVenue, MarketVenue

logger = logging.getLogger(__name__)


@dataclass
class LedgerSnapshot:
    """Point-in-time ledger state (lightweight; positions excluded)."""
    timestamp: datetime
    cash: float
    total_value: float
    total_pnl: float
    n_positions: int = 0


class Ledger:
    """Cash + positions + fills, executed through a venue and cost model.

    Parameters
    ----------
    initial_cash : float
        Starting cash.
    costs : CostModel
        Frictions. ``CostModel.legacy_simulator()`` reproduces the old
        simulator exactly.
    venue : ExecutionVenue
        Price resolution. Defaults to ``MarketVenue()`` (bar close).
    """

    def __init__(self, initial_cash: float = 1_000_000,
                 costs: Optional[CostModel] = None,
                 venue: Optional[ExecutionVenue] = None):
        self.initial_cash = initial_cash
        self.costs = costs or CostModel()
        self.venue = venue or MarketVenue()
        self.cash = initial_cash
        self.positions: Dict[str, Position] = {}
        self.fills: List[Fill] = []
        self.history: List[LedgerSnapshot] = []
        self._short_avg: Dict[str, float] = {}
        self._warned_adv: set = set()
        self._warned_multi_close = False

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset ledger state."""
        self.cash = self.initial_cash
        self.positions = {}
        self.fills = []
        self.history = []
        self._short_avg = {}
        self._warned_adv = set()

    # ------------------------------------------------------------------
    def _all_in_price(self, mid: float, adv_usd: float, notional_mid: float,
                      side: OrderSide, symbol: str) -> tuple:
        """Mid +/- spread/impact/slippage. Returns (price, spread, impact, slip)."""
        c = self.costs
        participation = 0.0
        if adv_usd > 0 and notional_mid > 0:
            participation = min(notional_mid / adv_usd, 0.20)
            if notional_mid / adv_usd > c.max_adv_fraction and symbol not in self._warned_adv:
                self._warned_adv.add(symbol)
                logger.warning("Trade in %s exceeds %.1f%% of ADV.",
                               symbol, c.max_adv_fraction * 100)
        spread_px = mid * c.spread_bps / 1e4
        impact_px = mid * min(c.impact_coef * math.sqrt(participation), 0.05)
        slip_px = mid * c.slippage_bps_per_adv / 1e4 * participation
        if side == OrderSide.BUY:
            return mid + spread_px + impact_px + slip_px, spread_px, impact_px, slip_px
        return mid - spread_px - impact_px - slip_px, spread_px, impact_px, slip_px

    # ------------------------------------------------------------------
    def execute(self, order: Order, bar: pd.DataFrame,
                timestamp: datetime) -> Optional[Fill]:
        """Execute an order against a market-data bar.

        Mirrors ``ExecutionSimulator.execute_order`` exactly under
        ``CostModel.legacy_simulator()`` (same price rule, same cash
        downsizing, same long-only SELL cap when ``allow_short=False``).
        """
        resolved = self.venue.resolve_price(order.symbol, bar)
        if resolved is None:
            return None
        mid, adv_usd = resolved

        rate = self.costs.commission_bps / 1e4
        pos = self.positions.get(order.symbol)
        pos_qty = pos.quantity if pos is not None else 0.0
        quantity = order.quantity

        if order.side == OrderSide.SELL and not self.costs.allow_short:
            quantity = min(quantity, pos_qty)
            if quantity <= 0:
                return None

        px, spread_px, impact_px, slip_px = self._all_in_price(
            mid, adv_usd, quantity * mid, order.side, order.symbol)

        # Limit orders must respect the all-in executable price, not the mid.
        if order.order_type == OrderType.LIMIT and order.limit_price is not None:
            if order.side == OrderSide.BUY and px > order.limit_price:
                return None
            if order.side == OrderSide.SELL and px < order.limit_price:
                return None

        if order.side == OrderSide.BUY:
            cost = quantity * px
            commission = cost * rate
            if cost + commission > self.cash:
                # Legacy downsize rule (yields a zero-qty fill when broke,
                # exactly like the old simulator).
                quantity = self.cash / (px * (1 + rate)) if px > 0 else 0.0
                cost = quantity * px
                commission = cost * rate
            self.cash -= (cost + commission)
            self._apply_buy(order.symbol, quantity, px)
        else:
            proceeds = quantity * px
            commission = proceeds * rate
            self.cash += (proceeds - commission)
            self._apply_sell(order.symbol, quantity, px)

        fill = Fill(
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            price=px,
            quantity=quantity,
            timestamp=timestamp,
            commission=commission,
            spread_cost=quantity * spread_px,
            impact_cost=quantity * impact_px,
            slippage_cost=quantity * slip_px,
        )
        self.fills.append(fill)
        return fill

    # ------------------------------------------------------------------
    def _position(self, symbol: str) -> Position:
        pos = self.positions.get(symbol)
        if pos is None:
            pos = Position(symbol=symbol)
            self.positions[symbol] = pos
        return pos

    def _apply_buy(self, symbol: str, quantity: float, price: float) -> None:
        pos = self._position(symbol)
        if pos.quantity < 0:
            cover = min(quantity, -pos.quantity)
            remaining_short = -pos.quantity - cover
            leftover = quantity - cover
            if remaining_short > 0:
                pos.quantity = -remaining_short
                pos.avg_price = self._short_avg.get(symbol, price)
            else:
                pos.quantity = 0.0
                pos.avg_price = 0.0
                self._short_avg.pop(symbol, None)
            if leftover > 0:
                pos.quantity += leftover
                pos.avg_price = price
        else:
            total = pos.avg_price * pos.quantity + price * quantity
            pos.quantity += quantity
            pos.avg_price = total / pos.quantity if pos.quantity > 0 else 0.0

    def _apply_sell(self, symbol: str, quantity: float, price: float) -> None:
        pos = self._position(symbol)
        if pos.quantity > 0:
            close = min(quantity, pos.quantity)
            pos.quantity -= close
            if pos.quantity <= 0:
                pos.quantity = 0.0
                pos.avg_price = 0.0
            shortfall = quantity - close
        else:
            shortfall = quantity
        if shortfall > 0:
            old_short = -min(pos.quantity, 0.0)
            new_short = old_short + shortfall
            prev_avg = self._short_avg.get(symbol, price)
            avg = (
                (prev_avg * old_short + price * shortfall) / new_short
                if new_short > 0 else 0.0)
            self._short_avg[symbol] = avg
            pos.quantity -= shortfall
            pos.avg_price = avg

    # ------------------------------------------------------------------
    def accrue_borrow(self, prices: Dict[str, float],
                      days: float = 1.0) -> float:
        """Charge borrow on short market value. Returns total charged."""
        rate = self.costs.borrow_rate_ann
        if rate <= 0 or days <= 0:
            return 0.0
        charged = 0.0
        for symbol, pos in self.positions.items():
            if pos.quantity < 0 and symbol in prices:
                fee = -pos.quantity * prices[symbol] * rate * days / 365.0
                charged += fee
        self.cash -= charged
        return charged

    def accrue_cash_interest(self, days: float = 1.0) -> float:
        """Charge interest on negative cash balances. Returns total charged."""
        rate = self.costs.cash_borrow_rate_ann
        if rate <= 0 or days <= 0 or self.cash >= 0:
            return 0.0
        fee = -self.cash * rate * days / 365.0
        self.cash -= fee
        return fee

    def accrue_financing(self, prices: Dict[str, float],
                         days: float = 1.0) -> float:
        """Accrue short borrow and negative-cash financing in one call."""
        return (self.accrue_borrow(prices, days)
                + self.accrue_cash_interest(days))

    # ------------------------------------------------------------------
    def _mark_price(self, symbol: str, bar: pd.DataFrame,
                    fallback: float) -> float:
        # Tracker rule: symbol column, else shared Close, else average.
        if symbol in bar.columns:
            return float(bar[symbol].iloc[-1])
        if 'Close' in bar.columns:
            return float(bar['Close'].iloc[-1])
        return fallback

    def mark_to_market(self, bar: pd.DataFrame) -> float:
        """Refresh position marks (tracker rule). Returns total value."""
        for symbol, pos in self.positions.items():
            pos.update_market_value(self._mark_price(
                symbol, bar, pos.avg_price))
        return self.get_total_value()

    def portfolio_value(self, bar: pd.DataFrame) -> float:
        """Total value without mutating marks."""
        total = self.cash
        for symbol, pos in self.positions.items():
            total += pos.quantity * self._mark_price(
                symbol, bar, pos.avg_price)
        return total

    # ------------------------------------------------------------------
    def snapshot(self, timestamp: datetime,
                 bar: Optional[pd.DataFrame] = None) -> LedgerSnapshot:
        """Record a snapshot (marks first when a bar is given)."""
        total = self.mark_to_market(bar) if bar is not None else self.get_total_value()
        snap = LedgerSnapshot(
            timestamp=timestamp, cash=self.cash, total_value=total,
            total_pnl=total - self.initial_cash,
            n_positions=sum(1 for p in self.positions.values() if p.quantity != 0))
        self.history.append(snap)
        return snap

    def get_total_value(self) -> float:
        """Cash plus last marks (mirrors ``PortfolioTracker``)."""
        return self.cash + sum(p.market_value for p in self.positions.values())

    def get_returns(self) -> pd.Series:
        """Snapshot-total returns (tracker-compatible)."""
        if len(self.history) < 2:
            return pd.Series(dtype=float)
        values = pd.Series([h.total_value for h in self.history],
                           index=[h.timestamp for h in self.history])
        return values.pct_change().dropna()

    def get_pnl(self) -> pd.Series:
        """Snapshot P&L series (tracker-compatible)."""
        if not self.history:
            return pd.Series(dtype=float)
        return pd.Series([h.total_pnl for h in self.history],
                         index=[h.timestamp for h in self.history])

    # ------------------------------------------------------------------
    # Simulator-shaped compat shims.
    def get_positions(self) -> Dict[str, float]:
        """Symbol -> quantity floats (incl. zeros, like the simulator)."""
        return {s: p.quantity for s, p in self.positions.items()}

    def get_cash(self) -> float:
        """Current cash."""
        return self.cash

    def get_fills(self) -> List[Fill]:
        """Copy of fills."""
        return list(self.fills)

    def ledger_state(self) -> Dict:
        """Deep copy of positions for inspection."""
        return {s: deepcopy(p) for s, p in self.positions.items()}
