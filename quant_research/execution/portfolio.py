"""Legacy portfolio tracker (Phase 3b: deprecated shim over Ledger).

Use :class:`Ledger` for new code. Cash/average-price accounting and the
mark rule (``symbol`` column, else shared ``Close``, else average price)
are preserved verbatim, including the clamp-to-zero on oversell.
"""
import warnings
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional

import pandas as pd

from .costs import CostModel
from .ledger import Ledger
from .order import Fill, Position
from .venue import MarketVenue


@dataclass
class PortfolioSnapshot:
    """Point-in-time portfolio state (legacy shape)."""
    timestamp: datetime
    cash: float
    positions: Dict[str, Position]
    total_value: float
    total_pnl: float


class PortfolioTracker(Ledger):
    """Deprecated: identical behavior via Ledger."""

    def __init__(self, initial_cash: float = 1_000_000):
        warnings.warn("PortfolioTracker is deprecated; use Ledger.",
                      DeprecationWarning, stacklevel=2)
        super().__init__(initial_cash=initial_cash,
                         costs=CostModel.legacy_simulator(0.0),
                         venue=MarketVenue())

    def update(self, fill: Fill) -> None:
        """Apply a fill (verbatim legacy accounting)."""
        self.fills.append(fill)

        if fill.side.value == 'buy':
            cost = fill.quantity * fill.price + fill.commission
            self.cash -= cost
        else:
            proceeds = fill.quantity * fill.price - fill.commission
            self.cash += proceeds

        if fill.symbol not in self.positions:
            self.positions[fill.symbol] = Position(symbol=fill.symbol)

        pos = self.positions[fill.symbol]
        if fill.side.value == 'buy':
            total_cost = pos.avg_price * pos.quantity + fill.price * fill.quantity
            pos.quantity += fill.quantity
            pos.avg_price = total_cost / pos.quantity if pos.quantity > 0 else 0
        else:
            pos.quantity -= fill.quantity
            if pos.quantity <= 0:
                pos.quantity = 0
                pos.avg_price = 0

    def update_market_values(self, market_data: pd.DataFrame) -> None:
        """Refresh marks (tracker rule; delegates to Ledger)."""
        self.mark_to_market(market_data)

    def snapshot(self, timestamp: datetime) -> PortfolioSnapshot:
        """Record a legacy-shaped snapshot."""
        total_value = self.cash + sum(pos.market_value for pos in self.positions.values())
        total_pnl = total_value - self.initial_cash
        snap = PortfolioSnapshot(
            timestamp=timestamp,
            cash=self.cash,
            positions={k: deepcopy(v) for k, v in self.positions.items()},
            total_value=total_value,
            total_pnl=total_pnl,
        )
        self.history.append(snap)
        return snap

    def get_position(self, symbol: str) -> Optional[Position]:
        """Position for one symbol (legacy shape)."""
        return self.positions.get(symbol)

    def get_all_positions(self) -> Dict[str, Position]:
        """Copy of the position map (legacy shape)."""
        return self.positions.copy()

    def get_cash(self) -> float:
        """Current cash."""
        return super().get_cash()

    def get_total_value(self) -> float:
        """Cash plus last marks."""
        return super().get_total_value()

    def get_history(self) -> List[PortfolioSnapshot]:
        """Copy of snapshots."""
        return self.history.copy()

    def get_returns(self) -> pd.Series:
        """Snapshot-total returns (legacy shape)."""
        if len(self.history) < 2:
            return pd.Series(dtype=float)
        values = pd.Series([h.total_value for h in self.history],
                           index=[h.timestamp for h in self.history])
        return values.pct_change().dropna()

    def get_pnl(self) -> pd.Series:
        """Snapshot P&L series (legacy shape)."""
        if len(self.history) == 0:
            return pd.Series(dtype=float)
        return pd.Series([h.total_pnl for h in self.history],
                         index=[h.timestamp for h in self.history])
