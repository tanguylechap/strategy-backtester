"""Legacy execution simulator (Phase 3b: deprecated shim over Ledger).

Use :class:`Ledger` with ``CostModel.legacy_simulator()`` for new code.
This subclass preserves the exact legacy API and valuation rule
(``{symbol}_Close`` column first — note this differs from the tracker's
``symbol``-column-first rule, also preserved in ``PortfolioTracker``).
"""
import logging
import warnings
from typing import Dict, List, Optional

import pandas as pd
from datetime import datetime

from .costs import CostModel
from .ledger import Ledger
from .order import Fill, Order
from .venue import MarketVenue

logger = logging.getLogger(__name__)


class ExecutionSimulator(Ledger):
    """Deprecated: identical behavior via Ledger + legacy cost model."""

    def __init__(self, initial_cash: float = 1_000_000,
                 commission_rate: float = 0.0):
        warnings.warn("ExecutionSimulator is deprecated; use Ledger.",
                      DeprecationWarning, stacklevel=2)
        super().__init__(initial_cash=initial_cash,
                         costs=CostModel.legacy_simulator(commission_rate),
                         venue=MarketVenue())
        self.commission_rate = commission_rate

    def execute_order(self, order: Order, market_data: pd.DataFrame,
                      timestamp: datetime) -> Optional[Fill]:
        """Execute an order (delegates to ``Ledger.execute``)."""
        return self.execute(order, market_data, timestamp)

    def get_portfolio_value(self, market_data: pd.DataFrame) -> float:
        """Legacy valuation: ``{symbol}_Close`` first (verbatim rule)."""
        portfolio_value = self.cash
        positions = self.get_positions()
        n_positions = len(positions)

        for symbol, quantity in positions.items():
            if quantity == 0:
                continue

            price = 0.0
            # Try per-symbol column first (e.g., market_data['AAPL_Close'])
            close_col = f'{symbol}_Close'
            if close_col in market_data.columns:
                price = market_data[close_col].iloc[-1]
            elif symbol in market_data.columns:
                price = market_data[symbol].iloc[-1]
            elif 'Close' in market_data.columns:
                if n_positions > 1:
                    logger.warning(
                        "Multiple positions (%d) but using single Close price for all. "
                        "Provide per-symbol columns for accurate valuation.", n_positions
                    )
                price = market_data['Close'].iloc[-1]
            else:
                logger.warning("No price data for %s; using 0", symbol)

            portfolio_value += quantity * price

        return portfolio_value

    def get_positions(self) -> Dict[str, float]:
        """Symbol -> quantity floats (legacy shape)."""
        return super().get_positions()

    def get_cash(self) -> float:
        """Current cash."""
        return super().get_cash()

    def get_fills(self) -> List[Fill]:
        """Copy of fills."""
        return super().get_fills()
