"""Execution venues (Phase 3a, additive).

A venue resolves executable prices from a market-data bar. ``MarketVenue``
reproduces the legacy ``ExecutionSimulator`` price rule verbatim
(``Close.iloc[-1]``, else ``bar[symbol].iloc[-1]``, else unfillable).
"""
import logging
import pandas as pd
from typing import Dict, Optional, Protocol, Tuple

logger = logging.getLogger(__name__)


class ExecutionVenue(Protocol):
    """Price-resolution contract for ``Ledger``."""

    def resolve_price(self, symbol: str,
                      bar: pd.DataFrame) -> Optional[Tuple[float, float]]:
        """Return ``(mid_price, adv_usd)`` or None when unfillable."""
        ...


class MarketVenue:
    """Default venue: fill at the bar close (legacy semantics)."""

    def __init__(self, adv_usd: float = 0.0):
        # adv_usd <= 0 disables participation-scaled impact/slippage.
        self.adv_usd = adv_usd
        self._warned_multi_close = False

    def resolve_price(self, symbol: str,
                      bar: pd.DataFrame) -> Optional[Tuple[float, float]]:
        if symbol not in bar.index and symbol not in bar.columns:
            return None
        if 'Close' in bar.columns:
            if len(bar.columns) > 1 and not self._warned_multi_close:
                self._warned_multi_close = True
                logger.warning(
                    "MarketVenue: multi-column bar, using shared 'Close'")
            price = bar['Close'].iloc[-1]
        elif symbol in bar.columns:
            price = bar[symbol].iloc[-1]
        else:
            return None
        try:
            price = float(price)
        except (TypeError, ValueError):
            return None
        return price, float(self.adv_usd)


def mark_price_for(symbol: str, bar: pd.DataFrame,
                   fallback: float) -> float:
    """Resolve a mark-to-market price (tracker-compatible rule).

    Prefers a ``{symbol}_Close`` column, then a ``symbol`` column, then a
    shared ``Close`` column, else ``fallback``. Mirrors
    ``PortfolioTracker.update_market_values``.
    """
    close_col = f"{symbol}_Close"
    if close_col in bar.columns:
        return float(bar[close_col].iloc[-1])
    if symbol in bar.columns:
        return float(bar[symbol].iloc[-1])
    if 'Close' in bar.columns:
        return float(bar['Close'].iloc[-1])
    return fallback


def venue_adv_for(symbol: str, adv_map: Optional[Dict[str, float]]) -> float:
    """Look up per-symbol ADV (0.0 disables participation scaling)."""
    if not adv_map:
        return 0.0
    try:
        return float(adv_map.get(symbol, 0.0))
    except (TypeError, ValueError):
        return 0.0
