"""Polymarket data provider wrapper."""
import logging
import pandas as pd
from typing import Dict, List, Optional
from .provider import DataProvider
from .polymarket_loader import PolymarketLoader

logger = logging.getLogger(__name__)


class PolymarketProvider(DataProvider):
    """Polymarket data provider wrapping the existing PolymarketLoader.

    Parameters
    ----------
    db_path : str, optional
        Path to DuckDB database.
    """

    def __init__(self, db_path: Optional[str] = None):
        # FIX 1: PolymarketLoader.__init__ accepts cache_dir, not db_path
        self._loader = PolymarketLoader(cache_dir=db_path or "cache/polymarket")

    def fetch(self, symbols: List[str], start_date: str, end_date: str,
              **kwargs) -> Dict[str, pd.DataFrame]:
        """Fetch prediction market data.

        Parameters
        ----------
        symbols : list of str
            Market slugs or IDs.
        start_date : str
            Start date.
        end_date : str
            End date.

        Returns
        -------
        dict
        """
        data = {}
        for market_id in symbols:
            try:
                # FIX 2: get_prices doesn't exist; use build_market_data instead
                prices = self._loader.build_market_data(market_id, outcome='Up', include_orderbook=True)
                if prices is not None and not prices.empty:
                    # FIX 4: Filter by start_date / end_date
                    prices = prices.loc[start_date:end_date]
                    data[market_id] = prices
            except Exception as e:
                logger.warning("Failed to fetch polymarket data for %s: %s", market_id, e)
        return data

    def get_universe(self, **kwargs) -> List[str]:
        """Get available Polymarket markets."""
        try:
            # FIX 3: get_markets doesn't exist; use get_liquid_markets and 'market_id' column
            markets = self._loader.get_liquid_markets(min_volume=1000)
            if markets is not None and not markets.is_empty():
                return markets['market_id'].to_list()
        except Exception as e:
            logger.warning("Failed to fetch Polymarket universe: %s", e)
        return []

    def get_asset_class(self) -> str:
        return 'prediction_market'
