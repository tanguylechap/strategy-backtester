"""YFinance data provider wrapper."""
import logging
import pandas as pd
from typing import Dict, List, Optional
from .provider import DataProvider
from .manager import DataManager

logger = logging.getLogger(__name__)


class YFinanceProvider(DataProvider):
    """YFinance data provider wrapping the existing DataManager.

    Parameters
    ----------
    cache_dir : str, optional
        Directory for caching data.
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self._manager = DataManager(cache_dir=cache_dir or "cache")

    def fetch(self, symbols: List[str], start_date: str, end_date: str,
              **kwargs) -> Dict[str, pd.DataFrame]:
        """Fetch equity data via yfinance.

        Parameters
        ----------
        symbols : list of str
            Equity symbols.
        start_date : str
            Start date.
        end_date : str
            End date.

        Returns
        -------
        dict
        """
        data = {}
        for symbol in symbols:
            try:
                df = self._manager._fetch_stock_data(
                    symbol, start_date, end_date,
                    use_cache=kwargs.get('use_cache', True),
                    verbose=kwargs.get('verbose', False),
                    max_return_cap=kwargs.get('max_return_cap', 0.5),
                )
                if df is not None and not df.empty:
                    data[symbol] = df
            except Exception as e:
                logger.warning("Failed to fetch %s: %s", symbol, e)
        return data

    def fetch_benchmark(self, ticker: str, start_date: str, end_date: str,
                        **kwargs) -> pd.DataFrame:
        return self._manager._fetch_benchmark_data(
            ticker, start_date, end_date,
            use_cache=kwargs.get('use_cache', True),
            verbose=kwargs.get('verbose', False),
            max_return_cap=kwargs.get('max_return_cap', 0.5),
        )

    def get_universe(self, **kwargs) -> List[str]:
        """Get default equity universe."""
        default_universe = [
            'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'META', 'NVDA', 'TSLA',
            'BRK-B', 'JPM', 'JNJ', 'V', 'PG', 'UNH', 'HD', 'MA',
            'DIS', 'NFLX', 'PYPL', 'ADBE', 'CRM', 'INTC', 'CMCSA',
            'PEP', 'ABT', 'KO', 'NKE', 'MRK', 'TMO', 'AVGO', 'COST',
        ]
        return kwargs.get('symbols', default_universe)

    def get_asset_class(self) -> str:
        return 'equity'
