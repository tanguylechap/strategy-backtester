"""Base DataProvider class."""
import logging
import pandas as pd
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class DataProvider(ABC):
    """Abstract base class for data providers.

    All data providers must implement these methods.
    """

    @abstractmethod
    def fetch(self, symbols: List[str], start_date: str, end_date: str,
              **kwargs) -> Dict[str, pd.DataFrame]:
        """Fetch data for multiple symbols.

        Parameters
        ----------
        symbols : list of str
            List of symbols to fetch.
        start_date : str
            Start date (YYYY-MM-DD).
        end_date : str
            End date (YYYY-MM-DD).

        Returns
        -------
        dict of str to pd.DataFrame
            Mapping of symbol to DataFrame with OHLCV data.
        """
        raise NotImplementedError

    @abstractmethod
    def get_universe(self, **kwargs) -> List[str]:
        """Get available symbols/universe.

        Returns
        -------
        list of str
            List of available symbols.
        """
        raise NotImplementedError

    @abstractmethod
    def get_asset_class(self) -> str:
        """Get asset class for this provider.

        Returns
        -------
        str
            Asset class name (equity, prediction_market, etc.).
        """
        raise NotImplementedError

    def validate_data(self, data: Dict[str, pd.DataFrame]) -> bool:
        """Validate fetched data.

        Parameters
        ----------
        data : dict
            Fetched data.

        Returns
        -------
        bool
            True if data is valid.
        """
        if not data:
            return False

        for symbol, df in data.items():
            if not isinstance(df, pd.DataFrame):
                return False
            if df.empty:
                return False
            required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
            available = [c for c in required_cols if c in df.columns]
            if len(available) < 4:
                return False

        return True
