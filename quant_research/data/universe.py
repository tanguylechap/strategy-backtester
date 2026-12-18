"""Universe builder for filtering and constructing investment universes."""
import logging
import pandas as pd
from typing import List, Dict, Optional, Any, Callable
from .provider import DataProvider

logger = logging.getLogger(__name__)

_FILTER_KEYS = ('min_volume', 'min_price', 'max_price', 'min_market_cap')


class UniverseBuilder:
    """Builds and filters investment universes.

    Parameters
    ----------
    providers : dict
        Mapping of asset class to DataProvider.
    """

    def __init__(self, providers: Optional[Dict[str, DataProvider]] = None):
        self._providers = providers or {}

    def register_provider(self, asset_class: str, provider: DataProvider) -> None:
        """Register a data provider for an asset class."""
        self._providers[asset_class] = provider

    def get_universe(self, asset_class: str, **kwargs) -> List[str]:
        """Get universe for an asset class.

        Parameters
        ----------
        asset_class : str
            Asset class name.

        Returns
        -------
        list of str
        """
        if asset_class not in self._providers:
            logger.warning("No provider registered for asset class: %s", asset_class)
            return []

        provider = self._providers[asset_class]
        return provider.get_universe(**kwargs)

    # ------------------------------------------------------------------
    # Point-in-time membership helpers
    # ------------------------------------------------------------------
    def _align_boolean(self, data: Dict[str, pd.DataFrame], column: str,
                       func: Callable[[pd.DataFrame], pd.Series]) -> pd.DataFrame:
        """Build a date-indexed boolean DataFrame (columns = symbols in ``data``).

        Each column is True only on dates where the criterion computed from
        ``func`` (using only data up to that date) holds. Symbols missing the
        required column are excluded (all-False) with a warning.
        """
        index = pd.DatetimeIndex([])
        for df in data.values():
            index = index.union(df.index)
        frame = pd.DataFrame(False, index=index, columns=list(data.keys()))
        for symbol, df in data.items():
            if column not in df.columns:
                logger.warning("Excluding %s from universe: no %s column in fetched data",
                               symbol, column)
                continue
            frame[symbol] = func(df).reindex(index).fillna(False).astype(bool)
        return frame

    def liquidity_membership(self, data: Dict[str, pd.DataFrame],
                             min_volume: float = 1_000_000,
                             window: int = 63) -> pd.DataFrame:
        """Date-indexed membership (columns = symbols) by trailing ``window``-day
        mean volume >= ``min_volume`` as of each date."""
        return self._align_boolean(
            data, 'Volume',
            lambda df: df['Volume'].rolling(window, min_periods=1).mean() >= min_volume,
        )

    def price_membership(self, data: Dict[str, pd.DataFrame],
                         min_price: float = 5.0,
                         max_price: float = 1000.0) -> pd.DataFrame:
        """Date-indexed membership (columns = symbols) by close price within
        [``min_price``, ``max_price``] as of each date."""
        return self._align_boolean(
            data, 'Close',
            lambda df: (df['Close'] >= min_price) & (df['Close'] <= max_price),
        )

    def market_cap_membership(self, data: Dict[str, pd.DataFrame],
                              min_market_cap: float = 1_000_000_000) -> pd.DataFrame:
        """Date-indexed membership (columns = symbols) by last-known
        (forward-filled) ``Market_Cap`` >= ``min_market_cap`` as of each date."""
        return self._align_boolean(
            data, 'Market_Cap',
            lambda df: df['Market_Cap'].ffill() >= min_market_cap,
        )

    def _fetch(self, asset_class: str, symbols: List[str],
               filters: Dict[str, Any], kwargs: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
        """Fetch data for filter evaluation; warn on symbols with no data."""
        start_date = filters.get('start_date', kwargs.get('start_date', '2024-01-01'))
        end_date = filters.get('end_date', kwargs.get('end_date', '2024-12-31'))
        max_fetch = filters.get('max_fetch', kwargs.get('max_fetch', 50))

        provider = self._providers.get(asset_class)
        if not provider:
            logger.warning("No provider registered for asset class: %s", asset_class)
            return {}

        fetch_symbols = symbols[:max_fetch] if max_fetch > 0 else symbols
        data = provider.fetch(fetch_symbols, start_date, end_date)
        for symbol in symbols:
            if symbol not in data:
                logger.warning("Excluding %s from universe: no data fetched", symbol)
        return data

    def build_membership(self, asset_class: str,
                         filters: Optional[Dict[str, Any]] = None,
                         **kwargs) -> pd.DataFrame:
        """Build a combined date-indexed boolean membership DataFrame.

        Columns are the fetched symbols; each row is True only where every active
        filter passes using data up to that date. Symbols not present in the
        fetched data never appear and cannot pass. Returns an empty DataFrame if
        no filters are requested.
        """
        symbols = self.get_universe(asset_class, **kwargs)
        filters = filters or {}
        data = self._fetch(asset_class, symbols, filters, kwargs)

        memberships = []
        if 'min_volume' in filters:
            memberships.append(self.liquidity_membership(data, filters['min_volume']))
        if 'min_price' in filters or 'max_price' in filters:
            memberships.append(self.price_membership(
                data,
                filters.get('min_price', 5.0),
                filters.get('max_price', 1000.0),
            ))
        if 'min_market_cap' in filters:
            memberships.append(self.market_cap_membership(data, filters['min_market_cap']))

        if not memberships:
            return pd.DataFrame()

        combined = memberships[0]
        for membership in memberships[1:]:
            combined = combined & membership
        return combined

    # ------------------------------------------------------------------
    # Legacy static filters (deprecated, kept for compatibility)
    # ------------------------------------------------------------------
    def filter_by_liquidity(self, symbols: List[str],
                            data: Dict[str, pd.DataFrame],
                            min_volume: float = 1_000_000,
                            window: int = 63) -> List[str]:
        """[DEPRECATED] Filter symbols by trailing ``window``-day mean volume as
        of the last available date. Static selection only; prefer
        ``liquidity_membership`` for point-in-time membership. Symbols without
        fetched data are excluded, never passed through."""
        filtered = []
        for symbol in symbols:
            if symbol in data and 'Volume' in data[symbol].columns:
                avg_volume = data[symbol]['Volume'].rolling(
                    window, min_periods=1).mean().iloc[-1]
                if avg_volume >= min_volume:
                    filtered.append(symbol)
            else:
                logger.warning("Excluding %s from universe: no volume data", symbol)
        return filtered

    def filter_by_market_cap(self, symbols: List[str],
                             data: Dict[str, pd.DataFrame],
                             min_market_cap: float = 1_000_000_000) -> List[str]:
        """[DEPRECATED] Filter symbols by last-known (forward-filled) market cap
        as of the last available date. Static selection only; prefer
        ``market_cap_membership`` for point-in-time membership. Symbols without
        fetched data or a ``Market_Cap`` column are excluded, never passed
        through."""
        filtered = []
        for symbol in symbols:
            if symbol in data and not data[symbol].empty:
                df = data[symbol]
                if 'Market_Cap' in df.columns:
                    latest_cap = df['Market_Cap'].ffill().iloc[-1]
                    if pd.notna(latest_cap) and latest_cap >= min_market_cap:
                        filtered.append(symbol)
                else:
                    logger.warning("Excluding %s from universe: no Market_Cap column", symbol)
            else:
                logger.warning("Excluding %s from universe: no data fetched", symbol)
        return filtered

    def filter_by_price(self, symbols: List[str],
                        data: Dict[str, pd.DataFrame],
                        min_price: float = 5.0,
                        max_price: float = 1000.0) -> List[str]:
        """[DEPRECATED] Filter symbols by close price as of the last available
        date. Static selection only; prefer ``price_membership`` for point-in-time
        membership. Symbols without fetched data are excluded, never passed
        through."""
        filtered = []
        for symbol in symbols:
            if symbol in data and 'Close' in data[symbol].columns:
                last_price = data[symbol]['Close'].iloc[-1]
                if pd.notna(last_price) and min_price <= last_price <= max_price:
                    filtered.append(symbol)
            else:
                logger.warning("Excluding %s from universe: no close price data", symbol)
        return filtered

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def build(self, asset_class: str, filters: Optional[Dict[str, Any]] = None,
              **kwargs) -> List[str]:
        """Build universe with filters.

        Returns the static symbol list passing all active filters as of the last
        available date in the fetched data. Use ``build_membership`` for
        per-date membership. Only symbols present in the fetched data are
        candidates; unfetched symbols are excluded with a warning.

        Parameters
        ----------
        asset_class : str
            Asset class.
        filters : dict, optional
            Filters to apply (min_volume, min_price, max_price, min_market_cap,
            start_date, end_date, max_fetch).

        Returns
        -------
        list of str
        """
        symbols = self.get_universe(asset_class, **kwargs)
        if not symbols:
            return symbols

        filters = filters or {}
        if not any(key in filters for key in _FILTER_KEYS):
            data = self._fetch(asset_class, symbols, filters, kwargs)
            return [symbol for symbol in symbols if symbol in data]

        membership = self.build_membership(asset_class, filters, **kwargs)
        if membership.empty:
            return []
        as_of = membership.iloc[-1]
        return [symbol for symbol in membership.columns if bool(as_of.loc[symbol])]
