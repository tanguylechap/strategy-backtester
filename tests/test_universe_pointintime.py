"""Point-in-time universe filter tests using synthetic data (no network)."""
import pandas as pd
from quant_research.data.provider import DataProvider
from quant_research.data.universe import UniverseBuilder


class FakeProvider(DataProvider):
    """Minimal in-memory provider; no network access."""

    def __init__(self, universe, data):
        self._universe = universe
        self._data = data

    def fetch(self, symbols, start_date, end_date, **kwargs):
        return {s: self._data[s] for s in symbols if s in self._data}

    def get_universe(self, **kwargs):
        return kwargs.get('symbols', self._universe)

    def get_asset_class(self):
        return 'equity'


def make_ohlcv(dates, closes, volumes, market_cap=None):
    frame = pd.DataFrame({
        'Open': closes,
        'High': closes,
        'Low': closes,
        'Close': closes,
        'Volume': volumes,
    }, index=dates)
    if market_cap is not None:
        frame['Market_Cap'] = market_cap
    return frame


def test_liquidity_membership_is_point_in_time():
    dates = pd.date_range('2024-01-01', periods=200, freq='B')
    volumes = pd.Series([100_000] * 100 + [5_000_000] * 100, index=dates)
    data = {'VOL_LATE': make_ohlcv(dates, 100.0, volumes)}

    builder = UniverseBuilder()
    membership = builder.liquidity_membership(data, min_volume=1_000_000, window=63)

    assert membership.shape[1] == 1
    assert bool(membership.loc[dates[10], 'VOL_LATE']) is False
    assert bool(membership.loc[dates[199], 'VOL_LATE']) is True
    flips = membership['VOL_LATE'].diff().fillna(False)
    assert flips.sum() >= 1


def test_unfetched_symbols_never_pass_filters():
    dates = pd.date_range('2024-01-01', periods=50, freq='B')
    data = {'FETCHED': make_ohlcv(dates, 100.0, 5_000_000)}

    provider = FakeProvider(['FETCHED', 'UNFETCHED'], data)
    builder = UniverseBuilder({'equity': provider})

    result = builder.build('equity', {'min_volume': 1_000_000})
    assert result == ['FETCHED']
    assert 'UNFETCHED' not in result

    static = builder.filter_by_liquidity(['FETCHED', 'UNFETCHED'], data, min_volume=1_000_000)
    assert static == ['FETCHED']


def test_max_fetch_limits_and_excludes_remainder():
    dates = pd.date_range('2024-01-01', periods=50, freq='B')
    data = {
        'A': make_ohlcv(dates, 100.0, 5_000_000),
        'B': make_ohlcv(dates, 100.0, 5_000_000),
    }
    provider = FakeProvider(['A', 'B'], data)
    builder = UniverseBuilder({'equity': provider})

    result = builder.build('equity', {'min_volume': 1_000_000, 'max_fetch': 1})
    assert result == ['A']
    assert 'B' not in result


def test_price_membership_is_point_in_time():
    dates = pd.date_range('2024-01-01', periods=200, freq='B')
    closes = pd.Series([2000.0] * 100 + [100.0] * 100, index=dates)
    data = {'PRICE_HIGH': make_ohlcv(dates, closes, 5_000_000)}

    builder = UniverseBuilder()
    membership = builder.price_membership(data, min_price=5.0, max_price=1000.0)

    assert bool(membership.loc[dates[10], 'PRICE_HIGH']) is False
    assert bool(membership.loc[dates[199], 'PRICE_HIGH']) is True

    provider = FakeProvider(['PRICE_HIGH'], data)
    builder = UniverseBuilder({'equity': provider})
    assert builder.build('equity', {'min_price': 5.0, 'max_price': 1000.0}) == ['PRICE_HIGH']


def test_market_cap_filter_wired_and_ffill_last_known():
    dates = pd.date_range('2024-01-01', periods=100, freq='B')
    cap = pd.Series([2_000_000_000] + [float('nan')] * 99, index=dates)
    data = {
        'BIG': make_ohlcv(dates, 100.0, 5_000_000, market_cap=cap),
        'NO_CAP': make_ohlcv(dates, 100.0, 5_000_000),
    }

    builder = UniverseBuilder()
    membership = builder.market_cap_membership(data, min_market_cap=1_000_000_000)

    assert bool(membership.loc[dates[99], 'BIG']) is True
    assert not membership['NO_CAP'].any()

    provider = FakeProvider(['BIG', 'NO_CAP'], data)
    builder = UniverseBuilder({'equity': provider})

    with_cap = builder.build('equity', {'min_market_cap': 1_000_000_000})
    assert with_cap == ['BIG']

    without_cap = builder.build('equity', {'min_volume': 1_000_000})
    assert sorted(without_cap) == ['BIG', 'NO_CAP']


def test_build_combines_filters_with_and():
    dates = pd.date_range('2024-01-01', periods=50, freq='B')
    data = {
        'PASS_BOTH': make_ohlcv(dates, 100.0, 5_000_000),
        'FAIL_PRICE': make_ohlcv(dates, 2000.0, 5_000_000),
        'FAIL_VOLUME': make_ohlcv(dates, 100.0, 100_000),
    }
    provider = FakeProvider(list(data), data)
    builder = UniverseBuilder({'equity': provider})

    result = builder.build('equity', {
        'min_volume': 1_000_000,
        'min_price': 5.0,
        'max_price': 1000.0,
    })
    assert result == ['PASS_BOTH']
