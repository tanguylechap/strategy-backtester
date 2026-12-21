"""Tests for delayed SIP bars, universe filtering, and the live universe cache."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pandas as pd

from quant_research.live.data import (
    build_universe,
    delayed_cutoff,
    fetch_delayed_bars,
    load_or_fetch_universe,
    universe_summary,
)


def _bars_frame(symbols, timestamps):
    index = pd.MultiIndex.from_product(
        [symbols, timestamps], names=["symbol", "timestamp"]
    )
    n = len(index)
    return pd.DataFrame(
        {
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.5] * n,
            "volume": [1000] * n,
            "trade_count": [10] * n,
            "vwap": [100.2] * n,
        },
        index=index,
    )


class _FakeDataClient:
    def __init__(self, frame):
        self.frame = frame
        self.requests = []

    def get(self, path, data=None):
        import pandas as pd
        self.requests.append(data)
        symbols = data["symbols"].split(",")
        sub = self.frame.loc[self.frame.index.get_level_values("symbol").isin(symbols)]
        bars = {}
        for (symbol, timestamp), row in sub.iterrows():
            bars.setdefault(symbol, []).append(
                {
                    "t": pd.Timestamp(timestamp).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "o": row["open"],
                    "h": row["high"],
                    "l": row["low"],
                    "c": row["close"],
                    "v": row["volume"],
                    "n": row["trade_count"],
                    "vw": row["vwap"],
                }
            )
        return {"bars": bars, "next_page_token": None}


def _fake_broker(data_client=None):
    return SimpleNamespace(data=data_client)


def test_delayed_cutoff_is_exactly_15_minutes():
    now = datetime(2026, 1, 5, 15, 30, tzinfo=timezone.utc)
    assert delayed_cutoff(now) == datetime(2026, 1, 5, 15, 15, tzinfo=timezone.utc)


def test_build_universe_filters_otc_and_non_tradable():
    assets = [
        SimpleNamespace(symbol="AAPL", name="Apple", exchange=SimpleNamespace(value="NASDAQ"),
                        tradable=True, marginable=True, shortable=True, fractionable=True,
                        asset_class=SimpleNamespace(value="us_equity")),
        SimpleNamespace(symbol="SPY", name="SPDR", exchange="ARCA",
                        tradable=True, marginable=True, shortable=True, fractionable=True,
                        asset_class="us_equity"),
        SimpleNamespace(symbol="OTC1", name="OTC", exchange=SimpleNamespace(value="OTC"),
                        tradable=True, marginable=False, shortable=False, fractionable=False,
                        asset_class="us_equity"),
        SimpleNamespace(symbol="DEAD", name="Inactive", exchange="NYSE",
                        tradable=False, marginable=False, shortable=False, fractionable=False,
                        asset_class="us_equity"),
    ]
    universe = build_universe(assets)
    assert universe["symbol"].tolist() == ["AAPL", "SPY"]
    assert universe["exchange"].tolist() == ["NASDAQ", "ARCA"]
    summary = universe_summary(universe)
    assert summary["total"] == 2
    assert summary["fractionable"] == 2


def test_fetch_delayed_bars_clamps_end_filters_hours_and_batches():
    symbols = ["SPY", "AAPL", "MSFT"]
    times = [
        datetime(2026, 1, 5, 13, 0, tzinfo=timezone.utc),   # 08:00 ET premarket
        datetime(2026, 1, 5, 14, 30, tzinfo=timezone.utc),  # 09:30 ET
        datetime(2026, 1, 5, 20, 59, tzinfo=timezone.utc),  # 15:59 ET
        datetime(2026, 1, 5, 21, 0, tzinfo=timezone.utc),   # 16:00 ET after close
    ]
    frame = _bars_frame(symbols, times)
    client = _FakeDataClient(frame)
    now = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)
    start = datetime(2026, 1, 5, 0, 0, tzinfo=timezone.utc)

    bars = fetch_delayed_bars(
        _fake_broker(client),
        symbols,
        start=start,
        end=datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc),
        now=now,
        batch_size=2,
        regular_hours_only=True,
    )

    assert len(client.requests) == 2
    for request in client.requests:
        assert request["end"].startswith("2026-01-05T23:45:00")
    assert set(bars["symbol"]) == set(symbols)
    assert len(bars) == 3 * 2
    assert bars["timestamp"].min() == pd.Timestamp("2026-01-05 14:30:00+00:00")
    assert bars["timestamp"].max() == pd.Timestamp("2026-01-05 20:59:00+00:00")


def test_fetch_delayed_bars_empty_symbols_returns_empty():
    bars = fetch_delayed_bars(_fake_broker(), [], start=datetime.now(timezone.utc))
    assert bars.empty


def test_universe_cache_refreshes_only_once(tmp_path):
    calls = {"n": 0}

    class FakeBroker:
        def get_assets(self):
            calls["n"] += 1
            return [
                SimpleNamespace(symbol="AAPL", name="Apple", exchange="NASDAQ",
                                tradable=True, marginable=True, shortable=True,
                                fractionable=True, asset_class="us_equity")
            ]

    first = load_or_fetch_universe(FakeBroker(), cache_dir=tmp_path, max_age_hours=24)
    second = load_or_fetch_universe(FakeBroker(), cache_dir=tmp_path, max_age_hours=24)
    assert calls["n"] == 1
    assert first.equals(second)
    assert (tmp_path / "universe.parquet").exists()
