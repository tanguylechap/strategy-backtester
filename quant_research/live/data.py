"""Delayed 1-minute SIP data and the US equity/ETF universe.

The free Alpaca plan exposes full-market SIP history older than 15 minutes.
All requests in this module therefore clamp their end time to ``now - 15 min``
and never request the restricted recent window.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

import pandas as pd

from .broker import AlpacaPaperBroker

logger = logging.getLogger(__name__)

DELAYED_MINUTES = 15
DEFAULT_BATCH_SIZE = 1000
UNIVERSE_COLUMNS = [
    "symbol",
    "name",
    "exchange",
    "tradable",
    "marginable",
    "shortable",
    "fractionable",
    "asset_class",
]
BAR_COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"]


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def delayed_cutoff(now: Optional[datetime] = None) -> datetime:
    """Latest timestamp available on the free plan (UTC)."""
    current = _as_utc(now or datetime.now(timezone.utc))
    return current - timedelta(minutes=DELAYED_MINUTES)


def build_universe(assets: Iterable[Any]) -> pd.DataFrame:
    """Normalize Alpaca assets into the tradable, non-OTC US equity universe."""
    rows: list[dict[str, Any]] = []
    for asset in assets:
        exchange = str(_enum_value(getattr(asset, "exchange", "")) or "")
        if exchange == "OTC":
            continue
        if not bool(getattr(asset, "tradable", False)):
            continue
        symbol = str(getattr(asset, "symbol", "") or "").strip().upper()
        if not symbol:
            continue
        rows.append(
            {
                "symbol": symbol,
                "name": str(getattr(asset, "name", "") or ""),
                "exchange": exchange,
                "tradable": True,
                "marginable": bool(getattr(asset, "marginable", False)),
                "shortable": bool(getattr(asset, "shortable", False)),
                "fractionable": bool(getattr(asset, "fractionable", False)),
                "asset_class": str(_enum_value(getattr(asset, "asset_class", "")) or ""),
            }
        )
    frame = pd.DataFrame(rows, columns=UNIVERSE_COLUMNS)
    if frame.empty:
        return frame
    return frame.drop_duplicates("symbol").sort_values("symbol").reset_index(drop=True)


def fetch_universe(broker: AlpacaPaperBroker) -> pd.DataFrame:
    """Fetch and normalize the current active US equity/ETF universe."""
    return build_universe(broker.get_assets())


def load_or_fetch_universe(
    broker: AlpacaPaperBroker,
    cache_dir: str | Path = "cache/live",
    max_age_hours: float = 24.0,
) -> pd.DataFrame:
    """Return a cached universe younger than ``max_age_hours`` or refresh it."""
    cache_path = Path(cache_dir) / "universe.parquet"
    if cache_path.exists():
        age_hours = (datetime.now(timezone.utc).timestamp() - cache_path.stat().st_mtime) / 3600.0
        if age_hours <= max_age_hours:
            try:
                return pd.read_parquet(cache_path)
            except Exception as exc:  # corrupted/incompatible cache: refresh
                logger.warning("Could not read universe cache %s: %s", cache_path, exc)
    universe = fetch_universe(broker)
    if not universe.empty:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        universe.to_parquet(cache_path, index=False)
    return universe


def universe_summary(universe: pd.DataFrame) -> dict[str, int]:
    if universe is None or universe.empty:
        return {"total": 0, "fractionable": 0, "shortable": 0, "marginable": 0}
    return {
        "total": int(len(universe)),
        "fractionable": int(universe["fractionable"].sum()),
        "shortable": int(universe["shortable"].sum()),
        "marginable": int(universe["marginable"].sum()),
    }


def _normalize_bars(frame: pd.DataFrame, symbols: list[str]) -> pd.DataFrame:
    if frame is None or frame.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    out = frame.copy()
    if isinstance(out.index, pd.MultiIndex):
        out = out.reset_index()
    else:
        out = out.reset_index()
        if "symbol" not in out.columns and len(symbols) == 1:
            out["symbol"] = symbols[0]
    if "symbol" not in out.columns or "timestamp" not in out.columns:
        raise RuntimeError("Unexpected Alpaca bars frame without symbol/timestamp columns")
    for col in BAR_COLUMNS:
        if col not in out.columns:
            out[col] = pd.NA
    return out[BAR_COLUMNS].copy()


def _rfc3339(value: datetime) -> str:
    return _as_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _page_to_bars(response: Any, symbols: list[str]) -> tuple[pd.DataFrame, Optional[str]]:
    if not isinstance(response, dict):
        raise RuntimeError(f"Unexpected Alpaca bars response type: {type(response).__name__}")
    records: list[tuple[Any, ...]] = []
    raw_bars = response.get("bars") or {}
    for symbol, rows in raw_bars.items():
        for row in rows or []:
            records.append(
                (
                    symbol,
                    row.get("t"),
                    row.get("o"),
                    row.get("h"),
                    row.get("l"),
                    row.get("c"),
                    row.get("v"),
                    row.get("n"),
                    row.get("vw"),
                )
            )
    page = pd.DataFrame(
        records,
        columns=["symbol", "timestamp", "open", "high", "low", "close", "volume", "trade_count", "vwap"],
    )
    return page, response.get("next_page_token")


def fetch_delayed_bars(
    broker: AlpacaPaperBroker,
    symbols: Iterable[str],
    start: datetime,
    end: Optional[datetime] = None,
    *,
    now: Optional[datetime] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    regular_hours_only: bool = True,
    rate_limiter: Any = None,
) -> pd.DataFrame:
    """Fetch 1-minute delayed SIP bars for ``symbols`` in batches.

    The end time is clamped to the free delayed cutoff. Pagination is done
    explicitly and every page passes through a sliding-window limiter so a
    large warm-up cannot exceed Alpaca's free 200 calls/minute data limit.
    """
    from .ratelimit import SlidingWindowRateLimiter

    tickers = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    if not tickers:
        return pd.DataFrame(columns=BAR_COLUMNS)

    start_utc = _as_utc(start)
    cutoff = delayed_cutoff(now)
    end_utc = cutoff if end is None else min(_as_utc(end), cutoff)
    if start_utc >= end_utc:
        return pd.DataFrame(columns=BAR_COLUMNS)

    limiter = rate_limiter or SlidingWindowRateLimiter(max_calls=180, period_seconds=60.0)
    batch_frames: list[pd.DataFrame] = []
    for offset in range(0, len(tickers), batch_size):
        batch = tickers[offset:offset + batch_size]
        page_token: Optional[str] = None
        page_frames: list[pd.DataFrame] = []
        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(batch),
                "timeframe": "1Min",
                "start": _rfc3339(start_utc),
                "end": _rfc3339(end_utc),
                "feed": "sip",
                "adjustment": "split",
                "sort": "asc",
                "limit": 10000,
            }
            if page_token:
                params["page_token"] = page_token
            limiter.wait()
            response = broker.data.get("/stocks/bars", data=params)
            page, page_token = _page_to_bars(response, batch)
            if not page.empty:
                page["timestamp"] = pd.to_datetime(page["timestamp"], utc=True)
                if regular_hours_only:
                    ny = page["timestamp"].dt.tz_convert("America/New_York")
                    minutes = ny.dt.hour * 60 + ny.dt.minute
                    page = page.loc[(minutes >= 9 * 60 + 30) & (minutes < 16 * 60)]
                if not page.empty:
                    page_frames.append(page)
            if not page_token:
                break
        if page_frames:
            batch_frames.append(pd.concat(page_frames, ignore_index=True))

    bars = pd.concat(batch_frames, ignore_index=True) if batch_frames else pd.DataFrame(columns=BAR_COLUMNS)
    if bars.empty:
        return bars

    bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
    bars = bars.drop_duplicates(["symbol", "timestamp"]).sort_values(["symbol", "timestamp"])
    return bars.reset_index(drop=True)


def fetch_delayed_snapshot(
    broker: AlpacaPaperBroker,
    symbols: Iterable[str],
) -> dict[str, dict[str, Any]]:
    """Fetch 15-minute delayed full-market snapshots for ``symbols``."""
    from alpaca.data.enums import DataFeed
    from alpaca.data.requests import StockSnapshotRequest

    tickers = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    if not tickers:
        return {}
    request = StockSnapshotRequest(symbol_or_symbols=tickers, feed=DataFeed.DELAYED_SIP)
    snapshots = broker.data.get_stock_snapshot(request)
    result: dict[str, dict[str, Any]] = {}
    for symbol, snap in dict(snapshots).items():
        latest_trade = getattr(snap, "latest_trade", None)
        minute_bar = getattr(snap, "minute_bar", None)
        result[str(symbol)] = {
            "trade_timestamp": getattr(latest_trade, "timestamp", None),
            "trade_price": getattr(latest_trade, "price", None),
            "minute_bar_timestamp": getattr(minute_bar, "timestamp", None),
            "minute_bar_close": getattr(minute_bar, "close", None),
        }
    return result


def fetch_delayed_daily_bars(
    broker: AlpacaPaperBroker,
    symbols: Iterable[str],
    start: datetime,
    end: Optional[datetime] = None,
    *,
    now: Optional[datetime] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    rate_limiter: Any = None,
) -> pd.DataFrame:
    """Fetch 1-day delayed SIP bars for benchmark / regime history."""
    from .ratelimit import SlidingWindowRateLimiter

    tickers = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    if not tickers:
        return pd.DataFrame(columns=BAR_COLUMNS)
    start_utc = _as_utc(start)
    cutoff = delayed_cutoff(now)
    end_utc = cutoff if end is None else min(_as_utc(end), cutoff)
    if start_utc >= end_utc:
        return pd.DataFrame(columns=BAR_COLUMNS)
    limiter = rate_limiter or SlidingWindowRateLimiter(max_calls=180, period_seconds=60.0)
    frames: list[pd.DataFrame] = []
    for offset in range(0, len(tickers), batch_size):
        batch = tickers[offset:offset + batch_size]
        page_token: Optional[str] = None
        while True:
            params: dict[str, Any] = {
                "symbols": ",".join(batch),
                "timeframe": "1Day",
                "start": _rfc3339(start_utc),
                "end": _rfc3339(end_utc),
                "feed": "sip",
                "adjustment": "split",
                "sort": "asc",
                "limit": 10000,
            }
            if page_token:
                params["page_token"] = page_token
            limiter.wait()
            response = broker.data.get("/stocks/bars", data=params)
            page, page_token = _page_to_bars(response, batch)
            if not page.empty:
                page["timestamp"] = pd.to_datetime(page["timestamp"], utc=True)
                frames.append(page)
            if not page_token:
                break
    if not frames:
        return pd.DataFrame(columns=BAR_COLUMNS)
    bars = pd.concat(frames, ignore_index=True)
    bars = bars.drop_duplicates(["symbol", "timestamp"]).sort_values(["symbol", "timestamp"])
    return bars.reset_index(drop=True)
