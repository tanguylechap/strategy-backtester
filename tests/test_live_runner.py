"""Tests for the paper runner cache, rate limiter, and closed-market guard."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from quant_research.live import runner
from quant_research.live.config import PAPER_BASE_URL, AlpacaPaperSettings
from quant_research.live.ratelimit import SlidingWindowRateLimiter


def _row(symbol, ts):
    return {
        "symbol": symbol,
        "timestamp": pd.Timestamp(ts),
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 1000.0,
        "trade_count": 10,
        "vwap": 100.2,
    }


def test_rate_limiter_blocks_beyond_limit():
    now = [0.0]
    sleeps = []

    def clock():
        return now[0]

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    limiter = SlidingWindowRateLimiter(max_calls=2, period_seconds=10.0, clock=clock, sleep=sleep)
    limiter.wait()
    limiter.wait()
    limiter.wait()
    assert sleeps and sleeps[0] == pytest.approx(10.0)


def test_update_bar_cache_is_incremental(tmp_path, monkeypatch):
    calls = []
    now = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)
    first = pd.DataFrame([_row("SPY", "2026-01-05T20:59:00Z")])

    def fake_fetch(broker, symbols, start, end, **kwargs):
        calls.append((start, end))
        if len(calls) == 1:
            return first
        return pd.DataFrame([_row("SPY", "2026-01-05T21:00:00Z")])

    monkeypatch.setattr(runner, "fetch_delayed_bars", fake_fetch)
    cache_path = tmp_path / "bars.parquet"
    bars1, new1, cutoff1 = runner.update_bar_cache(
        object(), ["SPY"], cache_path, warmup_days=1, now=now
    )
    assert new1 == 1
    assert len(bars1) == 1
    assert calls[0][1] == cutoff1

    now2 = now + timedelta(minutes=1)
    bars2, new2, cutoff2 = runner.update_bar_cache(
        object(), ["SPY"], cache_path, warmup_days=1, now=now2
    )
    assert new2 == 1
    assert len(bars2) == 2
    assert calls[1][0] == pd.Timestamp("2026-01-05T20:59:00Z").to_pydatetime() + timedelta(minutes=1)


def test_run_cycle_submit_refuses_when_market_closed():
    settings = AlpacaPaperSettings("fund", "K", "S", PAPER_BASE_URL)
    broker = SimpleNamespace(get_clock=lambda: SimpleNamespace(is_open=False))
    result = runner.run_cycle(
        broker, settings, ["ma_crossover"], submit=True, cache_dir=Path("unused")
    )
    assert result == {"submitted": 0, "dry_run": False, "market_open": False}


def test_update_bar_cache_rebuilds_incomplete_cache(tmp_path, monkeypatch):
    cache_path = tmp_path / "bars.parquet"
    now = datetime(2026, 1, 6, 0, 0, tzinfo=timezone.utc)
    partial = pd.DataFrame([_row("SPY", "2026-01-05T20:00:00Z")])
    partial.to_parquet(cache_path, index=False)
    calls = []

    def fake_fetch(broker, symbols, start, end, **kwargs):
        calls.append((start, end))
        return pd.DataFrame([_row("SPY", "2026-01-05T20:59:00Z"), _row("AAPL", "2026-01-05T20:59:00Z")])

    monkeypatch.setattr(runner, "fetch_delayed_bars", fake_fetch)
    bars, new_count, _ = runner.update_bar_cache(
        object(), ["SPY", "AAPL"], cache_path, warmup_days=1, now=now
    )
    assert new_count == 2
    assert calls and calls[0][0] == now - timedelta(minutes=15) - timedelta(days=1)
    assert set(bars["symbol"]) == {"SPY", "AAPL"}


def test_apply_regime_multipliers_uses_previous_close():
    from quant_research.backtesting._shared import apply_regime_multipliers
    idx = pd.date_range("2024-01-01", periods=3, freq="B")
    returns = pd.Series([0.01, 0.02, 0.03], index=idx)
    regimes = pd.Series(["State 0", "State 1", "State 1"], index=idx)
    scaled = apply_regime_multipliers(returns, regimes, {"State 0": 1.0, "State 1": 3.0})
    # day 0 has no prior regime -> 1x; day 1 uses day-0 State 0 -> 1x;
    # day 2 uses day-1 State 1 -> 3x
    assert scaled.iloc[0] == pytest.approx(0.01)
    assert scaled.iloc[1] == pytest.approx(0.02)
    assert scaled.iloc[2] == pytest.approx(0.09)


def test_compute_regime_scales_uses_state_multiplier(tmp_path, monkeypatch):
    from quant_research.live.regime import RegimeState
    from quant_research.live.portfolio_config import default_live_config, resolve_regime_overlays
    idx = pd.bdate_range("2023-01-02", periods=600)
    returns = pd.Series(0.001, index=idx)
    monkeypatch.setattr(runner, "_benchmark_daily_returns", lambda *args, **kwargs: returns)
    monkeypatch.setattr(
        runner, "latest_regime_state",
        lambda *args, **kwargs: RegimeState(as_of="2025-01-01", state="State 1",
                                            probabilities={"State 0": 0.1, "State 1": 0.8, "State 2": 0.1},
                                            confidence=0.8),
    )
    overlays = resolve_regime_overlays(default_live_config())
    scales, info = runner._compute_regime_scales(
        object(), overlays, tmp_path, datetime(2025, 1, 2, tzinfo=timezone.utc),
    )
    assert scales["buy_hold"] == 3.0
    assert info["buy_hold"]["state"] == "State 1"


def test_benchmark_daily_cache_refreshes_on_new_day(tmp_path, monkeypatch):
    import os
    from zoneinfo import ZoneInfo
    now = datetime.now(timezone.utc)
    today_et = now.astimezone(ZoneInfo("America/New_York")).date()
    idx = pd.bdate_range(end=pd.Timestamp(today_et) - pd.Timedelta(days=1), periods=5, tz="UTC")
    rows = [{"symbol": "SPY", "timestamp": ts, "open": 100, "high": 101, "low": 99,
             "close": 100 + i, "volume": 1000, "trade_count": 1, "vwap": 100}
            for i, ts in enumerate(idx)]
    cache_path = tmp_path / "regime" / "SPY_daily.parquet"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(cache_path, index=False)
    # Make the cached file look two days old.
    old = now.timestamp() - 2 * 86400
    os.utime(cache_path, (old, old))
    calls = []

    def fake_fetch(*args, **kwargs):
        calls.append(True)
        return pd.DataFrame(rows)

    monkeypatch.setattr(runner, "fetch_delayed_daily_bars", fake_fetch)
    returns = runner._benchmark_daily_returns(object(), "SPY", tmp_path, now)
    assert calls, "stale daily cache must be refreshed"
    assert len(returns) >= 1
