"""Paper trading runner for the eight equity strategies.

Dry-run by default. ``--submit`` is required to place paper orders, and the
broker wrapper rejects anything except the Alpaca paper host.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time as time_module
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from zoneinfo import ZoneInfo

from .broker import AlpacaPaperBroker
from .config import ACCOUNTS, AlpacaPaperSettings, LiveConfigError, load_paper_settings
from .portfolio_config import (
    CONFIG_PATH,
    load_live_config,
    resolve_live_config,
)
from .data import (
    BAR_COLUMNS,
    delayed_cutoff,
    fetch_delayed_bars,
    fetch_delayed_daily_bars,
    load_or_fetch_universe,
)
from .portfolio_config import resolve_regime_overlays
from .regime import (
    RegimeSpec,
    latest_regime_state,
    multiplier_for_state,
)
from .execution import (
    PaperExecutor,
    asset_info_from_universe,
    latest_prices,
    plan_rebalance,
    signed_positions,
)
from .ratelimit import SlidingWindowRateLimiter
from .strategies import build_target_portfolio

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "cache" / "live"
DEFAULT_LOG_FILE = PROJECT_ROOT / "logs" / "paper.log"
logger = logging.getLogger("quant_research.live.runner")


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def configure_logging(log_file: Path) -> None:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)sZ %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    logger.propagate = False


def load_bar_cache(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=BAR_COLUMNS)
    try:
        frame = pd.read_parquet(path)
        if "timestamp" not in frame.columns:
            return pd.DataFrame(columns=BAR_COLUMNS)
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
        return frame
    except Exception as exc:
        logger.warning("Could not read bar cache %s: %s", path, exc)
        return pd.DataFrame(columns=BAR_COLUMNS)


def save_bar_cache(bars: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    bars.to_parquet(temp, index=False)
    temp.replace(path)


def update_bar_cache(
    broker: AlpacaPaperBroker,
    universe_symbols: list[str],
    cache_path: Path,
    *,
    warmup_days: float = 3.0,
    now: Optional[datetime] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
) -> tuple[pd.DataFrame, int, datetime]:
    """Load cached bars and fetch only bars newer than the cache tail."""
    current = _as_utc(now or datetime.now(timezone.utc))
    cutoff = delayed_cutoff(current)
    cached = load_bar_cache(cache_path)
    if not cached.empty and universe_symbols:
        covered = len(set(cached["symbol"]) & set(universe_symbols)) / max(len(universe_symbols), 1)
        if covered < 0.98:
            logger.warning(
                "bar cache covers only %.1f%% of the universe; rebuilding warm-up",
                covered * 100.0,
            )
            cached = pd.DataFrame(columns=BAR_COLUMNS)
    if not cached.empty:
        last_ts = cached["timestamp"].max().to_pydatetime()
        start = last_ts + timedelta(minutes=1)
    else:
        start = cutoff - timedelta(days=warmup_days)
    new_bars = pd.DataFrame(columns=BAR_COLUMNS)
    if start < cutoff and universe_symbols:
        new_bars = fetch_delayed_bars(
            broker,
            universe_symbols,
            start=start,
            end=cutoff,
            now=current,
            rate_limiter=rate_limiter,
        )
    frames = [frame for frame in (cached, new_bars) if frame is not None and not frame.empty]
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        combined = combined.drop_duplicates(["symbol", "timestamp"]).sort_values(
            ["symbol", "timestamp"]
        )
    else:
        combined = pd.DataFrame(columns=BAR_COLUMNS)
    if not new_bars.empty:
        save_bar_cache(combined, cache_path)
    return combined, int(len(new_bars)), cutoff


def _benchmark_daily_returns(
    broker: AlpacaPaperBroker,
    benchmark: str,
    cache_dir: Path,
    now: datetime,
) -> pd.Series:
    """Load/fetch delayed daily closes and return returns through completed sessions."""
    path = Path(cache_dir) / "regime" / f"{benchmark}_daily.parquet"
    now_et = now.astimezone(ZoneInfo("America/New_York"))
    today_date = now_et.date()
    bars = pd.DataFrame()
    if path.exists():
        try:
            cached = pd.read_parquet(path)
            cached_et_date = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).astimezone(
                ZoneInfo("America/New_York")
            ).date()
            if not cached.empty and cached_et_date == today_date:
                bars = cached
        except Exception:
            bars = pd.DataFrame()
    if bars.empty:
        start = now - timedelta(days=365 * 5)
        bars = fetch_delayed_daily_bars(broker, [benchmark], start=start, now=now)
        if not bars.empty:
            path.parent.mkdir(parents=True, exist_ok=True)
            bars.to_parquet(path, index=False)
    if bars.empty:
        return pd.Series(dtype=float)
    sub = bars.loc[bars["symbol"].astype(str).str.upper() == benchmark.upper()].copy()
    if sub.empty:
        return pd.Series(dtype=float)
    ts = pd.to_datetime(sub["timestamp"], utc=True).dt.tz_convert("America/New_York")
    sub["session_date"] = ts.dt.tz_localize(None).dt.normalize()
    sub = sub.loc[sub["session_date"].dt.date < today_date]
    sub = sub.drop_duplicates("session_date", keep="last").sort_values("session_date")
    if sub.empty:
        return pd.Series(dtype=float)
    close = pd.Series(sub["close"].astype(float).values, index=pd.DatetimeIndex(sub["session_date"]))
    returns = close.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    return returns


def _compute_regime_scales(
    broker: AlpacaPaperBroker,
    overlays: dict[str, dict[str, Any]],
    cache_dir: Path,
    now: datetime,
) -> tuple[dict[str, float], dict[str, dict[str, Any]]]:
    """Return per-strategy multiplier and state metadata for this session."""
    if not overlays:
        return {}, {}
    specs: dict[tuple[str, str], RegimeSpec] = {}
    for overlay in overlays.values():
        spec = RegimeSpec.from_overlay(overlay)
        specs[(spec.benchmark, spec.fingerprint)] = spec
    returns_cache: dict[str, pd.Series] = {}
    states: dict[tuple[str, str], Any] = {}
    for key, spec in specs.items():
        if spec.benchmark not in returns_cache:
            returns_cache[spec.benchmark] = _benchmark_daily_returns(
                broker, spec.benchmark, cache_dir, now,
            )
        returns = returns_cache[spec.benchmark]
        if returns.empty:
            raise_run = RuntimeError(f"No completed daily history for benchmark {spec.benchmark}")
            raise raise_run
        states[key] = latest_regime_state(
            returns, spec, cache_dir,
            as_of_date=now.astimezone(ZoneInfo("America/New_York")).date(),
        )
    scales: dict[str, float] = {}
    info: dict[str, dict[str, Any]] = {}
    for strategy, overlay in overlays.items():
        spec = RegimeSpec.from_overlay(overlay)
        state = states[(spec.benchmark, spec.fingerprint)]
        scales[strategy] = multiplier_for_state(overlay, state.state)
        info[strategy] = {
            "benchmark": spec.benchmark,
            "state": state.state,
            "multiplier": scales[strategy],
            "confidence": state.confidence,
            "probabilities": state.probabilities,
            "as_of": state.as_of,
        }
    return scales, info


def _summarize_plan(portfolio, plan, bars) -> str:
    weights = portfolio.weights
    gross = sum(abs(v) for v in weights.values())
    net = sum(weights.values())
    long_count = sum(1 for v in weights.values() if v > 0)
    short_count = sum(1 for v in weights.values() if v < 0)
    top = sorted(weights.items(), key=lambda item: abs(item[1]), reverse=True)[:5]
    top_text = ", ".join(f"{symbol}={weight:.5f}" for symbol, weight in top) or "none"
    phases = {"close": 0, "open": 0}
    for intent in plan.intents:
        phases[intent.phase] = phases.get(intent.phase, 0) + 1
    return (
        f"targets={len(weights)} long={long_count} short={short_count} "
        f"gross={gross:.4f} net={net:.4f} top=[{top_text}] | "
        f"orders={len(plan.intents)} close={phases['close']} open={phases['open']} "
        f"skipped={len(plan.skipped)}"
    )


def run_cycle(
    broker: AlpacaPaperBroker,
    settings: AlpacaPaperSettings,
    strategies: list[str],
    *,
    strategy_capital: Optional[dict[str, float]] = None,
    params_by_strategy: Optional[dict[str, dict[str, Any]]] = None,
    regime_overlays: Optional[dict[str, dict[str, Any]]] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    warmup_days: float = 3.0,
    submit: bool = False,
    require_new_bars: bool = False,
    now: Optional[datetime] = None,
    rate_limiter: Optional[SlidingWindowRateLimiter] = None,
    executor: Optional[PaperExecutor] = None,
) -> dict[str, Any]:
    """Run one scan/rebalance cycle. Never submits unless ``submit=True``."""
    current = _as_utc(now or datetime.now(timezone.utc))
    clock = broker.get_clock()
    is_open = bool(_enum_value(getattr(clock, "is_open", False)))
    if submit and not is_open:
        logger.warning("submit requested but market is closed; no orders placed")
        return {"submitted": 0, "dry_run": False, "market_open": False}

    universe = load_or_fetch_universe(broker, cache_dir=cache_dir, max_age_hours=24.0)
    symbols = universe["symbol"].tolist()
    bars, new_count, cutoff = update_bar_cache(
        broker,
        symbols,
        cache_dir / "bars_1min_rth.parquet",
        warmup_days=warmup_days,
        now=current,
        rate_limiter=rate_limiter,
    )
    if bars.empty:
        logger.info("cycle cutoff=%s no bars available", cutoff.isoformat())
        return {"submitted": 0, "dry_run": not submit, "market_open": is_open, "new_bars": 0}
    if require_new_bars and new_count == 0:
        logger.info("cycle cutoff=%s no new delayed bars yet; waiting", cutoff.isoformat())
        return {"submitted": 0, "dry_run": not submit, "market_open": is_open, "new_bars": 0}

    regime_scales: dict[str, float] = {}
    regime_info: dict[str, dict[str, Any]] = {}
    overlays = dict(regime_overlays or {})
    if overlays:
        try:
            regime_scales, regime_info = _compute_regime_scales(broker, overlays, cache_dir, current)
        except Exception as exc:
            logger.error("Regime overlay unavailable; no orders will be planned: %s", exc)
            if submit:
                raise
        if regime_scales:
            for strategy, info_item in regime_info.items():
                logger.info(
                    "regime strategy=%s benchmark=%s as_of=%s state=%s confidence=%.3f multiplier=%.2f",
                    strategy, info_item["benchmark"], info_item["as_of"], info_item["state"],
                    info_item["confidence"], info_item["multiplier"],
                )

    portfolio = build_target_portfolio(
        bars,
        strategies=strategies,
        strategy_capital=strategy_capital,
        params_by_strategy=params_by_strategy,
        normalize_weights=False,
        strategy_scale=regime_scales,
    )
    for name, error in portfolio.failures.items():
        logger.warning("strategy %s failed: %s", name, error)

    account = broker.get_account()
    equity = float(getattr(account, "equity", 0.0) or 0.0)
    positions = signed_positions(broker.get_positions())
    prices = latest_prices(bars)
    assets = asset_info_from_universe(universe)
    plan = plan_rebalance(portfolio.weights, prices, positions, assets, equity)
    logger.info(
        "cycle account=%s cutoff=%s bars=%d new=%d %s",
        settings.account_label,
        cutoff.isoformat(),
        len(bars),
        new_count,
        _summarize_plan(portfolio, plan, bars),
    )
    if plan.skipped:
        sample = ", ".join(f"{k}:{v}" for k, v in list(plan.skipped.items())[:5])
        logger.info("skipped sample: %s", sample)

    if not submit:
        logger.info("DRY RUN: no orders submitted")
        return {
            "submitted": 0,
            "dry_run": True,
            "market_open": is_open,
            "new_bars": new_count,
            "targets": len(portfolio.weights),
            "orders": len(plan.intents),
        }

    if not plan.intents:
        logger.info("no orders required")
        return {
            "submitted": 0,
            "dry_run": False,
            "market_open": is_open,
            "new_bars": new_count,
            "targets": len(portfolio.weights),
            "orders": 0,
        }

    run_id = current.strftime("%Y%m%dT%H%M%SZ")
    executor = executor or PaperExecutor(broker, max_orders_per_minute=180)
    report = executor.execute(plan, run_id=run_id)
    logger.info(
        "execution run_id=%s submitted=%d failed=%d skipped_opens=%d",
        run_id,
        len(report.submitted),
        len(report.failed),
        len(report.skipped_opens),
    )
    if report.failed:
        sample = report.failed[:3]
        logger.warning("order failures sample: %s", sample)
    return {
        "submitted": len(report.submitted),
        "failed": len(report.failed),
        "dry_run": False,
        "market_open": is_open,
        "new_bars": new_count,
        "targets": len(portfolio.weights),
        "run_id": run_id,
    }


def _wait_for_open(
    broker: AlpacaPaperBroker,
    *,
    max_wait_minutes: float = 90.0,
    sleep: Callable[[float], None] = time_module.sleep,
) -> bool:
    clock = broker.get_clock()
    if bool(_enum_value(getattr(clock, "is_open", False))):
        return True
    next_open = getattr(clock, "next_open", None)
    if next_open is None:
        return False
    if not isinstance(next_open, datetime):
        try:
            next_open = pd.Timestamp(next_open).to_pydatetime()
        except Exception:
            return False
    next_open = _as_utc(next_open)
    now = datetime.now(timezone.utc)
    wait_seconds = (next_open - now).total_seconds()
    if wait_seconds <= 0 or wait_seconds > max_wait_minutes * 60:
        return False
    logger.info("waiting %.0f seconds for market open at %s", wait_seconds, next_open.isoformat())
    remaining = wait_seconds
    while remaining > 0:
        sleep(min(remaining, 30.0))
        remaining -= 30.0
    return True


def run_loop(
    broker: AlpacaPaperBroker,
    settings: AlpacaPaperSettings,
    strategies: list[str],
    *,
    strategy_capital: Optional[dict[str, float]] = None,
    params_by_strategy: Optional[dict[str, dict[str, Any]]] = None,
    regime_overlays: Optional[dict[str, dict[str, Any]]] = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    warmup_days: float = 3.0,
    submit: bool = False,
    wait_for_open: bool = False,
    sleep: Callable[[float], None] = time_module.sleep,
) -> int:
    if wait_for_open and not _wait_for_open(broker, sleep=sleep):
        logger.warning("market is closed and next open is outside wait window; exiting")
        return 0

    while True:
        now = datetime.now(timezone.utc)
        clock = broker.get_clock()
        if not bool(_enum_value(getattr(clock, "is_open", False))):
            logger.info("market is closed; loop exiting")
            return 0
        try:
            run_cycle(
                broker,
                settings,
                strategies,
                strategy_capital=strategy_capital,
                params_by_strategy=params_by_strategy,
                regime_overlays=regime_overlays,
                cache_dir=cache_dir,
                warmup_days=warmup_days,
                submit=submit,
                require_new_bars=submit,
                now=now,
            )
        except Exception as exc:
            logger.exception("cycle failed: %s", exc)
            if submit:
                # Fail closed for this cycle; retain positions and retry next minute.
                logger.warning("cycle error while submitting; no further orders this cycle")
        now_after = datetime.now(timezone.utc)
        next_minute = now_after.replace(second=0, microsecond=0) + timedelta(minutes=1)
        wake_at = next_minute + timedelta(seconds=3)
        delay = (wake_at - now_after).total_seconds()
        if delay > 0:
            sleep(delay)


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the eight-strategy Alpaca paper trading cycle (dry-run by default)."
    )
    parser.add_argument("--account", choices=ACCOUNTS, default="dev")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--submit", action="store_true", help="Actually submit paper orders.")
    parser.add_argument("--loop", action="store_true", help="Run every minute while the market is open.")
    parser.add_argument("--wait-for-open", action="store_true", help="Wait for next open if within 90 minutes.")
    parser.add_argument("--warmup-days", type=float, default=3.0)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--log-file", type=Path, default=DEFAULT_LOG_FILE)
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    configure_logging(args.log_file)
    try:
        live_config = load_live_config(args.config)
        strategies, strategy_capital, params_by_strategy = resolve_live_config(live_config)
        regime_overlays = resolve_regime_overlays(live_config)
        settings = load_paper_settings(args.account)
    except (LiveConfigError, ValueError, FileNotFoundError) as exc:
        logger.error("configuration error: %s", exc)
        return 2
    broker = AlpacaPaperBroker(settings)
    logger.info(
        "starting runner account=%s config=%s strategies=%s weights=%s submit=%s loop=%s",
        settings.account_label,
        args.config,
        ",".join(strategies),
        ",".join(f"{k}:{strategy_capital[k]:.3f}" for k in strategies),
        args.submit,
        args.loop,
    )
    try:
        if args.loop:
            return run_loop(
                broker,
                settings,
                strategies,
                strategy_capital=strategy_capital,
                params_by_strategy=params_by_strategy,
                regime_overlays=regime_overlays,
                cache_dir=args.cache_dir,
                warmup_days=args.warmup_days,
                submit=args.submit,
                wait_for_open=args.wait_for_open,
            )
        result = run_cycle(
            broker,
            settings,
            strategies,
            strategy_capital=strategy_capital,
            params_by_strategy=params_by_strategy,
            regime_overlays=regime_overlays,
            cache_dir=args.cache_dir,
            warmup_days=args.warmup_days,
            submit=args.submit,
        )
        return 0 if result is not None else 1
    except Exception as exc:
        logger.exception("runner failed: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
