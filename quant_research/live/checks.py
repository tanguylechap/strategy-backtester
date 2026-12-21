"""Read-only Alpaca paper account and delayed-data checks."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from .broker import AlpacaPaperBroker
from .config import AlpacaPaperSettings
from .data import (
    delayed_cutoff,
    fetch_delayed_bars,
    fetch_delayed_snapshot,
    fetch_universe,
    universe_summary,
)


def _plain(value: Any) -> Any:
    value = getattr(value, "value", value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _number(value: Any) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _account_report(broker: AlpacaPaperBroker, settings: AlpacaPaperSettings) -> dict[str, Any]:
    account = broker.get_account()
    config = broker.get_configurations()
    positions = broker.get_positions()
    orders = broker.get_open_orders()
    clock = broker.get_clock()
    account_number = str(getattr(account, "account_number", "") or "")
    report = {
        "account": settings.account_label,
        "account_number_suffix": account_number[-4:] if account_number else None,
        "status": _plain(getattr(account, "status", None)),
        "equity": _number(getattr(account, "equity", None)),
        "cash": _number(getattr(account, "cash", None)),
        "buying_power": _number(getattr(account, "buying_power", None)),
        "regt_buying_power": _number(getattr(account, "regt_buying_power", None)),
        "multiplier": _plain(getattr(account, "multiplier", None)),
        "shorting_enabled": _plain(getattr(account, "shorting_enabled", None)),
        "trading_blocked": _plain(getattr(account, "trading_blocked", None)),
        "account_blocked": _plain(getattr(account, "account_blocked", None)),
        "open_positions": len(positions),
        "open_orders": len(orders),
        "clock_is_open": _plain(getattr(clock, "is_open", None)),
        "next_open": _plain(getattr(clock, "next_open", None)),
        "next_close": _plain(getattr(clock, "next_close", None)),
        "config": {
            "max_margin_multiplier": _plain(getattr(config, "max_margin_multiplier", None)),
            "fractional_trading": _plain(getattr(config, "fractional_trading", None)),
            "no_shorting": _plain(getattr(config, "no_shorting", None)),
            "ptp_no_exception_entry": _plain(getattr(config, "ptp_no_exception_entry", None)),
            "disable_overnight_trading": _plain(getattr(config, "disable_overnight_trading", None)),
        },
        "warnings": [],
    }
    warnings = report["warnings"]
    if str(report["status"]).upper() not in ("ACTIVE", "ACCOUNTSTATUS.ACTIVE"):
        warnings.append(f"account status is {report['status']}")
    if report["trading_blocked"]:
        warnings.append("trading_blocked is true")
    if report["account_blocked"]:
        warnings.append("account_blocked is true")
    if report["open_positions"]:
        warnings.append(f"account is not clean: {report['open_positions']} open position(s)")
    if report["open_orders"]:
        warnings.append(f"account is not clean: {report['open_orders']} open order(s)")
    if str(report["multiplier"]) != str(report["config"]["max_margin_multiplier"]):
        warnings.append(
            "effective multiplier "
            f"{report['multiplier']} != configured {report['config']['max_margin_multiplier']}"
        )
    if not report["shorting_enabled"]:
        warnings.append("shorting_enabled is false")
    if not report["config"]["fractional_trading"]:
        warnings.append("fractional_trading is false")
    return report


def _market_report(broker: AlpacaPaperBroker, now: Optional[datetime] = None) -> dict[str, Any]:
    current = now or datetime.now(timezone.utc)
    cutoff = delayed_cutoff(current)
    start = cutoff - timedelta(days=1)
    bars = fetch_delayed_bars(broker, ["SPY", "AAPL"], start=start, end=cutoff, now=current)
    bars_summary: dict[str, Any] = {
        "cutoff": cutoff.isoformat(),
        "symbols": {},
        "warnings": [],
    }
    if bars.empty:
        bars_summary["warnings"].append("no delayed 1-minute SIP bars returned")
    else:
        for symbol, group in bars.groupby("symbol"):
            last = group.iloc[-1]
            bars_summary["symbols"][str(symbol)] = {
                "count": int(len(group)),
                "last_timestamp": str(last["timestamp"]),
                "last_close": float(last["close"]),
            }
    snapshot_summary: dict[str, Any] = {"symbols": {}, "warnings": []}
    try:
        snapshots = fetch_delayed_snapshot(broker, ["SPY"])
        snapshot_summary["symbols"] = {
            symbol: {
                "trade_timestamp": str(data["trade_timestamp"]),
                "trade_price": data["trade_price"],
                "minute_bar_timestamp": str(data["minute_bar_timestamp"]),
            }
            for symbol, data in snapshots.items()
        }
        if not snapshots:
            snapshot_summary["warnings"].append("no delayed SIP snapshot returned")
    except Exception as exc:
        snapshot_summary["warnings"].append(f"snapshot check failed: {exc}")

    universe = fetch_universe(broker)
    return {
        "bars": bars_summary,
        "snapshot": snapshot_summary,
        "universe": universe_summary(universe),
    }


def run_read_only_checks(
    settings: AlpacaPaperSettings,
    *,
    include_market: bool = True,
    now: Optional[datetime] = None,
) -> dict[str, Any]:
    """Run paper-only checks. This function never submits, cancels, or replaces orders."""
    broker = AlpacaPaperBroker(settings)
    report: dict[str, Any] = {"account": _account_report(broker, settings)}
    if include_market:
        report["market"] = _market_report(broker, now=now)
    return report
