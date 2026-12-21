"""CLI: ``python -m quant_research.live.smoke``.

Runs read-only paper-account and delayed-market-data checks. It never submits
orders. Market checks run once per invocation against the DEV credentials and
are shared by both accounts because data entitlement is owner-level.
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from .checks import run_read_only_checks
from .config import ACCOUNTS, LiveConfigError, load_paper_settings


def _fmt(value, digits: int = 2) -> str:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return f"{value:,.{digits}f}"
    return str(value)


def _format_report(report: dict) -> str:
    account = report["account"]
    lines = [
        f"ACCOUNT {account['account']} (****{account['account_number_suffix']})",
        f"  status={account['status']} equity={_fmt(account['equity'])} "
        f"cash={_fmt(account['cash'])} buying_power={_fmt(account['buying_power'])} "
        f"regt_bp={_fmt(account['regt_buying_power'])}",
        f"  multiplier={account['multiplier']} "
        f"configured_max_multiplier={account['config']['max_margin_multiplier']} "
        f"shorting={account['shorting_enabled']} "
        f"fractional={account['config']['fractional_trading']}",
        f"  positions={account['open_positions']} orders={account['open_orders']} "
        f"clock_open={account['clock_is_open']} next_open={account['next_open']}",
    ]
    for warning in account["warnings"]:
        lines.append(f"  WARNING: {warning}")
    market = report.get("market")
    if market:
        bars = market["bars"]
        lines.append(f"MARKET delayed SIP bars (cutoff {bars['cutoff']}):")
        for symbol, data in bars["symbols"].items():
            lines.append(
                f"  {symbol}: count={data['count']} last={data['last_timestamp']} "
                f"close={_fmt(data['last_close'], 4)}"
            )
        for warning in bars["warnings"]:
            lines.append(f"  WARNING: {warning}")
        for warning in market["snapshot"]["warnings"]:
            lines.append(f"  WARNING: {warning}")
        universe = market["universe"]
        lines.append(
            "UNIVERSE: total={total} fractionable={fractionable} "
            "shortable={shortable} marginable={marginable}".format(**universe)
        )
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Alpaca paper account and delayed market-data checks."
    )
    parser.add_argument(
        "--account",
        choices=(*ACCOUNTS, "both"),
        default="both",
        help="Paper account to check (default: both).",
    )
    parser.add_argument("--skip-market", action="store_true", help="Skip delayed data/universe checks.")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text.")
    args = parser.parse_args(argv)

    names = ["dev", "fund"] if args.account == "both" else [args.account]
    reports = []
    try:
        for index, name in enumerate(names):
            settings = load_paper_settings(name)
            report = run_read_only_checks(
                settings,
                include_market=not args.skip_market and index == 0,
            )
            reports.append(report)
    except (LiveConfigError, Exception) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(reports, indent=2, default=str))
    else:
        print("\n\n".join(_format_report(report) for report in reports))
        if len(reports) > 1 and not args.skip_market:
            print("\nMarket data/universe checks are owner-level and were run once using DEV.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
