"""CLI entry point: python -m quant_research"""
import argparse
import json
import sys
import pandas as pd
from datetime import datetime, timedelta

from .data.manager import DataManager
from .backtesting.runner import BacktestRunner
from .strategies.registry import StrategyType
from .validation.runner import ValidationRunner


def main():
    parser = argparse.ArgumentParser(description="Quant Research Backtester")
    parser.add_argument("--tickers", nargs="+", default=["SPY"],
                        help="Tickers to backtest")
    parser.add_argument("--strategy", default="Buy & Hold",
                        help="Strategy display name")
    parser.add_argument("--params", default="{}",
                        help="Strategy parameters as a JSON object")
    parser.add_argument("--list-strategies", action="store_true",
                        help="List available strategy display names and exit")
    parser.add_argument("--validate", action="store_true",
                        help="Run built-in strategy validation on the first ticker")
    parser.add_argument("--capital", type=float, default=1_000_000,
                        help="Starting capital")
    parser.add_argument("--start", default=None,
                        help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=None,
                        help="End date YYYY-MM-DD")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (optional)")
    args = parser.parse_args()

    displays = StrategyType.get_all_display_names()
    if args.list_strategies:
        print("\n".join(displays))
        return 0
    if args.strategy not in displays:
        print(f"Unknown strategy '{args.strategy}'. Known: {', '.join(displays)}", file=sys.stderr)
        return 2
    try:
        params = json.loads(args.params)
        if not isinstance(params, dict):
            raise ValueError("--params must be a JSON object")
    except Exception as exc:
        print(f"Invalid --params: {exc}", file=sys.stderr)
        return 2
    if args.capital <= 0:
        print("--capital must be positive", file=sys.stderr)
        return 2

    end = pd.Timestamp(args.end or datetime.today())
    start = pd.Timestamp(args.start or (end - timedelta(days=365 * 2)))

    dm = DataManager()
    data_dict = {}
    failed = []
    for ticker in args.tickers:
        try:
            df = dm.fetch_stock_data(ticker, start, end)
        except Exception as exc:
            failed.append(ticker)
            print(f"Failed to fetch {ticker}: {exc}")
            continue
        if df is not None and not df.empty:
            data_dict[ticker] = df
        else:
            failed.append(ticker)

    if not data_dict:
        print("No data fetched.", file=sys.stderr)
        return 1

    if failed:
        print(f"Skipping tickers without data: {', '.join(failed)}")

    runner = BacktestRunner()
    try:
        result = runner.run(
            strategy=args.strategy, tickers=list(data_dict),
            data_dict=data_dict, capital=args.capital,
            params=params, regimes_dict={}, benchmark_data=None,
            factor_data=None, composite_signal=None,
        )
    except Exception as exc:
        print(f"Backtest failed: {exc}", file=sys.stderr)
        return 1

    if args.validate:
        first = next(iter(data_dict))
        bench = None
        report = ValidationRunner().validate_builtin(
            args.strategy, data_dict[first], params=params,
            benchmark_returns=bench, capital=args.capital)
        print(f"Validation overall pass: {report.overall_pass}")
        for name, payload in [('level_1', report.level_1),
                              ('level_2', report.level_2),
                              ('level_3', report.level_3)]:
            if payload:
                print(f"  {name}: pass={payload.get('pass')}")
        return 0 if report.overall_pass else 1

    results_dict = result.get("results_dict", {})
    print(f"\nResults for {args.strategy} on {', '.join(data_dict)}:")
    for ticker, rd in results_dict.items():
        metrics = rd.get("metrics", {})
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {ticker} {k}: {v:.4f}")

    if args.output and "raw_returns" in result:
        result["raw_returns"].to_csv(args.output)
        print(f"Saved raw returns to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
