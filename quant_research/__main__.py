"""CLI entry point: python -m quant_research"""
import argparse
import pandas as pd
from datetime import datetime, timedelta

from .data.manager import DataManager
from .backtesting.runner import BacktestRunner


def main():
    parser = argparse.ArgumentParser(description="Quant Research Backtester")
    parser.add_argument("--tickers", nargs="+", default=["SPY"],
                        help="Tickers to backtest")
    parser.add_argument("--strategy", default="Buy & Hold",
                        help="Strategy name")
    parser.add_argument("--capital", type=float, default=100000,
                        help="Starting capital")
    parser.add_argument("--start", default=None,
                        help="Start date YYYY-MM-DD")
    parser.add_argument("--end", default=None,
                        help="End date YYYY-MM-DD")
    parser.add_argument("--output", default=None,
                        help="Output CSV path (optional)")
    args = parser.parse_args()

    end = pd.Timestamp(args.end or datetime.today())
    start = pd.Timestamp(args.start or (end - timedelta(days=365 * 2)))

    dm = DataManager()
    data_dict = {}
    for ticker in args.tickers:
        df = dm.fetch_stock_data(ticker, start, end)
        if df is not None:
            data_dict[ticker] = df

    if not data_dict:
        print("No data fetched.")
        return

    runner = BacktestRunner()
    result = runner.run(
        strategy=args.strategy, tickers=args.tickers,
        data_dict=data_dict, capital=args.capital,
        params={}, regimes_dict={}, benchmark_data=None,
        factor_data=None, composite_signal=None,
    )

    results_dict = result.get("results_dict", {})
    print(f"\nResults for {args.strategy} on {', '.join(args.tickers)}:")
    for ticker, rd in results_dict.items():
        metrics = rd.get("metrics", {})
        for k, v in metrics.items():
            if isinstance(v, float):
                print(f"  {ticker} {k}: {v:.4f}")

    if args.output and "raw_returns" in result:
        result["raw_returns"].to_csv(args.output)
        print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
