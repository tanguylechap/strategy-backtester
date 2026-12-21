#!/usr/bin/env python3
"""Offline quickstart: run a synthetic multi-ticker backtest.

No network access is required. Run from the repository root:

    python examples/quickstart.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_research.backtesting.runner import BacktestRunner


def synthetic_prices(tickers=("AAA", "BBB", "CCC"), periods=756, seed=42):
    """Build deterministic OHLCV data for a few synthetic tickers."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2021-01-04", periods=periods, freq="B")
    t = np.arange(periods)
    data = {}
    for i, ticker in enumerate(tickers):
        drift = 0.0005 + 0.0001 * i
        cycle = 0.002 * np.sin(2.0 * np.pi * t / 180.0 + i)
        returns = drift + cycle + rng.normal(0.0, 0.006, periods)
        adj_close = pd.Series(100.0 * (1.0 + returns).cumprod(), index=dates)
        data[ticker] = pd.DataFrame({
            "Open": adj_close * 0.999,
            "High": adj_close * 1.01,
            "Low": adj_close * 0.99,
            "Close": adj_close,
            "Adj Close": adj_close,
            "Volume": 1_000_000.0,
            "Returns": adj_close.pct_change().fillna(0.0),
        }, index=dates)
    return data


def main() -> int:
    data = synthetic_prices()
    result = BacktestRunner().run(
        strategy="Moving Average Crossover",
        tickers=list(data),
        data_dict=data,
        capital=100_000.0,
        params={"short_ma": 20, "long_ma": 50, "cost_pct": 0.0005},
        regimes_dict={},
        benchmark_data=None,
        factor_data=None,
        composite_signal=None,
    )

    print("Moving Average Crossover (20/50) on synthetic data")
    for ticker, payload in result["results_dict"].items():
        metrics = payload.get("metrics", {})
        print(
            f"  {ticker}: total_return={metrics.get('total_return', 0.0):.2%} "
            f"cagr={metrics.get('cagr', 0.0):.2%} "
            f"sharpe={metrics.get('sharpe_ratio', 0.0):.2f} "
            f"max_drawdown={metrics.get('max_drawdown', 0.0):.2%}"
        )

    portfolio = result.get("portfolio_returns")
    if portfolio is not None and len(portfolio):
        equity = (1.0 + portfolio.fillna(0.0)).cumprod()
        print(f"  equal-weight portfolio: total_return={equity.iloc[-1] - 1.0:.2%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
