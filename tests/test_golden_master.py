"""Golden-master regression test for the main public paths.

The numbers in ``tests/golden/baseline.json`` are the pre-overhaul contract:
refactors must keep them identical (``atol=1e-8``). Intentional model changes
update the file deliberately with ``REGEN_GOLDEN=1 pytest tests/test_golden_master.py``.

Only deterministic, offline paths are included (no network, no ML training).
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

GOLDEN_PATH = Path(__file__).parent / "golden" / "baseline.json"
TOL = 1e-8
METRIC_KEYS = (
    "total_return",
    "cagr",
    "annual_volatility",
    "sharpe_ratio",
    "sortino_ratio",
    "max_drawdown",
    "calmar_ratio",
)


def _make_equity_data(n_dates=252, n_tickers=3, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-01", periods=n_dates, freq="B")
    tickers = [chr(65 + i) for i in range(n_tickers)]
    data_dict = {}
    for ticker in tickers:
        prices = 100 + np.cumsum(rng.normal(0, 1, n_dates))
        adj_close = pd.Series(prices, index=dates, name="Adj Close")
        ret = adj_close.pct_change().fillna(0)
        df = pd.DataFrame({
            "Adj Close": adj_close,
            "Open": adj_close * 0.99,
            "High": adj_close * 1.02,
            "Low": adj_close * 0.98,
            "Close": adj_close,
            "Volume": rng.integers(1_000_000, 10_000_000, n_dates),
            "Returns": ret,
        }, index=dates)
        df["composite_signal"] = rng.normal(0, 1, n_dates)
        data_dict[ticker] = df
    return data_dict, tickers, dates


def _make_composite_signal(data_dict, tickers):
    frames = []
    for ticker in tickers:
        df = data_dict[ticker]
        frames.append(pd.DataFrame({
            "signal": df["composite_signal"],
            "ticker": ticker,
        }, index=df.index))
    composite = pd.concat(frames)
    composite.index = pd.MultiIndex.from_arrays(
        [composite.index, composite["ticker"]], names=["date", "ticker"]
    )
    return composite[["signal"]]


def _make_polymarket_data(n=80, seed=3):
    dates = pd.date_range("2024-01-01", periods=n, freq="h")
    rng = np.random.default_rng(seed)
    out = {}
    for k, mid in enumerate(["M1", "M2"]):
        t = np.arange(n)
        price = 0.5 + 0.12 * np.sin(t / 6 + k) + rng.normal(0, 0.005, n)
        price = np.clip(price, 0.05, 0.95)
        out[mid] = pd.DataFrame({
            "timestamp": dates,
            "price": price,
            "best_bid": price - 0.01,
            "best_ask": price + 0.01,
            "volume": 50_000.0,
        }, index=dates)
    return out


class _FixedReturnStrategy:
    """Deterministic strategy used to pin Fund/Book arithmetic."""

    def run(self, data, capital, **params):
        idx = data.index if isinstance(data, pd.DataFrame) else data[next(iter(data))].index
        daily = params.get("daily_return", 0.001)
        returns = pd.Series(daily, index=idx, dtype=float)
        equity = capital * (1 + returns).cumprod()
        return {
            "returns": returns,
            "equity_curve": equity,
            "trades": pd.DataFrame(),
        }


def _finite(value):
    if value is None:
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _pick(metrics):
    return {k: _finite(metrics.get(k)) for k in METRIC_KEYS}


def _compute_golden():
    from quant_research.backtesting.runner import BacktestRunner
    from quant_research.backtesting.polymarket_backtest import PolymarketBacktest
    from quant_research.fund import MultiStrategyFund
    from quant_research.fund.book import StrategyBook

    data_dict, tickers, dates = _make_equity_data(seed=42)
    runner = BacktestRunner()
    out = {}

    res = runner.run(
        strategy="Buy & Hold", tickers=tickers, data_dict=data_dict,
        capital=100_000, params={"cost_pct": 0.001},
    )
    out["buy_hold"] = {
        t: _pick(res["results_dict"][t]["metrics"]) for t in tickers
    }

    res = runner.run(
        strategy="Moving Average Crossover", tickers=tickers, data_dict=data_dict,
        capital=100_000,
        params={"short_ma": 10, "long_ma": 30, "cost_pct": 0.001},
    )
    out["ma_crossover"] = {
        t: _pick(res["results_dict"][t]["metrics"]) for t in tickers
    }

    composite = _make_composite_signal(data_dict, tickers)
    res = runner.run(
        strategy="Long-Short Portfolio", tickers=tickers, data_dict=data_dict,
        capital=1_000_000,
        params={
            "cost_pct": 0.001, "top_pct": 0.2, "weighting": "equal",
            "rebalance_freq": "W", "ls_rebalance_freq": "W",
            "risk_free_rate": 0.0,
        },
        regimes_dict={}, benchmark_data=None, factor_data=None,
        composite_signal=composite,
    )
    out["long_short"] = {
        "PORTFOLIO": _pick(res["results_dict"]["PORTFOLIO"]["metrics"])
    }

    fund = MultiStrategyFund(initial_capital=1_000_000)
    fund_data = {}
    book_specs = {
        "book_a": [(0.6, 0.001), (0.4, 0.002)],
        "book_b": [(0.5, 0.0015), (0.5, 0.0005)],
    }
    for name, specs in book_specs.items():
        book = StrategyBook(name)
        for i, (weight, daily) in enumerate(specs):
            book.add_strategy(f"strat_{i}", _FixedReturnStrategy, weight=weight,
                              params={"daily_return": daily})
        fund.add_book(name, book)
        fund_data[name] = {tickers[0]: data_dict[tickers[0]]}
    fres = fund.run(fund_data)
    out["fund"] = {
        "weights": {k: _finite(v) for k, v in sorted(fres.allocation.weights.items())},
        "final_nav": _finite(fres.nav_result.nav_curve.iloc[-1]),
        "book_returns": {
            name: _finite(res.book_returns.sum())
            for name, res in sorted(fres.book_results.items())
        },
    }

    pm = PolymarketBacktest()
    pmres = pm.run(
        "polymarket_arb", _make_polymarket_data(), capital=100_000,
        strategy_params={
            "lookback": 10, "min_volume": 1000, "max_spread": 0.10,
            "cost_pct": 0.002,
        },
    )
    out["polymarket"] = {
        "n_markets": int(pmres.n_markets),
        "allocation": {k: _finite(v) for k, v in sorted(pmres.allocation.items())},
        "metrics": _pick(pmres.portfolio_metrics),
    }
    return out


def _assert_close(expected, actual, path=""):
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"{path}: expected dict"
        assert set(expected) == set(actual), (
            f"{path}: key mismatch expected={sorted(expected)} actual={sorted(actual)}"
        )
        for key in expected:
            _assert_close(expected[key], actual[key], f"{path}.{key}")
    elif expected is None or actual is None:
        assert expected is actual, f"{path}: expected={expected} actual={actual}"
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert actual == pytest.approx(expected, abs=TOL, rel=0), (
            f"{path}: expected={expected} actual={actual}"
        )
    else:
        assert expected == actual, f"{path}: expected={expected} actual={actual}"


def test_golden_master():
    current = _compute_golden()

    if os.environ.get("REGEN_GOLDEN") == "1":
        GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN_PATH.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
        pytest.skip("golden baseline regenerated")

    assert GOLDEN_PATH.exists(), (
        f"Missing golden file {GOLDEN_PATH}. Run with REGEN_GOLDEN=1 once to create it."
    )
    expected = json.loads(GOLDEN_PATH.read_text())
    _assert_close(expected, current)
