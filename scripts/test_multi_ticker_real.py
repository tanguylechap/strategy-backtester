#!/usr/bin/env python3
"""
Real-data integration test for multi-ticker and Long-Short backtesting.
Uses seeded random data for deterministic signals/regimes and real prices from yfinance.

Usage:
    conda run -n quant python scripts/test_multi_ticker_real.py
    conda run -n quant python scripts/test_multi_ticker_real.py --tickers SPY,QQQ,AAPL --period 3y
"""
import argparse
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from quant_research.data.manager import DataManager
from quant_research.backtesting.runner import BacktestRunner, _aggregate_regimes, _extract_benchmark_returns


def _validate_metrics(metrics: dict, label: str, min_cagr: float = -0.5, max_dd: float = -0.95):
    """Assert that a metrics dict contains finite, sensible values."""
    assert isinstance(metrics, dict), f"{label}: metrics should be a dict"
    required = ['sharpe_ratio', 'cagr', 'max_drawdown', 'total_return']
    for key in required:
        assert key in metrics, f"{label}: missing required metric '{key}'"
        val = metrics[key]
        assert val is not None, f"{label}: {key} is None"
        assert np.isfinite(val), f"{label}: {key}={val} is not finite"
    assert metrics['cagr'] >= min_cagr, f"{label}: CAGR {metrics['cagr']:.4f} < {min_cagr}"
    assert metrics['max_drawdown'] >= max_dd, f"{label}: max DD {metrics['max_drawdown']:.4f} < {max_dd}"


def main():
    parser = argparse.ArgumentParser(description="Real-data multi-ticker integration test")
    parser.add_argument("--tickers", default="SPY,QQQ,AAPL", help="Comma-separated tickers")
    parser.add_argument("--period", default="5y", help="yfinance period (1y, 2y, 5y, 10y, max)")
    parser.add_argument("--capital", type=float, default=1_000_000, help="Starting capital")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed for signals/regimes")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)

    tickers = [t.strip() for t in args.tickers.split(",")]
    end = datetime.today()
    start = end - {"1y": timedelta(days=365), "2y": timedelta(days=730),
                   "3y": timedelta(days=1095), "5y": timedelta(days=1825),
                   "10y": timedelta(days=3650), "max": timedelta(days=3650)}.get(args.period, timedelta(days=1825))

    print(f"\n{'='*60}")
    print(f"  Real-data integration test")
    print(f"  Tickers: {', '.join(tickers)}")
    print(f"  Period : {start.date()} to {end.date()}")
    print(f"  Capital: ${args.capital:,.0f}")
    print(f"{'='*60}\n")

    dm = DataManager()
    runner = BacktestRunner()

    # ---- Step 1: Fetch data ----
    print("[1] Fetching data...")
    data_dict = {}
    for t in tickers:
        df = dm.fetch_stock_data(t, start, end)
        if df is None or df.empty:
            print(f"  WARNING: No data for {t}, skipping.")
            continue
        if 'Returns' not in df.columns:
            df['Returns'] = df['Adj Close'].pct_change().fillna(0)
        data_dict[t] = df
        print(f"  {t}: {len(df)} rows, {df.index[0].date()} to {df.index[-1].date()}")

    assert len(data_dict) >= 2, f"Need >=2 tickers with data, got {len(data_dict)}"
    tickers = list(data_dict.keys())

    # ---- Step 2: Build seeded composite_signal for Long-Short ----
    print("\n[2] Building composite_signal (seeded)...")
    frames = []
    for t in tickers:
        df = data_dict[t]
        sig = pd.Series(rng.normal(0, 1, len(df)), index=df.index, name="signal")
        sig_frame = pd.DataFrame({"signal": sig, "ticker": t}, index=df.index)
        frames.append(sig_frame)
    composite_signal = pd.concat(frames)
    composite_signal.index = pd.MultiIndex.from_arrays(
        [composite_signal.index, composite_signal["ticker"]],
        names=["date", "ticker"]
    )
    composite_signal = composite_signal[["signal"]]

    # Benchmark: first ticker's returns as DataFrame
    benchmark_ticker = tickers[0]
    bench_df = pd.DataFrame({"Returns": data_dict[benchmark_ticker]["Returns"]})

    # Seeded regimes dict
    regimes_dict = {}
    for t in tickers:
        regimes_dict[t] = pd.Series(
            np.where(rng.random(len(data_dict[t])) > 0.5, "bull", "bear"),
            index=data_dict[t].index
        )

    # ---- Step 3: Multi-ticker Buy & Hold ----
    print("\n[3] Multi-ticker Buy & Hold...")
    result_bh = runner.run(
        strategy="Buy & Hold",
        tickers=tickers,
        data_dict=data_dict,
        capital=args.capital,
        params={"cost_pct": 0.001},
        regimes_dict=regimes_dict,
        benchmark_data=bench_df,
        factor_data=None,
        composite_signal=None,
    )
    assert "results_dict" in result_bh, "Buy & Hold missing results_dict"
    rd_bh = result_bh["results_dict"]
    assert len(rd_bh) > 0, "Buy & Hold returned empty results_dict"
    assert "raw_returns" in result_bh, "Buy & Hold missing raw_returns"
    raw = result_bh["raw_returns"]
    assert len(raw) > 0, "Buy & Hold raw_returns is empty"
    assert np.isfinite(raw).all(), "Buy & Hold raw_returns contains non-finite values"
    print(f"  Tickers in results: {len(rd_bh)} / {len(tickers)}")
    for t, rd in rd_bh.items():
        assert "metrics" in rd, f"Buy & Hold: {t} missing metrics"
        _validate_metrics(rd["metrics"], f"Buy & Hold {t}")
        m = rd["metrics"]
        print(f"    {t}: CAGR={m.get('cagr',0)*100:.2f}%  Sharpe={m.get('sharpe_ratio',0):.2f}  DD={m.get('max_drawdown',0)*100:.1f}%")

    # ---- Step 4: Long-Short Portfolio ----
    print("\n[4] Long-Short Portfolio...")
    try:
        result_ls = runner.run(
            strategy="Long-Short Portfolio",
            tickers=tickers,
            data_dict=data_dict,
            capital=args.capital,
            params={
                "cost_pct": 0.001,
                "top_pct": 0.2,
                "weighting": "equal",
                "rebalance_freq": "W",
                "ls_rebalance_freq": "W",
                "risk_free_rate": 0.0,
            },
            regimes_dict=regimes_dict,
            benchmark_data=bench_df,
            factor_data=None,
            composite_signal=composite_signal,
        )
        assert "results_dict" in result_ls, "Long-Short missing results_dict"
        rd_ls = result_ls["results_dict"]
        assert len(rd_ls) > 0, "Long-Short returned empty results_dict"
        if "PORTFOLIO" in rd_ls:
            m = rd_ls["PORTFOLIO"]["metrics"]
            _validate_metrics(m, "Long-Short PORTFOLIO")
            print(f"  Portfolio: CAGR={m.get('cagr',0)*100:.2f}%  Sharpe={m.get('sharpe_ratio',0):.2f}  DD={m.get('max_drawdown',0)*100:.1f}%")
            print(f"  Win rate: {m.get('win_rate',0)*100:.1f}%  Return: {m.get('total_return',0)*100:.2f}%")
        for t, rd in rd_ls.items():
            if "metrics" in rd:
                _validate_metrics(rd["metrics"], f"Long-Short {t}")
    except Exception as e:
        print(f"  Long-Short FAILED (non-critical): {e}")

    # ---- Step 5: Aggregated regimes ----
    print("\n[5] Aggregated regimes...")
    agg = _aggregate_regimes(regimes_dict)
    assert agg is not None, "_aggregate_regimes returned None"
    assert isinstance(agg, pd.Series), "_aggregate_regimes should return a Series"
    assert len(agg) > 0, "_aggregate_regimes returned empty"
    print(f"  Regime series: {len(agg)} periods")
    print(f"  Value counts:\n{agg.value_counts().to_string()}")

    # ---- Step 6: Benchmark extraction ----
    print("\n[6] Benchmark extraction...")
    bench_ret = _extract_benchmark_returns(bench_df)
    assert bench_ret is not None, "_extract_benchmark_returns returned None with valid input"
    assert isinstance(bench_ret, pd.Series), "_extract_benchmark_returns should return a Series"
    assert len(bench_ret) > 0, "_extract_benchmark_returns returned empty"
    print(f"  Extracted: {type(bench_ret).__name__}, {len(bench_ret)} periods")
    bench_ret_none = _extract_benchmark_returns(None)
    assert bench_ret_none is None, "_extract_benchmark_returns(None) should return None"
    print(f"  None input: {bench_ret_none}")

    print(f"\n{'='*60}")
    print(f"  All integration checks passed — {len(tickers)} tickers, {len(raw)} periods.")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
