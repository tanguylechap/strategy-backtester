"""Tests for cooperative progress and cancellation in universe optimisation."""
import threading

import numpy as np
import pandas as pd
import pytest

from quant_research.backtesting.plugin_optimiser import (
    OptimizationCancelled,
    PluginOptimiser,
)


class _FakeRunner:
    def __init__(self):
        self.calls = 0

    def run(self, strategy, tickers, data_dict, capital, params, risk_free_rate=0.0, **kwargs):
        self.calls += 1
        ticker = tickers[0]
        idx = data_dict[ticker].index
        rng = np.random.default_rng(7)
        returns = pd.Series(rng.normal(0.0005, 0.01, len(idx)), index=idx)
        return {
            "results_dict": {
                ticker: {
                    "results": {"returns": returns},
                    "metrics": {"sharpe_ratio": 1.0},
                }
            }
        }


def _data_dict():
    idx = pd.date_range("2024-01-01", periods=60, freq="B")
    return {t: pd.DataFrame({"Returns": np.linspace(-0.01, 0.01, len(idx))}, index=idx)
            for t in ("A", "B")}


def test_progress_callback_reports_each_combination():
    runner = _FakeRunner()
    opt = PluginOptimiser(runner)
    seen = []
    results, best = opt.grid_search_universe(
        strategy="Moving Average Crossover",
        data_dict=_data_dict(),
        capital=100_000.0,
        schema=[],
        param_grid=[{"short_ma": 5, "long_ma": 10}, {"short_ma": 10, "long_ma": 20}],
        opt_metric="sharpe_ratio",
        progress_callback=lambda done, total, info: seen.append((done, total, info)),
    )
    assert len(results) == 2
    assert best is not None
    assert [item[0] for item in seen] == [1, 2]
    assert all(item[1] == 2 for item in seen)
    assert runner.calls == 4


def test_cancel_event_stops_before_next_combination():
    runner = _FakeRunner()
    opt = PluginOptimiser(runner)
    event = threading.Event()

    def progress(done, total, info):
        if done == 1:
            event.set()

    with pytest.raises(OptimizationCancelled) as exc_info:
        opt.grid_search_universe(
            strategy="Moving Average Crossover",
            data_dict=_data_dict(),
            capital=100_000.0,
            schema=[],
            param_grid=[{"short_ma": 5, "long_ma": 10}, {"short_ma": 10, "long_ma": 20}],
            opt_metric="sharpe_ratio",
            progress_callback=progress,
            cancel_event=event,
        )
    assert exc_info.value.completed == 1
    assert len(exc_info.value.partial_results) == 1
    assert runner.calls == 2
