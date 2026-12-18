"""Phase 1 unification invariants: one runner/optimizer and a headless core."""
import subprocess
import sys


def test_plugin_runner_is_thin_facade_over_backtest_runner():
    from quant_research.backtesting.runner import BacktestRunner
    from quant_research.backtesting.plugin_runner import PluginBacktestRunner

    assert issubclass(PluginBacktestRunner, BacktestRunner)
    assert "run" not in PluginBacktestRunner.__dict__
    assert "compose_strategies" not in PluginBacktestRunner.__dict__
    assert "grid_search_ticker" not in PluginBacktestRunner.__dict__
    runner = PluginBacktestRunner()
    assert isinstance(runner, BacktestRunner)


def test_optimisation_runner_uses_canonical_plugin_optimiser():
    from quant_research.backtesting.optimisation import OptimisationRunner
    from quant_research.backtesting.plugin_optimiser import PluginOptimiser
    from quant_research.backtesting.runner import BacktestRunner

    runner = OptimisationRunner()
    assert isinstance(runner._optimiser, PluginOptimiser)
    assert isinstance(runner._optimiser.runner, BacktestRunner)


def test_legacy_grid_search_preserves_result_shape_and_order():
    import numpy as np
    import pandas as pd
    from quant_research.backtesting.optimisation import OptimisationRunner

    rng = np.random.default_rng(11)
    dates = pd.date_range("2023-01-02", periods=120, freq="B")
    prices = 100 + np.cumsum(rng.normal(0, 1, 120))
    data = pd.DataFrame({
        "Open": prices, "High": prices * 1.01, "Low": prices * 0.99,
        "Close": prices, "Adj Close": prices, "Volume": 1_000_000,
    }, index=dates)
    data["Returns"] = data["Adj Close"].pct_change().fillna(0.0)

    best, results = OptimisationRunner().grid_search_ticker(
        data, "Moving Average Crossover",
        {"p1_min": 5, "p1_max": 6, "p1_step": 1,
         "p2_min": 15, "p2_max": 16, "p2_step": 1},
        ["SMA"], 12, 26, 9, 20, 2.0, 1.0, 100_000, 0.001, 0.0, 0.0,
        None, "Sharpe Ratio")

    assert [(r["param1"], r["param2"]) for r in results] == [
        (5, 15), (5, 16), (6, 15), (6, 16)]
    assert best["metric"] == max(r["metric"] for r in results)
    assert {"metric", "raw_metric", "metrics"} <= set(best)


def test_package_import_is_headless():
    code = """
import sys
import quant_research
assert 'quant_research.ui' not in sys.modules
assert 'quant_research.visualization' not in sys.modules
assert 'ipywidgets' not in sys.modules
import numpy as np
import pandas as pd
from quant_research.backtesting import BacktestRunner
dates = pd.date_range('2023-01-02', periods=40, freq='B')
prices = pd.Series(100 + np.arange(40, dtype=float), index=dates)
df = pd.DataFrame({
    'Adj Close': prices, 'Open': prices, 'High': prices, 'Low': prices,
    'Close': prices, 'Volume': 1_000_000,
})
df['Returns'] = df['Adj Close'].pct_change().fillna(0.0)
res = BacktestRunner().run(
    strategy='Buy & Hold', tickers=['A'], data_dict={'A': df},
    capital=100_000)
assert 'A' in res['results_dict']
assert 'quant_research.ui' not in sys.modules
"""
    subprocess.run([sys.executable, "-c", code], check=True)
