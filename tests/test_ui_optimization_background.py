"""UI test for background universe optimisation progress/cancel controls."""
import time

import numpy as np
import pandas as pd

from quant_research.ui.notebook import HedgeFundBacktester


def test_universe_optimization_runs_in_background_with_progress(monkeypatch):
    bt = HedgeFundBacktester()
    idx = pd.date_range("2024-01-01", periods=30, freq="B")
    bt.data_dict = {"A": pd.DataFrame({"Close": np.arange(30.0)}, index=idx),
                    "B": pd.DataFrame({"Close": np.arange(30.0, 60.0)}, index=idx)}
    bt.mode_toggle.value = "Multi"
    bt.opt_checkbox.value = True
    bt.opt_universe_checkbox.value = True
    bt.strategy_select.value = "Moving Average Crossover"

    def fake_grid(*args, **kwargs):
        callback = kwargs["progress_callback"]
        for i in range(1, 4):
            callback(i, 3, {"best_score": 1.0 + i, "best_params": {"short_ma": 5, "long_ma": 50}})
        best = {"param1": 5, "param2": 50, "metric": 4.0}
        return best, [best]

    monkeypatch.setattr(bt.optimisation_runner, "grid_search_universe", fake_grid)
    monkeypatch.setattr(bt, "display_optimization_results", lambda: None)
    bt.run_optimization(None)
    deadline = time.time() + 5
    while bt._opt_running and time.time() < deadline:
        time.sleep(0.01)
    assert not bt._opt_running
    assert bt.opt_progress.value == 100
    assert bt.optimization_results is not None
    assert bt.optimization_results["universe_mode"] is True
    assert bt.optimization_results["best"]["param2"] == 50
    assert bt.opt_button.disabled is False
    assert bt.opt_cancel_btn.layout.display == "none"
    assert "Combination 3/3" in bt.opt_progress_label.value
