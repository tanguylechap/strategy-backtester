"""Canonical BacktestConfig and result containers stay backward compatible."""
import inspect

import numpy as np
import pandas as pd

from quant_research.backtesting import (
    BacktestConfig, BacktestResult, BacktestRunner, TickerResult,
)
from quant_research.core.signals import StrategyResult


def _data(n=120, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-02", periods=n, freq="B")
    prices = 100 + np.cumsum(rng.normal(0, 1, n))
    df = pd.DataFrame({
        "Adj Close": prices,
        "Open": prices * 0.99,
        "High": prices * 1.02,
        "Low": prices * 0.98,
        "Close": prices,
        "Volume": 1_000_000,
    }, index=dates)
    df["Returns"] = df["Adj Close"].pct_change().fillna(0.0)
    return {"A": df}


def test_config_kwargs_round_trip():
    cfg = BacktestConfig()
    cfg.ml.model_type = "lgb"
    cfg.ml.n_estimators = 42
    cfg.ensemble.weighting = "equal"
    cfg.walk_forward.use_expanding_window = True
    cfg.ranking.loss_type = "pearson"
    cfg.state_machine.use_state_machine = True
    cfg.rebalance.rebalance_freq = "ME"
    cfg.orchestrator.use_orchestrator = True
    cfg.orchestrator.strategies = ["a", "b"]
    cfg.risk.max_drawdown_kill = 0.2
    cfg.risk.regime_multipliers = {"bull": 1.2}

    assert BacktestConfig.from_kwargs(**cfg.to_kwargs()) == cfg


def test_config_defaults_match_runner_signature():
    params = inspect.signature(BacktestRunner.run).parameters
    for key, value in BacktestConfig().to_kwargs().items():
        assert key in params, f"{key} missing from BacktestRunner.run"
        default = params[key].default
        if key == "orchestrator_strategies":
            assert default is None and value == []
        elif key == "regime_multipliers":
            assert default is None and value == {}
        else:
            assert value == default, f"{key}: config={value!r} run={default!r}"


def test_results_are_dict_compatible_canonical_containers():
    runner = BacktestRunner()
    data = _data()
    cfg = BacktestConfig()

    flat = runner.run(
        strategy="Buy & Hold", tickers=["A"], data_dict=data,
        capital=100_000, params={"cost_pct": 0.001},
    )
    via_config = runner.run_with_config(
        strategy="Buy & Hold", tickers=["A"], data_dict=data,
        capital=100_000, params={"cost_pct": 0.001}, config=cfg,
    )
    via_run_config = runner.run(
        strategy="Buy & Hold", tickers=["A"], data_dict=data,
        capital=100_000, params={"cost_pct": 0.001}, config=cfg,
    )

    for res in (flat, via_config, via_run_config):
        assert isinstance(res, BacktestResult)
        assert isinstance(res, dict)
        assert res.raw_returns is res["raw_returns"]
        assert res.to_legacy_dict() == dict(res)

    assert flat["raw_returns"].equals(via_config["raw_returns"])
    assert flat["raw_returns"].equals(via_run_config["raw_returns"])
    assert flat["results_dict"]["A"]["metrics"] == via_config["results_dict"]["A"]["metrics"]

    entry = via_config["results_dict"]["A"]
    assert isinstance(entry, TickerResult)
    assert entry.metrics is entry["metrics"]
    assert isinstance(entry["results"], StrategyResult)
    assert entry["results"].returns is entry["results"]["returns"]
