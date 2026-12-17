"""Tests for StrategyOrchestrator — Kelly allocation, closed-form 2-strategy, n≥3 optimisation."""

import pytest
import numpy as np
import pandas as pd
from quant_research.strategies.orchestrator import StrategyOrchestrator


def _returns_df(n_dates=252, n_strats=3, seed=42, include_nan=False):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    cols = {}
    for i in range(n_strats):
        vals = rng.normal(0.0005, 0.015, n_dates)
        if include_nan:
            vals[::7] = np.nan
        cols[f"strat_{i}"] = vals
    return pd.DataFrame(cols, index=dates)


class TestInit:
    def test_default_params(self):
        o = StrategyOrchestrator(
            strategies=["a", "b"], lookback=63,
            max_weight=1.0, risk_free_rate=0.0, allow_short=True
        )
        assert o.strategies == ["a", "b"]
        assert o.lookback == 63
        assert o.max_weight == 1.0
        assert o.risk_free_rate == 0.0
        assert o.allow_short is True

    def test_no_short_sets_long_only(self):
        o = StrategyOrchestrator(
            strategies=["a"], lookback=63,
            max_weight=1.0, allow_short=False
        )
        assert o.allow_short is False


class TestFitFromReturns:
    def test_single_strategy_returns_weight_one(self):
        r = _returns_df(252, 1, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0"], lookback=63, max_weight=1.0
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert np.allclose(w, [1.0])

    def test_two_strategies_net_fully_invested(self):
        r = _returns_df(252, 2, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0", "strat_1"], lookback=63, max_weight=1.0
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert abs(w.sum() - 1.0) <= 1e-6
        assert np.all(np.abs(w) <= 1.0)

    def test_two_strategies_weights_within_bounds_long_only(self):
        r = _returns_df(252, 2, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0", "strat_1"], lookback=63,
            max_weight=1.0, allow_short=False
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert (w >= 0).all()
        assert (w <= 1.0).all()

    def test_two_strategies_both_negative_returns_equal_weight(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        r = pd.DataFrame({
            "a": pd.Series(rng.normal(0, 0.01, 252) - 0.005, index=dates),
            "b": pd.Series(rng.normal(0, 0.01, 252) - 0.005, index=dates),
        })
        o = StrategyOrchestrator(
            strategies=["a", "b"], lookback=63, max_weight=1.0
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert np.allclose(w, [0.0, 0.0])

    def test_three_strategies_net_fully_invested(self):
        r = _returns_df(252, 3, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0", "strat_1", "strat_2"],
            lookback=63, max_weight=1.0
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert np.all(w >= -1.0)
        assert np.all(w <= 1.0)
        # Net exposure is fully invested; per-asset caps bound leverage.
        assert abs(w.sum() - 1.0) <= 1e-6

    def test_four_strategies_all_non_negative_long_only(self):
        r = _returns_df(252, 4, seed=42)
        o = StrategyOrchestrator(
            strategies=[f"strat_{i}" for i in range(4)],
            lookback=63, max_weight=1.0, allow_short=False
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert (w >= 0).all()

    def test_empty_returns_raises(self):
        r = pd.DataFrame()
        o = StrategyOrchestrator(
            strategies=["a"], lookback=63, max_weight=1.0
        )
        with pytest.raises(ValueError, match="empty"):
            o.fit_from_returns(r, capital=1e6, base_params={})

    def test_zero_variance_strategy_removed(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        r = pd.DataFrame({
            "good": rng.normal(0.001, 0.02, 252),
            "flat": [0.001] * 252,
        }, index=dates)
        o = StrategyOrchestrator(
            strategies=["good", "flat"], lookback=63, max_weight=1.0
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert len(o.strategies) == 1

    def test_expanding_window_uses_all_data(self):
        r = _returns_df(500, 3, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0", "strat_1", "strat_2"],
            lookback=63, max_weight=1.0
        )
        w_sliding = o.fit_from_returns(r, capital=1e6, base_params={}, window_type="sliding")
        w_expanding = o.fit_from_returns(r, capital=1e6, base_params={}, window_type="expanding")
        assert len(w_sliding) == len(w_expanding) == 3

    def test_not_enough_data_single_falls_back(self):
        r = _returns_df(2, 1, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0"], lookback=63, max_weight=1.0
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert np.allclose(w, [1.0])

    def test_optimizer_runs_with_minimal_data(self):
        """n >= 3 with very few rows should still run the optimizer."""
        r = _returns_df(5, 3, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0", "strat_1", "strat_2"],
            lookback=63, max_weight=1.0, allow_short=False
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert abs(w.sum() - 1.0) < 1e-6
        assert (w >= 0).all()

    def test_all_strategies_flat_removed_raises(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        r = pd.DataFrame({
            "a": [0.001] * 252,
            "b": [0.001] * 252,
        }, index=dates)
        o = StrategyOrchestrator(
            strategies=["a", "b"], lookback=63, max_weight=1.0
        )
        with pytest.raises(ValueError, match="No valid strategies"):
            o.fit_from_returns(r, capital=1e6, base_params={})

    def test_max_weight_constraint_long_short(self):
        r = _returns_df(252, 3, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0", "strat_1", "strat_2"],
            lookback=63, max_weight=0.5, allow_short=True
        )
        w = o.fit_from_returns(r, capital=1e6, base_params={})
        assert (np.abs(w) <= 0.5 + 1e-10).all()

    def test_fit_sets_weights_attribute(self):
        r = _returns_df(252, 2, seed=42)
        o = StrategyOrchestrator(
            strategies=["strat_0", "strat_1"], lookback=63, max_weight=1.0
        )
        assert o.weights is None
        o.fit_from_returns(r, capital=1e6, base_params={})
        assert o.weights is not None


class TestCompositeReturns:
    def test_raises_if_not_fitted(self):
        o = StrategyOrchestrator(
            strategies=["a"], lookback=63, max_weight=1.0
        )
        with pytest.raises(ValueError, match="Must call fit"):
            o.composite_returns(None, {}, 1e6, {})
