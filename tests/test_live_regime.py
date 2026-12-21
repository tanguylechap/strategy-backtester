"""Causality and persistence tests for the HMM regime overlay."""
import numpy as np
import pandas as pd
import pytest

from quant_research.live.regime import (
    RegimeSpec,
    causal_hmm_walkforward,
    fit_regime_model,
    latest_regime_state,
    multiplier_for_state,
)


def _returns(n=360, seed=9):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    vol = np.where(np.arange(n) < n // 2, 0.006, 0.025)
    return pd.Series(rng.normal(0.0, vol), index=idx)


def test_hmm_walkforward_future_perturbation_does_not_change_past():
    returns = _returns(380)
    spec = RegimeSpec(benchmark="SPY", n_states=2, train_window=252, test_window=21)
    labels_a, probs_a = causal_hmm_walkforward(returns, spec)
    modified = returns.copy()
    cutoff = returns.index[300]
    modified.loc[modified.index > cutoff] *= 4.0
    labels_b, probs_b = causal_hmm_walkforward(modified, spec)
    pd.testing.assert_series_equal(labels_a.loc[:cutoff], labels_b.loc[:cutoff])
    pd.testing.assert_frame_equal(probs_a.loc[:cutoff], probs_b.loc[:cutoff])


def test_state_order_is_sorted_by_volatility():
    returns = _returns(400)
    spec = RegimeSpec(benchmark="SPY", n_states=3, train_window=252, test_window=21)
    fitted = fit_regime_model(returns.iloc[:252], spec)
    variances = np.asarray(fitted.model.covars_).reshape(spec.n_states, -1)[:, 0]
    ordered = variances[fitted.state_order]
    assert np.all(np.diff(ordered) >= 0)


def test_latest_regime_state_cache(tmp_path):
    returns = _returns(600)
    spec = RegimeSpec(benchmark="SPY", n_states=3, train_window=252, test_window=21)
    first = latest_regime_state(returns, spec, tmp_path)
    assert first.state in {"State 0", "State 1", "State 2"}
    assert sum(first.probabilities.values()) == pytest.approx(1.0, abs=1e-6)
    assert (tmp_path / "regime").exists()
    second = latest_regime_state(returns, spec, tmp_path)
    assert second.state == first.state
    assert second.as_of == first.as_of


def test_multiplier_lookup_defaults_to_one():
    overlay = {"multipliers": {"State 0": 1.0, "State 1": 3.0, "State 2": 3.0}}
    assert multiplier_for_state(overlay, "State 1") == 3.0
    assert multiplier_for_state(overlay, "Unknown") == 1.0


def test_analytics_hmm_walkforward_delegates_to_causal_engine():
    from quant_research.analytics.engine import AnalyticsEngine
    returns = _returns(340)
    labels = AnalyticsEngine.hmm_regimes_walkforward(
        returns, n_states=2, train_window=252, test_window=21,
    )
    assert len(labels) == len(returns)
    assert (labels == "Unknown").sum() == 252
    later = labels.iloc[252:]
    assert set(later.unique()).issubset({"State 0", "State 1"})
