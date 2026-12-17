"""Phase 4: PortfolioConstructor — one pipeline, explicit methods."""
import numpy as np
import pandas as pd

from quant_research.fund.portfolio_constructor import (
    ConstructionInput, PortfolioConstructor,
)
from quant_research.risk.gates import PreTradeDecision
from quant_research.risk.limits import LimitConfig
from quant_research.strategies.multi_strategy.rebalancer import Rebalancer


def _pods(seed=5, n=120):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return {
        "pod_a": pd.Series(rng.normal(0.0008, 0.006, n), index=dates),
        "pod_b": pd.Series(rng.normal(0.0004, 0.004, n), index=dates),
    }


def test_risk_parity_weights_sum_to_one():
    c = PortfolioConstructor()
    out = c.construct(ConstructionInput(pod_returns=_pods(), method="risk_parity"))
    assert abs(sum(out.weights.values()) - 1.0) < 1e-9
    assert out.pre_trade.decision == PreTradeDecision.PASS
    assert out.pre_trade.scale == 1.0
    assert out.overlay is not None
    assert out.rebalance is not None
    assert len(out.risk_budgets) == 2
    assert abs(sum(b.risk_pct for b in out.risk_budgets) - 1.0) < 1e-6


def test_deterministic():
    c = PortfolioConstructor()
    a = c.construct(ConstructionInput(pod_returns=_pods(), method="risk_parity"))
    b = c.construct(ConstructionInput(pod_returns=_pods(), method="risk_parity"))
    assert a.weights == b.weights


def test_empty_pods_short_circuits():
    c = PortfolioConstructor()
    out = c.construct(ConstructionInput(pod_returns={}, method="risk_parity"))
    assert out.weights == {}
    assert out.pre_trade.decision == PreTradeDecision.PASS
    assert out.rebalance is not None  # still exactly one rebalance check


def test_overlay_reduces_hot_exposure():
    rng = np.random.default_rng(2)
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    pods = {"hot": pd.Series(rng.normal(0.0, 0.03, 120), index=dates)}
    c = PortfolioConstructor()
    out = c.construct(ConstructionInput(pod_returns=pods, method="equal_weight"))
    assert out.adjusted_weights["hot"] < out.raw_weights["hot"]
    assert out.overlay.adjustments["hot"] < 0


def test_kelly_opt_zero_variance_gets_zero():
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    rng = np.random.default_rng(4)
    pods = {"live": pd.Series(rng.normal(0.001, 0.01, 120), index=dates),
            "flat": pd.Series(0.001, index=dates)}
    c = PortfolioConstructor()
    out = c.construct(ConstructionInput(pod_returns=pods, method="kelly_opt"))
    assert set(out.weights) == {"live", "flat"}
    assert out.weights["flat"] == 0.0
    assert all(np.isfinite(v) for v in out.weights.values())


def test_rebalance_called_once_with_injected_rebalancer(monkeypatch):
    rb = Rebalancer()
    c = PortfolioConstructor(rebalancer=rb)
    real = rb.should_rebalance
    calls = []

    def spy(current, target, date=None):
        calls.append((dict(current), dict(target), date))
        return real(current, target, date)

    monkeypatch.setattr(rb, "should_rebalance", spy)
    out = c.construct(ConstructionInput(pod_returns=_pods(), method="risk_parity"))
    assert len(calls) == 1
    assert set(calls[0][0]) == {"pod_a", "pod_b"}
    assert out.rebalance is not None


def test_scale_propagates_to_weights():
    limits = LimitConfig()
    limits.fund.max_volatility = 0.001  # force a SCALE on noisy pods
    limits.fund.max_var_95 = -1.0
    limits.fund.max_drawdown = -1.0
    c = PortfolioConstructor(limits=limits)
    out = c.construct(ConstructionInput(pod_returns=_pods(), method="equal_weight"))
    assert out.pre_trade.decision == PreTradeDecision.SCALE
    for name in out.adjusted_weights:
        assert out.weights[name] == out.adjusted_weights[name] * out.pre_trade.scale
