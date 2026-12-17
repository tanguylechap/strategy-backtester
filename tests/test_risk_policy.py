"""Tests for the unified RiskPolicy facade."""
import numpy as np
import pandas as pd
import pytest

from quant_research.risk.limits import (
    BookLimits, DEFAULT_LIMITS, FundLimits, LimitConfig, StrategyLimits,
)
from quant_research.risk.policy import RiskPolicy
from quant_research.risk.strategy_risk import StrategyRiskMonitor
from quant_research.risk.book_risk import BookRiskAggregator
from quant_research.risk.fund_risk import FundRiskManager
from quant_research.fund.book import StrategyBook
from quant_research.fund.fund import MultiStrategyFund


def _returns(n=60, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2022-01-03", periods=n, freq="B")
    return pd.Series(rng.normal(0.0005, 0.02, n), index=dates)


class TestRiskPolicyLimits:
    def test_default_is_independent_copy_of_default_limits(self):
        policy = RiskPolicy()
        assert policy.limits.strategy == DEFAULT_LIMITS.strategy
        assert policy.limits.book == DEFAULT_LIMITS.book
        assert policy.limits.fund == DEFAULT_LIMITS.fund
        policy.limits.book.max_leverage = 9.0
        assert DEFAULT_LIMITS.book.max_leverage == 1.5

    def test_from_any_accepts_canonical_and_legacy_limits(self):
        limits = LimitConfig(book=BookLimits(max_leverage=2.5))
        policy = RiskPolicy.from_any(limits)
        assert policy.limits is limits
        assert RiskPolicy.from_any(policy) is policy
        assert RiskPolicy.from_any(None).limits.strategy == DEFAULT_LIMITS.strategy
        assert RiskPolicy.from_any(StrategyLimits(max_volatility=0.5)).limits.strategy.max_volatility == 0.5
        assert RiskPolicy.from_any(BookLimits(max_leverage=3.0)).limits.book.max_leverage == 3.0
        assert RiskPolicy.from_any(FundLimits(max_leverage=4.0)).limits.fund.max_leverage == 4.0

    def test_from_any_rejects_unknown_type(self):
        with pytest.raises(TypeError):
            RiskPolicy.from_any({"max_leverage": 1.0})

    def test_pipeline_uses_policy_limits(self):
        policy = RiskPolicy(LimitConfig(fund=FundLimits(max_leverage=3.0)))
        pipeline = policy.pipeline("fund")
        leverage_gate = next(g for g in pipeline.gates if g.name == "Leverage")
        assert leverage_gate.threshold == 3.0
        with pytest.raises(ValueError):
            policy.pipeline("unknown")


class TestRiskPolicyMetrics:
    def test_metrics_match_manual_calculations(self):
        returns = _returns()
        policy = RiskPolicy()
        cumulative = (1 + returns).cumprod()
        peak = cumulative.expanding().max()
        expected_dd = ((cumulative - peak) / peak).min()
        assert policy.max_drawdown(returns) == pytest.approx(expected_dd)
        assert policy.annualized_volatility(returns, 252) == pytest.approx(
            returns.std() * np.sqrt(252))
        assert policy.historical_var(returns) == pytest.approx(
            np.percentile(returns, 5))
        assert policy.historical_var(returns.iloc[:5]) is None

    def test_exposure_breakdown_and_concentration(self):
        weights = pd.Series({"a": 0.8, "b": -0.3, "c": 0.5})
        policy = RiskPolicy()
        exposure = policy.exposure_breakdown(weights)
        assert exposure.long_exposure == pytest.approx(1.3)
        assert exposure.short_exposure == pytest.approx(0.3)
        assert exposure.gross_exposure == pytest.approx(1.6)
        assert exposure.net_exposure == pytest.approx(1.0)
        concentration = policy.concentration(weights, exposure.gross_exposure)
        assert concentration["a"] == pytest.approx(0.8 / 1.6)
        assert policy.concentration(weights, 0.0) == {}

    def test_benchmark_correlation_requires_overlap(self):
        returns = _returns(n=30)
        policy = RiskPolicy()
        assert policy.benchmark_correlation(returns, None) is None
        assert policy.benchmark_correlation(returns, returns.iloc[:5]) is None
        assert policy.benchmark_correlation(returns, returns) == pytest.approx(1.0)


class TestMonitorsUseSharedPolicy:
    def test_monitors_accept_policy_and_apply_component_limits(self):
        policy = RiskPolicy(LimitConfig(
            strategy=StrategyLimits(max_drawdown=-0.99, max_volatility=5.0,
                                    max_var_95=-1.0),
            book=BookLimits(max_leverage=3.0, max_concentration=5.0,
                            max_drawdown=-0.99, max_volatility=5.0,
                            max_var_95=-1.0),
            fund=FundLimits(max_leverage=3.0, max_net_exposure=5.0,
                            max_drawdown=-0.99, max_volatility=5.0,
                            max_var_95=-1.0),
        ))
        returns = _returns()

        strategy_breaches = StrategyRiskMonitor(policy=policy).check("s", returns)
        assert strategy_breaches == []

        book_risk = BookRiskAggregator(policy=policy).aggregate(
            "b", {"s": returns}, {"s": 2.0})
        assert book_risk.total_exposure == pytest.approx(2.0)
        assert book_risk.breaches == []

        fund_risk = FundRiskManager(policy=policy).check(
            {"b": returns}, {"b": 2.5})
        assert fund_risk.total_exposure == pytest.approx(2.5)
        assert fund_risk.breaches == []

    def test_legacy_limits_still_configure_monitors(self):
        monitor = StrategyRiskMonitor(StrategyLimits(max_volatility=0.0))
        assert monitor.policy.limits.strategy.max_volatility == 0.0
        assert any(b.metric == "volatility" for b in monitor.check("s", _returns()))

        aggregator = BookRiskAggregator(BookLimits(max_leverage=1.0))
        risk = aggregator.aggregate("b", {"s": _returns()}, {"s": 2.0})
        assert any(b.metric == "total_exposure" for b in risk.breaches)

        manager = FundRiskManager(FundLimits(max_leverage=1.0))
        risk = manager.check({"b": _returns()}, {"b": 2.0})
        assert any(b.metric == "total_exposure" for b in risk.breaches)

    def test_book_and_fund_share_single_policy_instance(self):
        policy = RiskPolicy()
        book = StrategyBook("b", policy=policy)
        assert book._risk_monitor.policy is policy
        assert book._book_risk_aggregator.policy is policy

        fund = MultiStrategyFund()
        assert fund._fund_risk_manager.policy is fund._policy
        assert fund._constructor.policy is fund._policy
