"""Phase 4: LimitConfig -> gate pipeline mapping + pre-trade decisions."""
import numpy as np
import pandas as pd
import pytest

from quant_research.risk.gates import (
    PreTradeDecision, RiskGatePipeline,
)
from quant_research.risk.limits import LimitConfig, FundLimits


def _calm(n=60, seed=3):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    return pd.Series(rng.normal(0.0005, 0.002, n), index=dates)


def test_from_limits_thresholds_match_config():
    limits = LimitConfig()
    fund_pipe = RiskGatePipeline.from_limits(limits, level="fund")
    by_name = {g.name: g for g in fund_pipe.gates}
    assert set(by_name) == {'VaR', 'CVaR', 'Leverage', 'Drawdown', 'Volatility'}
    assert by_name['VaR'].threshold == limits.fund.max_var_95
    assert by_name['CVaR'].threshold == limits.fund.max_var_95 * 1.5
    assert by_name['Leverage'].threshold == limits.fund.max_leverage
    assert fund_pipe.fail_fast is False

    book_pipe = RiskGatePipeline.from_limits(limits, level="book")
    assert {g.name for g in book_pipe.gates} == {
        'VaR', 'CVaR', 'Concentration', 'Correlation',
        'Leverage', 'Drawdown', 'Volatility'}
    assert book_pipe.fail_fast is True

    strat_pipe = RiskGatePipeline.from_limits(limits, level="strategy")
    assert {g.name for g in strat_pipe.gates} == {
        'VaR', 'CVaR', 'Volatility', 'Drawdown', 'Leverage', 'Concentration'}


def test_from_limits_rejects_unknown_level():
    with pytest.raises(ValueError, match="Unknown limit level"):
        RiskGatePipeline.from_limits(LimitConfig(), level="desk")


def test_pre_trade_pass_on_calm_series():
    pipe = RiskGatePipeline.from_limits(LimitConfig(), level="fund")
    res = pipe.pre_trade(_calm())
    assert res.decision == PreTradeDecision.PASS
    assert res.scale == 1.0
    assert res.proceed is True
    assert len(res.gate_results) == 5


def test_pre_trade_scale_on_vol_breach_only():
    limits = LimitConfig(fund=FundLimits(max_var_95=-0.5, max_drawdown=-0.9,
                                        max_leverage=10.0, max_volatility=0.05))
    pipe = RiskGatePipeline.from_limits(limits, level="fund")
    rng = np.random.default_rng(9)
    dates = pd.date_range("2024-01-01", periods=120, freq="B")
    rets = pd.Series(rng.normal(0.0, 0.008, 120), index=dates)  # vol ~12.7%
    w = pd.DataFrame({"a": 0.5, "b": 0.5}, index=dates)
    res = pipe.pre_trade(rets, weights=w)
    assert res.decision == PreTradeDecision.SCALE
    assert 0.2 <= res.scale < 1.0
    vol = rets.std() * np.sqrt(252)
    assert res.scale == pytest.approx(max(0.2, 0.05 / vol))


def test_pre_trade_reject_on_drawdown():
    pipe = RiskGatePipeline.from_limits(LimitConfig(), level="fund")
    dates = pd.date_range("2024-01-01", periods=60, freq="B")
    rets = pd.Series(np.concatenate([np.full(30, 0.001), np.full(30, -0.02)]),
                     index=dates)
    res = pipe.pre_trade(rets)
    assert res.decision == PreTradeDecision.REJECT
    assert res.scale == 0.0
    assert res.proceed is False


def test_pre_trade_reject_fail_closed_on_short_history():
    pipe = RiskGatePipeline.from_limits(LimitConfig(), level="fund")
    res = pipe.pre_trade(pd.Series([0.001] * 5))
    assert res.decision == PreTradeDecision.REJECT
    res_none = pipe.pre_trade(None)
    assert res_none.decision == PreTradeDecision.REJECT
