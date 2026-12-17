"""Phase 4: fund-level pre-trade veto/scale through MultiStrategyFund."""
import numpy as np
import pandas as pd

from quant_research.fund import MultiStrategyFund
from quant_research.fund.book import StrategyBook
from quant_research.risk.gates import PreTradeDecision
from quant_research.risk.limits import FundLimits, LimitConfig
from quant_research.strategies.engine import BaseStrategy


class _NoisyStrategy(BaseStrategy):
    def run(self, data, capital, **params):
        seed = params.get("seed", 1)
        n = len(data) if isinstance(data, pd.DataFrame) else 60
        index = data.index if isinstance(data, pd.DataFrame) else None
        rng = np.random.default_rng(seed)
        rets = pd.Series(rng.normal(0.001, 0.01, n), index=index)
        return {"returns": rets,
                "equity_curve": capital * (1 + rets).cumprod()}


def _make_fund(**fund_kwargs):
    fund = MultiStrategyFund(initial_capital=1_000_000, **fund_kwargs)
    for book_name, seed in (("book_a", 1), ("book_b", 2)):
        book = StrategyBook(book_name)
        book.add_strategy("s", _NoisyStrategy, weight=1.0,
                          params={"seed": seed})
        fund.add_book(book_name, book)
    dates = pd.date_range("2025-01-01", periods=60, freq="B")
    data = {name: {"AA": pd.DataFrame({"Close": 100.0}, index=dates)}
            for name in ("book_a", "book_b")}
    return fund, data


def test_fund_reject_holds_cash():
    limits = LimitConfig(fund=FundLimits(max_var_95=0.5))  # impossible bar
    fund, data = _make_fund(limits=limits)
    result = fund.run(data)
    assert result.allocation.metadata["pre_trade"]["decision"] == "REJECT"
    assert all(w == 0.0 for w in result.allocation.weights.values())
    assert np.allclose(result.fund_returns.values, 0.0)
    assert np.allclose(result.fund_equity.values, 1_000_000.0)


def test_fund_scale_reduces_exposure():
    limits = LimitConfig(fund=FundLimits(max_volatility=0.02, max_var_95=-1.0,
                                        max_drawdown=-1.0, max_leverage=10.0))
    fund, data = _make_fund(limits=limits)
    result = fund.run(data)
    pre = result.allocation.metadata["pre_trade"]
    assert pre["decision"] == "SCALE"
    assert 0.2 <= pre["scale"] < 1.0
    # Full-exposure fund with default limits earns more on these drifts.
    plain, _ = _make_fund()
    plain_result = plain.run(data)
    assert (result.fund_equity.iloc[-1] - 1_000_000) < (
        plain_result.fund_equity.iloc[-1] - 1_000_000)


def test_fund_pass_keeps_default_behavior():
    fund, data = _make_fund()
    result = fund.run(data)
    assert result.allocation.metadata["pre_trade"]["decision"] == "PASS"
    assert abs(sum(result.allocation.weights.values()) - 1.0) < 1e-9
