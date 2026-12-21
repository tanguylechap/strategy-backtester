"""Tests for target-weight order planning and paper execution."""
from types import SimpleNamespace

import pytest

from quant_research.live.execution import (
    PaperExecutor,
    plan_rebalance,
)


def _assets():
    return {
        "AAPL": {"fractionable": True, "shortable": True},
        "MSFT": {"fractionable": True, "shortable": True},
        "BRK": {"fractionable": False, "shortable": False},
        "NOSHORT": {"fractionable": True, "shortable": False},
        "FLIP": {"fractionable": True, "shortable": True},
        "CLOSE": {"fractionable": True, "shortable": True},
    }


def test_plan_rebalance_fractional_long_whole_short_and_skips():
    targets = {
        "AAPL": 0.001,        # $100 / $100 = 1 fractional share
        "MSFT": -0.004,       # $400 / $200 = 2 whole short shares
        "BRK": 0.003,         # $300 / $300 = 1 whole share, non-fractionable
        "NOSHORT": -0.001,    # short not permitted
        "FLIP": -0.002,       # current long 5 -> short 2
        "CLOSE": 0.0,         # current long 3.5 -> close
        "MISSING": 0.001,     # no price
    }
    prices = {"AAPL": 100.0, "MSFT": 200.0, "BRK": 300.0, "NOSHORT": 50.0,
              "FLIP": 100.0, "CLOSE": 50.0}
    positions = {"FLIP": 5.0, "CLOSE": 3.5}
    plan = plan_rebalance(targets, prices, positions, _assets(), equity=100_000.0)
    by_key = {(i.symbol, i.phase): i for i in plan.intents}

    assert by_key[("AAPL", "open")].side == "buy"
    assert by_key[("AAPL", "open")].qty == pytest.approx(1.0)
    assert by_key[("MSFT", "open")].side == "sell"
    assert by_key[("MSFT", "open")].qty == pytest.approx(2.0)
    assert by_key[("BRK", "open")].qty == pytest.approx(1.0)
    assert plan.skipped["NOSHORT"] == "not_shortable"
    assert by_key[("FLIP", "close")].side == "sell"
    assert by_key[("FLIP", "close")].qty == pytest.approx(5.0)
    assert by_key[("FLIP", "open")].side == "sell"
    assert by_key[("FLIP", "open")].qty == pytest.approx(2.0)
    assert by_key[("CLOSE", "close")].side == "sell"
    assert by_key[("CLOSE", "close")].qty == pytest.approx(3.5)
    assert plan.skipped["MISSING"] == "missing_price"


class _FakeBroker:
    def __init__(self, *, is_open=True, fill_closes=True, open_orders=None):
        self.is_open = is_open
        self.fill_closes = fill_closes
        self.open_orders = list(open_orders or [])
        self.submitted = []
        self.cancelled = False

    def get_clock(self):
        return SimpleNamespace(is_open=self.is_open)

    def get_open_orders(self):
        return list(self.open_orders)

    def cancel_all_orders(self):
        self.cancelled = True
        self.open_orders = []

    def submit_market_order(self, symbol, qty, side, client_order_id):
        order = {"id": f"ord{len(self.submitted) + 1}", "status": "accepted",
                 "symbol": symbol, "qty": qty, "side": side, "client_order_id": client_order_id}
        self.submitted.append(order)
        return order

    def get_order_by_id(self, order_id):
        status = "filled" if self.fill_closes else "accepted"
        return {"id": order_id, "status": status}


def test_executor_submits_close_then_open_for_flip():
    targets = {"FLIP": -0.002}
    plan = plan_rebalance(targets, {"FLIP": 100.0}, {"FLIP": 5.0}, _assets(), 100_000.0)
    broker = _FakeBroker(is_open=True, fill_closes=True)
    executor = PaperExecutor(broker, sleep=lambda _: None, monotonic=lambda: 0.0,
                             close_timeout_seconds=1.0)
    report = executor.execute(plan, run_id="20261221T154500")
    assert [o["phase"] for o in report.submitted] == ["close", "open"]
    assert broker.submitted[0]["side"] == "sell"
    assert broker.submitted[0]["qty"] == pytest.approx(5.0)
    assert broker.submitted[1]["qty"] == pytest.approx(2.0)
    assert not report.failed
    assert not report.skipped_opens


def test_executor_skips_open_when_close_not_filled():
    targets = {"FLIP": -0.002}
    plan = plan_rebalance(targets, {"FLIP": 100.0}, {"FLIP": 5.0}, _assets(), 100_000.0)
    broker = _FakeBroker(is_open=True, fill_closes=False)
    executor = PaperExecutor(broker, sleep=lambda _: None, monotonic=lambda: 0.0,
                             close_timeout_seconds=1.0)
    report = executor.execute(plan, run_id="20261221T154500")
    assert len(report.submitted) == 1
    assert report.skipped_opens["FLIP"] == "close_order_not_filled"


def test_executor_refuses_when_market_closed():
    broker = _FakeBroker(is_open=False)
    executor = PaperExecutor(broker, sleep=lambda _: None)
    with pytest.raises(RuntimeError, match="market is closed"):
        executor.execute(plan_rebalance({}, {}, {}, {}, 100_000.0), run_id="now")
