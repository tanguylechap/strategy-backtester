"""Deprecated execution shims remain thin Ledger-backed compatibility APIs."""
import warnings

import pandas as pd
import pytest

from quant_research.execution.ledger import Ledger
from quant_research.execution.order import Order, OrderSide
from quant_research.execution.portfolio import PortfolioTracker
from quant_research.execution.simulator import ExecutionSimulator


def _bar(price=100.0):
    dates = pd.date_range("2024-01-01", periods=2, freq="B")
    return pd.DataFrame({"AAA": [price, price]}, index=dates)


def test_shims_are_ledgers_and_warn():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sim = ExecutionSimulator(initial_cash=10_000, commission_rate=0.001)
        tracker = PortfolioTracker(initial_cash=10_000)
    assert isinstance(sim, Ledger)
    assert isinstance(tracker, Ledger)
    assert any(issubclass(w.category, DeprecationWarning) for w in caught)


def test_simulator_shim_executes_and_marks():
    sim = ExecutionSimulator(initial_cash=10_000, commission_rate=0.001)
    bar = _bar()
    fill = sim.execute_order(
        Order(symbol="AAA", side=OrderSide.BUY, quantity=10),
        bar, bar.index[0])
    assert fill is not None
    assert fill.quantity == 10
    assert sim.get_cash() < 10_000
    assert sim.get_portfolio_value(bar) > 0


def test_tracker_shim_tracks_cash_and_positions():
    sim = ExecutionSimulator(initial_cash=10_000, commission_rate=0.001)
    tracker = PortfolioTracker(initial_cash=10_000)
    bar = _bar()
    fill = sim.execute_order(
        Order(symbol="AAA", side=OrderSide.BUY, quantity=10),
        bar, bar.index[0])
    tracker.update(fill)
    assert tracker.get_cash() == pytest.approx(sim.get_cash())
    assert tracker.get_position("AAA").quantity == 10
    tracker.update_market_values(bar)
    assert tracker.get_total_value() == pytest.approx(sim.get_portfolio_value(bar))
