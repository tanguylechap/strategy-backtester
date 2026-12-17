"""Phase 3b: deprecated shims must reproduce the original classes exactly.

Originals were snapshotted to /tmp/orig_{simulator,portfolio}.py before the
rewrite (relative imports repointed to absolute for loading).
"""
import importlib.util
import os
import warnings

import numpy as np
import pandas as pd
import pytest

from quant_research.execution.ledger import Ledger
from quant_research.execution.order import Order, OrderSide, OrderType

warnings.simplefilter("ignore", DeprecationWarning)


def _load_original(path, mod_name, patch_from):
    if not os.path.exists(path):
        pytest.skip(f"legacy snapshot not available: {path}")
    src = open(path).read().replace(
        "from .order import",
        "from quant_research.execution.order import")
    patched = f"/tmp/{mod_name}.py"
    with open(patched, "w") as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location(mod_name, patched)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def orig_sim():
    return _load_original("/tmp/orig_simulator.py", "orig_sim_mod", True)


@pytest.fixture(scope="module")
def orig_track():
    return _load_original("/tmp/orig_portfolio.py", "orig_track_mod", True)


def _bars(n=25, seed=7, symbols=("AAA", "BBB")):
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    cols = {}
    for j, sym in enumerate(symbols):
        cols[sym] = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)) + j * 0.1)
    return pd.DataFrame(cols, index=dates)


def _orders(n=60, seed=11):
    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(n):
        sym = "AAA" if rng.random() < 0.5 else "BBB"
        side = OrderSide.BUY if rng.random() < 0.5 else OrderSide.SELL
        qty = float(rng.integers(1, 40))
        if rng.random() < 0.2:
            orders.append(Order(symbol=sym, side=side, quantity=qty,
                                order_type=OrderType.LIMIT,
                                limit_price=float(rng.uniform(50, 150))))
        else:
            orders.append(Order(symbol=sym, side=side, quantity=qty))
    return orders


def _fresh(order):
    return Order(symbol=order.symbol, side=order.side, quantity=order.quantity,
                 order_type=order.order_type, limit_price=order.limit_price)


def test_simulator_shim_matches_original(orig_sim):
    from quant_research.execution.simulator import ExecutionSimulator
    bars, orders = _bars(), _orders()
    orig = orig_sim.ExecutionSimulator(initial_cash=100_000.0, commission_rate=0.002)
    shim = ExecutionSimulator(initial_cash=100_000.0, commission_rate=0.002)
    for i, order in enumerate(orders):
        bar, ts = bars.iloc[[i % len(bars)]], bars.index[i % len(bars)]
        fo = orig.execute_order(_fresh(order), bar, ts)
        fs = shim.execute_order(_fresh(order), bar, ts)
        assert (fo is None) == (fs is None)
        if fo is None:
            continue
        assert (fo.symbol, fo.side, fo.quantity, fo.price,
                fo.commission) == (fs.symbol, fs.side, fs.quantity,
                                   fs.price, fs.commission)
    assert orig.get_cash() == shim.get_cash()
    assert orig.get_positions() == shim.get_positions()
    assert [ (f.order_id is not None) for f in shim.get_fills()]
    # Valuation on every bar shape, incl. {sym}_Close preference and Close-only.
    for bar in [bars,
                bars.rename(columns={"AAA": "AAA_Close", "BBB": "BBB_Close"}),
                pd.DataFrame({"Close": [101.0, 102.0]}),
                pd.DataFrame({"Open": [1.0]})]:
        assert orig.get_portfolio_value(bar) == shim.get_portfolio_value(bar)


def test_tracker_shim_matches_original(orig_track):
    from quant_research.execution.portfolio import PortfolioTracker
    bars, orders = _bars(), _orders()
    orig = orig_track.PortfolioTracker(initial_cash=100_000.0)
    shim = PortfolioTracker(initial_cash=100_000.0)
    sim_fills = []
    from quant_research.execution.simulator import ExecutionSimulator
    sim = ExecutionSimulator(initial_cash=100_000.0, commission_rate=0.002)
    for i, order in enumerate(orders):
        bar, ts = bars.iloc[[i % len(bars)]], bars.index[i % len(bars)]
        f = sim.execute_order(_fresh(order), bar, ts)
        if f is not None:
            sim_fills.append(f)
    for f in sim_fills:
        orig.update(f)
        shim.update(f)
    assert orig.get_cash() == shim.get_cash()
    assert orig.get_all_positions().keys() == shim.get_all_positions().keys()
    for sym in orig.get_all_positions():
        a, b = orig.get_position(sym), shim.get_position(sym)
        assert (a.quantity, a.avg_price) == (b.quantity, b.avg_price)
    bar = bars.iloc[[-1]]
    orig.update_market_values(bar)
    shim.update_market_values(bar)
    assert orig.get_total_value() == shim.get_total_value()
    ts = bars.index[-1]
    so, ss = orig.snapshot(ts), shim.snapshot(ts)
    assert (so.cash, so.total_value, so.total_pnl) == (ss.cash, ss.total_value, ss.total_pnl)
    assert list(orig.get_returns()) == list(shim.get_returns())
    assert list(orig.get_pnl()) == list(shim.get_pnl())
    assert len(orig.get_history()) == len(shim.get_history())


def test_shims_emit_deprecation():
    from quant_research.execution.portfolio import PortfolioTracker
    from quant_research.execution.simulator import ExecutionSimulator
    with pytest.warns(DeprecationWarning):
        ExecutionSimulator()
    with pytest.warns(DeprecationWarning):
        PortfolioTracker()


def test_shims_are_ledgers():
    from quant_research.execution.portfolio import PortfolioTracker
    from quant_research.execution.simulator import ExecutionSimulator
    assert isinstance(ExecutionSimulator(), Ledger)
    assert isinstance(PortfolioTracker(), Ledger)
