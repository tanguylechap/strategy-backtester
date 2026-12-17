"""Phase 3a: Ledger parity — the new single ledger must reproduce the
two legacy classes exactly under legacy-equivalent settings."""
import numpy as np
import pandas as pd

from quant_research.execution.costs import CostModel
from quant_research.execution.ledger import Ledger
from quant_research.execution.order import Order, OrderSide, OrderType
from quant_research.execution.portfolio import PortfolioTracker
from quant_research.execution.simulator import ExecutionSimulator
from quant_research.execution.venue import MarketVenue


def _bars(n=30, seed=7, symbols=("AAA", "BBB")):
    # Per-symbol price columns (no shared 'Close'): named symbols fill via
    # the symbol branch in both the legacy simulator and the new venue.
    # (A Close-only bar fills NO named symbol in legacy semantics —
    # symbol must be in the index or the columns.)
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    cols = {}
    for j, sym in enumerate(symbols):
        cols[sym] = 100 * np.exp(np.cumsum(
            rng.normal(0.0005, 0.01, n)) + j * 0.1)
    return pd.DataFrame(cols, index=dates)


def _order_stream(symbols=("AAA", "BBB"), n=40, seed=11):
    rng = np.random.default_rng(seed)
    orders = []
    for _ in range(n):
        sym = symbols[rng.integers(0, len(symbols))]
        side = OrderSide.BUY if rng.random() < 0.5 else OrderSide.SELL
        orders.append(Order(symbol=sym, side=side,
                            quantity=float(rng.integers(1, 50))))
    return orders


def _run_both(orders, bars, cash=100_000.0):
    sim = ExecutionSimulator(initial_cash=cash, commission_rate=0.001)
    led = Ledger(initial_cash=cash,
                 costs=CostModel.legacy_simulator(0.001),
                 venue=MarketVenue())
    sim_fills, led_fills = [], []
    for i, order in enumerate(orders):
        bar = bars.iloc[[i % len(bars)]]
        ts = bars.index[i % len(bars)]
        # Fresh Order objects per engine (order_id must not collide).
        for eng, store in ((sim, sim_fills), (led, led_fills)):
            o = Order(symbol=order.symbol, side=order.side,
                      quantity=order.quantity, order_type=order.order_type,
                      limit_price=order.limit_price)
            if isinstance(eng, Ledger):
                store.append(eng.execute(o, bar, ts))
            else:
                store.append(eng.execute_order(o, bar, ts))
    return sim, led, sim_fills, led_fills


def test_fill_parity_with_legacy_simulator():
    bars = _bars()
    sim, led, sim_fills, led_fills = _run_both(_order_stream(), bars)
    assert len(sim_fills) == len(led_fills)
    for sf, lf in zip(sim_fills, led_fills):
        assert (sf is None) == (lf is None)
        if sf is None:
            continue
        assert sf.symbol == lf.symbol and sf.side == lf.side
        assert sf.quantity == lf.quantity
        assert sf.price == lf.price
        assert sf.commission == lf.commission
    assert sim.get_cash() == led.get_cash()
    assert sim.get_positions() == led.get_positions()


def test_portfolio_value_parity_with_tracker():
    bars = _bars()
    sim, led, sim_fills, _ = _run_both(_order_stream(), bars)
    tracker = PortfolioTracker(initial_cash=100_000.0)
    for f in sim_fills:
        if f is not None:
            tracker.update(f)
    bar = bars.iloc[[-1]]
    tracker.update_market_values(bar)
    assert tracker.get_total_value() == led.mark_to_market(bar)
    assert tracker.get_cash() == led.get_cash()


def test_limit_and_unfillable_parity():
    bars = _bars(5)
    sim = ExecutionSimulator(initial_cash=1_000_000, commission_rate=0.001)
    led = Ledger(initial_cash=1_000_000,
                 costs=CostModel.legacy_simulator(0.001),
                 venue=MarketVenue())
    bar = bars.iloc[[0]]
    ts = bars.index[0]
    px = float(bar["AAA"].iloc[-1])
    # Limit buy above market fills in both; below does not.
    assert (sim.execute_order(
        Order(symbol="AAA", side=OrderSide.BUY, quantity=10,
              order_type=OrderType.LIMIT, limit_price=px * 2),
        bar, ts) is not None)
    assert (led.execute(
        Order(symbol="AAA", side=OrderSide.BUY, quantity=10,
              order_type=OrderType.LIMIT, limit_price=px * 2),
        bar, ts) is not None)
    assert (sim.execute_order(
        Order(symbol="AAA", side=OrderSide.BUY, quantity=10,
              order_type=OrderType.LIMIT, limit_price=px / 2),
        bar, ts) is None)
    assert (led.execute(
        Order(symbol="AAA", side=OrderSide.BUY, quantity=10,
              order_type=OrderType.LIMIT, limit_price=px / 2),
        bar, ts) is None)
    # Unknown symbol with no price column is unfillable in both.
    empty = pd.DataFrame({"Open": [1.0]})
    assert sim.execute_order(
        Order(symbol="ZZZ", side=OrderSide.BUY, quantity=1), empty, ts) is None
    assert led.execute(
        Order(symbol="ZZZ", side=OrderSide.BUY, quantity=1), empty, ts) is None
    # SELL with no position returns None in both (long-only legacy mode).
    assert sim.execute_order(
        Order(symbol="QQQ", side=OrderSide.SELL, quantity=5), bar, ts) is None
    assert led.execute(
        Order(symbol="QQQ", side=OrderSide.SELL, quantity=5), bar, ts) is None


def test_short_and_borrow_when_enabled():
    bars = _bars(5)
    led = Ledger(initial_cash=1_000_000,
                 costs=CostModel(commission_bps=0.0, allow_short=True,
                                borrow_rate_ann=0.10),
                 venue=MarketVenue())
    bar = bars.iloc[[0]]
    ts = bars.index[0]
    px = float(bar["AAA"].iloc[-1])
    f = led.execute(Order(symbol="AAA", side=OrderSide.SELL, quantity=100),
                    bar, ts)
    assert f is not None and led.get_positions()["AAA"] == -100
    charged = led.accrue_borrow({"AAA": px}, days=10)
    assert charged == 100 * px * 0.10 * 10 / 365.0
    c = led.execute(Order(symbol="AAA", side=OrderSide.BUY, quantity=40),
                    bar, ts)
    assert c is not None and led.get_positions()["AAA"] == -60


def test_cost_floor_matches_cost_pct():
    # T3-1 at ledger level: CostModel(commission_bps=cost_pct*1e4) charges
    # exactly cost_pct of notional per leg (the engine's cost floor).
    bars = _bars(3)
    led = Ledger(initial_cash=1_000_000.0,
                 costs=CostModel(commission_bps=20.0),
                 venue=MarketVenue())
    bar, ts = bars.iloc[[0]], bars.index[0]
    px = float(bar["AAA"].iloc[-1])
    f1 = led.execute(Order(symbol="AAA", side=OrderSide.BUY, quantity=100),
                     bar, ts)
    f2 = led.execute(Order(symbol="AAA", side=OrderSide.SELL, quantity=100),
                     bar, ts)
    assert f1.commission == 100 * px * 0.002
    assert f2.commission == 100 * px * 0.002
    assert (f1.commission + f2.commission) >= 2 * 0.002 * 100 * px


def test_snapshot_returns_history():
    bars = _bars(6)
    led = Ledger(initial_cash=50_000.0,
                 costs=CostModel.legacy_simulator(),
                 venue=MarketVenue())
    for i in range(5):
        led.execute(Order(symbol="AAA", side=OrderSide.BUY, quantity=10),
                    bars.iloc[[i]], bars.index[i])
        led.snapshot(bars.index[i], bars.iloc[[i]])
    assert len(led.history) == 5
    rets = led.get_returns()
    assert len(rets) == 4 and np.isfinite(rets).all()
    assert np.isfinite(led.get_pnl()).all()
