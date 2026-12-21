"""Target-weight to Alpaca paper order planning and execution."""
from __future__ import annotations

import time as time_module
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Optional

import pandas as pd

from .ratelimit import SlidingWindowRateLimiter


@dataclass
class OrderIntent:
    symbol: str
    side: str  # "buy" or "sell"
    qty: float
    phase: str  # "close" (flip close) or "open"


@dataclass
class RebalancePlan:
    intents: list[OrderIntent] = field(default_factory=list)
    skipped: Dict[str, str] = field(default_factory=dict)


@dataclass
class ExecutionReport:
    submitted: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    skipped_opens: Dict[str, str] = field(default_factory=dict)


def _enum_value(value: Any) -> Any:
    return getattr(value, "value", value)


def signed_positions(positions: list[Any]) -> Dict[str, float]:
    """Convert Alpaca Position objects into signed quantities (short < 0)."""
    result: Dict[str, float] = {}
    for position in positions:
        symbol = str(getattr(position, "symbol", "") or "").strip().upper()
        if not symbol:
            continue
        qty = float(getattr(position, "qty", 0.0) or 0.0)
        side = str(_enum_value(getattr(position, "side", "")) or "").lower()
        result[symbol] = -abs(qty) if "short" in side else abs(qty)
    return result


def latest_prices(bars: pd.DataFrame) -> Dict[str, float]:
    if bars is None or bars.empty:
        return {}
    last = bars.sort_values("timestamp").groupby("symbol")["close"].last()
    return {str(symbol): float(price) for symbol, price in last.items() if pd.notna(price) and float(price) > 0}


def asset_info_from_universe(universe: pd.DataFrame) -> Dict[str, Dict[str, bool]]:
    if universe is None or universe.empty:
        return {}
    return {
        str(row.symbol): {
            "fractionable": bool(row.fractionable),
            "shortable": bool(row.shortable),
        }
        for row in universe.itertuples(index=False)
    }


def plan_rebalance(
    target_weights: Mapping[str, float],
    prices: Mapping[str, float],
    positions: Mapping[str, float],
    assets: Mapping[str, Mapping[str, bool]],
    equity: float,
    *,
    min_notional: float = 1.0,
) -> RebalancePlan:
    """Plan market orders to move current signed positions to target weights.

    Longs use fractional quantities when the asset is fractionable; shorts are
    whole-share only. Opposite-sign changes are split into a close phase and
    an open phase. No extra sizing or exposure rules are applied.
    """
    plan = RebalancePlan()
    symbols = sorted(set(target_weights) | set(positions))
    for symbol in symbols:
        target_weight = float(target_weights.get(symbol, 0.0) or 0.0)
        current_qty = float(positions.get(symbol, 0.0) or 0.0)
        price = prices.get(symbol)
        if price is None or price <= 0 or not pd.notna(price):
            plan.skipped[symbol] = "missing_price"
            continue
        info = assets.get(symbol)
        if info is None:
            plan.skipped[symbol] = "not_in_universe"
            continue

        target_qty = 0.0
        if target_weight != 0.0:
            target_value = target_weight * equity
            if target_weight > 0:
                raw_qty = target_value / price
                if info.get("fractionable", False):
                    target_qty = round(raw_qty, 6)
                else:
                    target_qty = float(int(raw_qty))
                if target_qty > 0 and target_qty * price < min_notional:
                    target_qty = 0.0
                    if current_qty == 0:
                        plan.skipped[symbol] = "below_min_notional"
            else:
                if not info.get("shortable", False):
                    plan.skipped[symbol] = "not_shortable"
                    continue
                whole = int(abs(target_value) / price)
                if whole < 1:
                    plan.skipped[symbol] = "below_one_short_share"
                    continue
                target_qty = -float(whole)

        if current_qty == 0.0 and target_qty == 0.0:
            continue

        if target_qty == 0.0:
            side = "sell" if current_qty > 0 else "buy"
            plan.intents.append(OrderIntent(symbol, side, round(abs(current_qty), 6), "close"))
            continue

        if current_qty != 0.0 and (current_qty > 0) != (target_qty > 0):
            close_side = "sell" if current_qty > 0 else "buy"
            plan.intents.append(OrderIntent(symbol, close_side, round(abs(current_qty), 6), "close"))
            open_side = "buy" if target_qty > 0 else "sell"
            plan.intents.append(OrderIntent(symbol, open_side, round(abs(target_qty), 6), "open"))
            continue

        delta = target_qty - current_qty
        if abs(delta) < 1e-9:
            continue
        qty = round(abs(delta), 6)
        if qty * price < min_notional:
            plan.skipped[symbol] = "below_min_notional"
            continue
        plan.intents.append(
            OrderIntent(symbol, "buy" if delta > 0 else "sell", qty, "open")
        )
    return plan


class PaperExecutor:
    """Submit a RebalancePlan to Alpaca paper with throttling and flip handling."""

    def __init__(
        self,
        broker: Any,
        *,
        max_orders_per_minute: int = 180,
        sleep: Callable[[float], None] = time_module.sleep,
        monotonic: Callable[[], float] = time_module.monotonic,
        close_timeout_seconds: float = 45.0,
        poll_interval_seconds: float = 1.0,
    ):
        self.broker = broker
        self._sleep = sleep
        self._monotonic = monotonic
        self.close_timeout_seconds = close_timeout_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self.limiter = SlidingWindowRateLimiter(
            max_calls=max_orders_per_minute,
            period_seconds=60.0,
            sleep=sleep,
        )

    def _submit(self, intent: OrderIntent, run_id: str, sequence: int) -> Any:
        client_order_id = f"qr-{run_id}-{sequence:05d}-{intent.symbol}"[:48]
        self.limiter.wait()
        return self.broker.submit_market_order(
            intent.symbol, intent.qty, intent.side, client_order_id
        )

    @staticmethod
    def _order_id(order: Any) -> str:
        if isinstance(order, dict):
            return str(order.get("id"))
        return str(getattr(order, "id", ""))

    @staticmethod
    def _order_status(order: Any) -> str:
        value = order.get("status") if isinstance(order, dict) else getattr(order, "status", "")
        return str(_enum_value(value) or "").lower()

    def _wait_for_close_orders(self, order_ids: list[str]) -> set[str]:
        pending = set(order_ids)
        if not pending:
            return set()
        deadline = self._monotonic() + self.close_timeout_seconds
        while pending and self._monotonic() < deadline:
            try:
                open_orders = self.broker.get_open_orders()
                open_ids = {self._order_id(order) for order in open_orders}
                pending &= open_ids
            except Exception:
                pass
            if pending:
                self._sleep(self.poll_interval_seconds)
        completed: set[str] = set()
        for order_id in order_ids:
            try:
                order = self.broker.get_order_by_id(order_id)
                if self._order_status(order) in ("filled", "partially_filled"):
                    completed.add(order_id)
            except Exception:
                continue
        return completed

    def execute(self, plan: RebalancePlan, run_id: str) -> ExecutionReport:
        clock = self.broker.get_clock()
        if not bool(_enum_value(getattr(clock, "is_open", False))):
            raise RuntimeError("Refusing to submit paper orders while the US market is closed")

        report = ExecutionReport()
        # Remove stale open orders from a previous/partial cycle before replanning.
        try:
            if self.broker.get_open_orders():
                self.broker.cancel_all_orders()
                self._sleep(self.poll_interval_seconds)
        except Exception as exc:
            raise RuntimeError(f"Could not reconcile open paper orders: {exc}") from exc

        sequence = 0
        close_by_symbol: Dict[str, str] = {}
        for intent in [item for item in plan.intents if item.phase == "close"]:
            sequence += 1
            try:
                order = self._submit(intent, run_id, sequence)
                order_id = self._order_id(order)
                close_by_symbol[intent.symbol] = order_id
                report.submitted.append(
                    {"symbol": intent.symbol, "side": intent.side, "qty": intent.qty,
                     "phase": "close", "order_id": order_id, "status": self._order_status(order)}
                )
            except Exception as exc:
                report.failed.append(
                    {"symbol": intent.symbol, "side": intent.side, "qty": intent.qty,
                     "phase": "close", "error": str(exc)}
                )

        completed_closes = self._wait_for_close_orders(list(close_by_symbol.values()))

        for intent in [item for item in plan.intents if item.phase == "open"]:
            if intent.symbol in close_by_symbol and close_by_symbol[intent.symbol] not in completed_closes:
                report.skipped_opens[intent.symbol] = "close_order_not_filled"
                continue
            sequence += 1
            try:
                order = self._submit(intent, run_id, sequence)
                report.submitted.append(
                    {"symbol": intent.symbol, "side": intent.side, "qty": intent.qty,
                     "phase": "open", "order_id": self._order_id(order),
                     "status": self._order_status(order)}
                )
            except Exception as exc:
                report.failed.append(
                    {"symbol": intent.symbol, "side": intent.side, "qty": intent.qty,
                     "phase": "open", "error": str(exc)}
                )
        return report
