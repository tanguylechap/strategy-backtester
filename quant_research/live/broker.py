"""Paper-only Alpaca client wrapper.

No method in this module can target the live Alpaca endpoint. ``paper=True`` is
mandatory and the resolved host is validated before a client is constructed.
"""
from __future__ import annotations

from functools import cached_property
from typing import Any

from .config import PAPER_BASE_URL, AlpacaPaperSettings, LiveConfigError


def _require_alpaca():
    try:
        import alpaca  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on optional extra
        raise RuntimeError(
            "alpaca-py is not installed. Install the live extra: pip install -e '.[live]'"
        ) from exc


class AlpacaPaperBroker:
    """Thin read/write wrapper around Alpaca's paper trading and data APIs."""

    def __init__(self, settings: AlpacaPaperSettings):
        if not settings.is_paper:
            raise LiveConfigError(
                f"Refusing to create a client for non-paper host {settings.base_url!r}."
            )
        if settings.base_url.rstrip("/") != PAPER_BASE_URL:
            raise LiveConfigError(
                f"Refusing to create a client for unexpected host {settings.base_url!r}."
            )
        self.settings = settings

    @cached_property
    def trading(self):
        """TradingClient bound to the paper host."""
        _require_alpaca()
        from alpaca.trading.client import TradingClient

        return TradingClient(
            self.settings.key_id,
            self.settings.secret_key,
            paper=True,
            url_override=self.settings.base_url,
        )

    @cached_property
    def data(self):
        """Historical market-data client (data host is selected by the SDK)."""
        _require_alpaca()
        from alpaca.data.historical import StockHistoricalDataClient

        return StockHistoricalDataClient(
            self.settings.key_id,
            self.settings.secret_key,
        )

    def get_account(self):
        return self.trading.get_account()

    def get_configurations(self):
        return self.trading.get_account_configurations()

    def get_positions(self) -> list[Any]:
        return list(self.trading.get_all_positions())

    def get_open_orders(self) -> list[Any]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        return list(
            self.trading.get_orders(
                GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500)
            )
        )

    def get_clock(self):
        return self.trading.get_clock()

    def get_assets(self) -> list[Any]:
        from alpaca.trading.enums import AssetClass, AssetStatus
        from alpaca.trading.requests import GetAssetsRequest

        return list(
            self.trading.get_all_assets(
                GetAssetsRequest(status=AssetStatus.ACTIVE, asset_class=AssetClass.US_EQUITY)
            )
        )

    def submit_market_order(self, symbol: str, qty: float, side: str, client_order_id: str):
        """Submit a paper market DAY order and return the Alpaca order object."""
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest

        side_value = side.strip().lower()
        if side_value not in ("buy", "sell"):
            raise ValueError(f"Invalid order side: {side!r}")
        if qty <= 0:
            raise ValueError(f"Order quantity must be positive, got {qty!r}")
        request = MarketOrderRequest(
            symbol=symbol,
            qty=float(qty),
            side=OrderSide.BUY if side_value == "buy" else OrderSide.SELL,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_order_id,
        )
        return self.trading.submit_order(request)

    def cancel_all_orders(self):
        return self.trading.cancel_orders()

    def get_order_by_id(self, order_id: str):
        return self.trading.get_order_by_id(order_id)
