"""Order, Fill, and Position dataclasses for execution simulation."""
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional
import uuid


class OrderSide(Enum):
    """Order side."""
    BUY = "buy"
    SELL = "sell"


class OrderType(Enum):
    """Order type."""
    MARKET = "market"
    LIMIT = "limit"


@dataclass
class Order:
    """Represents a trading order."""
    symbol: str
    side: OrderSide
    quantity: float
    order_type: OrderType = OrderType.MARKET
    limit_price: Optional[float] = None
    timestamp: Optional[datetime] = None
    order_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __post_init__(self):
        if self.timestamp is None:
            self.timestamp = datetime.now()
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("Limit orders require a limit_price")


@dataclass
class Fill:
    """Represents an executed fill."""
    order_id: str
    symbol: str
    side: OrderSide
    price: float
    quantity: float
    timestamp: datetime
    commission: float = 0.0
    spread_cost: float = 0.0
    impact_cost: float = 0.0
    slippage_cost: float = 0.0


@dataclass
class Position:
    """Represents a current position."""
    symbol: str
    quantity: float = 0.0
    avg_price: float = 0.0
    market_value: float = 0.0
    unrealized_pnl: float = 0.0

    def update_market_value(self, current_price: float) -> None:
        """Update market value and unrealized P&L."""
        self.market_value = self.quantity * current_price
        self.unrealized_pnl = self.quantity * (current_price - self.avg_price)
