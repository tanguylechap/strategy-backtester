"""Asset class definitions for multi-strategy hedge fund."""
from enum import Enum


class AssetClass(Enum):
    """Supported asset classes in the fund."""
    EQUITY = "equity"
    INDEX = "index"
    PREDICTION_MARKET = "prediction_market"
