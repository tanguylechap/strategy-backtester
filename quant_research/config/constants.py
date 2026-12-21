"""Shared numeric constants used throughout the codebase."""

# Number of trading days per year (equities)
TRADING_DAYS: int = 252

# Number of calendar days per year
CALENDAR_DAYS: int = 365

# Sector-diverse 20-stock default universe for the multi-ticker UI and the
# Live Paper Fund backtest helper.
DEFAULT_MULTI_UNIVERSE: tuple[str, ...] = (
    "AAPL", "MSFT", "NVDA", "GOOGL", "META", "AMZN", "TSLA",
    "PG", "KO", "COST", "JNJ", "UNH", "LLY", "JPM", "V",
    "CAT", "XOM", "LIN", "NEE", "PLD",
)
DEFAULT_MULTI_UNIVERSE_TEXT: str = ",".join(DEFAULT_MULTI_UNIVERSE)
SECTOR_UNIVERSE: dict[str, tuple[str, ...]] = {
    "Technology": ("AAPL", "MSFT", "NVDA"),
    "Communication Services": ("GOOGL", "META"),
    "Consumer Discretionary": ("AMZN", "TSLA"),
    "Consumer Staples": ("PG", "KO", "COST"),
    "Health Care": ("JNJ", "UNH", "LLY"),
    "Financials": ("JPM", "V"),
    "Industrials": ("CAT",),
    "Energy": ("XOM",),
    "Materials": ("LIN",),
    "Utilities": ("NEE",),
    "Real Estate": ("PLD",),
}
