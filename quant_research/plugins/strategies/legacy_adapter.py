from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd

from quant_research.core.plugin_base import StrategyPlugin
from quant_research.core.registry import register
from quant_research.core.schema_types import ParamDef
from quant_research.core.signals import StrategyResult
from quant_research.strategies.engine import StrategyEngine
from quant_research.strategies.registry import StrategyType


# ──────────────────────────────────────────────────────────────────
#  Single-ticker adapter base
# ──────────────────────────────────────────────────────────────────

class _SingleTickerAdapter(StrategyPlugin):
    """Base for single-ticker legacy strategies."""

    internal_name: str = ""
    strategy_type: Optional[StrategyType] = None
    params_schema: List[ParamDef] = []
    data_requirements: Any = None

    def run(self, data: Dict[str, pd.DataFrame],
            capital: float = 1_000_000.0,
            **params) -> StrategyResult:
        if isinstance(data, dict):
            if len(data) == 1:
                df = next(iter(data.values()))
            else:
                first = next(iter(data.values()))
                idx_name = first.index.name if first.index.name else "date"
                df = pd.concat(data.values(), keys=data.keys(), names=["Ticker", idx_name])
                df = df.reset_index(level="Ticker")
        elif isinstance(data, pd.DataFrame):
            df = data
        else:
            return StrategyResult()

        strategy_name = self.strategy_type.display
        result = StrategyEngine.run_strategy(strategy_name, df, capital, **params)
        if not result:
            return StrategyResult()
        return StrategyResult.from_legacy(result)


class _MultiTickerAdapter(StrategyPlugin):
    """Base for multi-ticker legacy strategies."""

    internal_name: str = ""
    strategy_type: Optional[StrategyType] = None
    params_schema: List[ParamDef] = []
    data_requirements: Any = None

    def run(self, data: Dict[str, pd.DataFrame],
            capital: float = 1_000_000.0,
            **params) -> StrategyResult:
        strategy_name = self.strategy_type.display
        result = StrategyEngine.run_strategy(strategy_name, data, capital, **params)
        if not result:
            return StrategyResult()
        return StrategyResult.from_legacy(result)


# ──────────────────────────────────────────────────────────────────
#  1. Buy & Hold
# ──────────────────────────────────────────────────────────────────

@register
class BuyHoldAdapter(_SingleTickerAdapter):
    name: str = "Buy & Hold"
    internal_name: str = "buy_hold"
    description: str = "Simple buy-and-hold the asset over the full period."
    tags: List[str] = ["long-only", "benchmark"]
    output_signal_type: str = "binary"
    strategy_type = StrategyType.BUY_HOLD

    params_schema: List[ParamDef] = [
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005, description="Fractional cost per trade"),
    ]


# ──────────────────────────────────────────────────────────────────
#  2. Moving Average Crossover
# ──────────────────────────────────────────────────────────────────

@register
class MACrossoverAdapter(_SingleTickerAdapter):
    name: str = "Moving Average Crossover"
    internal_name: str = "ma_crossover"
    description: str = "Generates signals when a short MA crosses above/below a long MA."
    tags: List[str] = ["trend-following", "long-short"]
    output_signal_type: str = "binary"
    strategy_type = StrategyType.MA_CROSSOVER

    params_schema: List[ParamDef] = [
        ParamDef(name="short_ma", label="Short MA window", dtype=int,
                 default=20, min=2, max=250, step=1),
        ParamDef(name="long_ma", label="Long MA window", dtype=int,
                 default=50, min=5, max=500, step=1),
        ParamDef(name="allow_short", label="Allow short selling", dtype=bool, default=True),
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  3. RSI Strategy
# ──────────────────────────────────────────────────────────────────

@register
class RSIAdapter(_SingleTickerAdapter):
    name: str = "RSI Strategy"
    internal_name: str = "rsi_strategy"
    description: str = "Mean-reversion strategy using RSI overbought/oversold thresholds."
    tags: List[str] = ["mean-reversion", "momentum"]
    output_signal_type: str = "binary"
    strategy_type = StrategyType.RSI

    params_schema: List[ParamDef] = [
        ParamDef(name="rsi_period", label="RSI period", dtype=int,
                 default=14, min=2, max=100, step=1),
        ParamDef(name="oversold", label="Oversold threshold", dtype=int,
                 default=30, min=5, max=49, step=1),
        ParamDef(name="overbought", label="Overbought threshold", dtype=int,
                 default=70, min=51, max=95, step=1),
        ParamDef(name="allow_short", label="Allow short selling", dtype=bool, default=True),
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  4. Mean Reversion (BB)
# ──────────────────────────────────────────────────────────────────

@register
class MeanReversionAdapter(_SingleTickerAdapter):
    name: str = "Mean Reversion (BB)"
    internal_name: str = "mean_reversion"
    description: str = "Mean-reversion strategy using Bollinger Bands."
    tags: List[str] = ["mean-reversion", "volatility"]
    output_signal_type: str = "binary"
    strategy_type = StrategyType.MEAN_REVERSION

    params_schema: List[ParamDef] = [
        ParamDef(name="bb_period", label="BB period", dtype=int,
                 default=20, min=5, max=100, step=1),
        ParamDef(name="bb_std", label="BB std dev", dtype=float,
                 default=2.0, min=0.5, max=5.0, step=0.1),
        ParamDef(name="bb_lower_thresh", label="BB lower threshold",
                 dtype=float, default=0.2, min=0.05, max=0.5, step=0.05),
        ParamDef(name="bb_upper_thresh", label="BB upper threshold",
                 dtype=float, default=0.8, min=0.5, max=1.0, step=0.05),
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  5. Momentum Strategy
# ──────────────────────────────────────────────────────────────────

@register
class MomentumAdapter(_SingleTickerAdapter):
    name: str = "Momentum"
    internal_name: str = "momentum"
    description: str = "Trend-following strategy that goes long when momentum exceeds a threshold."
    tags: List[str] = ["trend-following", "momentum"]
    output_signal_type: str = "binary"
    strategy_type = StrategyType.MOMENTUM

    params_schema: List[ParamDef] = [
        ParamDef(name="lookback", label="Momentum lookback (days)", dtype=int,
                 default=20, min=5, max=250, step=1),
        ParamDef(name="threshold", label="Momentum threshold", dtype=float,
                 default=0.05, min=0.001, max=0.5, step=0.005),
        ParamDef(name="allow_short", label="Allow short selling", dtype=bool, default=True),
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  6. MACD Crossover
# ──────────────────────────────────────────────────────────────────

@register
class MACDAdapter(_SingleTickerAdapter):
    name: str = "MACD Crossover"
    internal_name: str = "macd_crossover"
    description: str = "Generates signals on MACD line crossovers relative to the signal line."
    tags: List[str] = ["trend-following", "momentum"]
    output_signal_type: str = "binary"
    strategy_type = StrategyType.MACD_CROSSOVER

    params_schema: List[ParamDef] = [
        ParamDef(name="macd_fast", label="MACD fast period", dtype=int,
                 default=12, min=5, max=50, step=1),
        ParamDef(name="macd_slow", label="MACD slow period", dtype=int,
                 default=26, min=10, max=100, step=1),
        ParamDef(name="macd_signal", label="MACD signal period", dtype=int,
                 default=9, min=3, max=30, step=1),
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  7. Composite Alpha
# ──────────────────────────────────────────────────────────────────

@register
class CompositeAdapter(_SingleTickerAdapter):
    name: str = "Composite Alpha"
    internal_name: str = "composite"
    description: str = "Combines multiple alpha signals into a single composite signal."
    tags: List[str] = ["composite", "multi-factor"]
    output_signal_type: str = "continuous"
    strategy_type = StrategyType.COMPOSITE

    params_schema: List[ParamDef] = [
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  8. Long-Short Portfolio
# ──────────────────────────────────────────────────────────────────

@register
class LongShortAdapter(_MultiTickerAdapter):
    name: str = "Long-Short Portfolio"
    internal_name: str = "long_short"
    description: str = "Constructs a dollar-neutral long-short portfolio from alpha signals."
    tags: List[str] = ["long-short", "market-neutral", "multi-ticker"]
    output_signal_type: str = "weights"
    strategy_type = StrategyType.LONG_SHORT

    params_schema: List[ParamDef] = [
        ParamDef(name="rebalance_freq", label="Rebalance frequency", dtype=str,
                 default="W", options=["D", "W", "M", "Q", "Y"]),
        ParamDef(name="top_pct", label="Top / bottom quantile", dtype=float,
                 default=0.1, min=0.01, max=0.5, step=0.01),
        ParamDef(name="weighting", label="Position weighting", dtype=str,
                 default="equal", options=["equal", "rank", "vol_parity"]),
        ParamDef(name="stability_filter", label="Stability filter", dtype=bool, default=False),
        ParamDef(name="beta_neutral", label="Beta neutral", dtype=bool, default=False),
        ParamDef(name="ls_max_weight", label="Max position weight", dtype=float,
                 default=0.2, min=0.05, max=0.5, step=0.01),
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  9. ML Alpha
# ──────────────────────────────────────────────────────────────────

@register
class MLAlphaAdapter(_SingleTickerAdapter):
    name: str = "ML Alpha"
    internal_name: str = "ml_alpha"
    description: str = "Uses a machine learning model to generate trading signals from features."
    tags: List[str] = ["ml", "predictive", "multi-ticker"]
    output_signal_type: str = "continuous"
    strategy_type = StrategyType.ML_ALPHA

    params_schema: List[ParamDef] = [
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  10. Ranking Alpha
# ──────────────────────────────────────────────────────────────────

@register
class RankingAlphaAdapter(_SingleTickerAdapter):
    name: str = "Ranking Alpha"
    internal_name: str = "ranking_alpha"
    description: str = "Cross-sectional ranking strategy using pairwise or listwise ranking models."
    tags: List[str] = ["ml", "ranking", "cross-sectional", "multi-ticker"]
    output_signal_type: str = "continuous"
    strategy_type = StrategyType.RANKING_ALPHA

    params_schema: List[ParamDef] = [
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]


# ──────────────────────────────────────────────────────────────────
#  11. Hull Suite
# ──────────────────────────────────────────────────────────────────

@register
class HullSuiteAdapter(_SingleTickerAdapter):
    name: str = "Hull Suite"
    internal_name: str = "hull_suite"
    description: str = "Hull Moving Average strategy: long on green, short or flat on red."
    tags: List[str] = ["trend-following", "long-short", "moving-average"]
    output_signal_type: str = "binary"
    strategy_type = StrategyType.HULL_SUITE

    params_schema: List[ParamDef] = [
        ParamDef(name="mode", label="Hull variation", dtype=str,
                 default="hma", options=["hma", "ehma", "thma"]),
        ParamDef(name="length", label="Hull length", dtype=int,
                 default=55, min=2, max=500, step=1),
        ParamDef(name="length_multiplier", label="Length multiplier", dtype=float,
                 default=1.0, min=0.1, max=5.0, step=0.05),
        ParamDef(name="allow_short", label="Allow short selling", dtype=bool, default=True),
        ParamDef(name="cost_pct", label="Transaction cost (%)", dtype=float,
                 default=0.001, min=0.0, max=0.1, step=0.0005),
    ]
