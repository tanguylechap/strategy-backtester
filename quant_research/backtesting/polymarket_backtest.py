"""Polymarket-specific backtest runner.

Designed for event-driven prediction market strategies where
traditional time-series CPCV does not apply.  Uses regime-based
validation instead (see ``validation/polymarket_validator.py``).
"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

from ..strategies.engine import StrategyEngine
from ..strategies.polymarket_strategies import (
    PolymarketArbStrategy,
    PolymarketMeanRevStrategy,
)
from ..analytics.engine import AnalyticsEngine

logger = logging.getLogger(__name__)

# ── Default sizing parameters (half-Kelly × 15 % vol target) ───────
_DEFAULT_KELLY_FRAC = 0.5
_DEFAULT_VOL_TARGET = 0.15


@dataclass
class PolymarketBacktestResult:
    """Aggregated backtest result across multiple Polymarket markets."""
    strategy: str
    n_markets: int
    market_results: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    portfolio_returns: pd.Series = field(default_factory=pd.Series)
    portfolio_equity: pd.Series = field(default_factory=pd.Series)
    portfolio_metrics: Dict[str, Any] = field(default_factory=dict)
    allocation: pd.Series = field(default_factory=pd.Series)
    trades_aggregate: pd.DataFrame = field(default_factory=pd.DataFrame)


class PolymarketBacktest:
    """Backtest Polymarket strategies across multiple markets.

    Steps
    -----
    1. For each market, run the strategy on its price series.
    2. Scale each position by half-Kelly × vol-target sizing.
    3. Combine into a portfolio using equal risk contribution.
    4. Calculate full portfolio metrics.
    """

    def __init__(self, kelly_fraction: float = _DEFAULT_KELLY_FRAC,
                 vol_target: float = _DEFAULT_VOL_TARGET,
                 annualization_factor: float = 288.0 * 365.0):
        self.kelly_fraction = kelly_fraction
        self.vol_target = vol_target
        self.annualization_factor = annualization_factor
        self._strategy_map = {
            'polymarket_arb': PolymarketArbStrategy(),
            'polymarket_meanrev': PolymarketMeanRevStrategy(),
        }

    # ── Public API ──────────────────────────────────────────────────

    def run(self, strategy_name: str,
            market_data: Dict[str, pd.DataFrame],
            capital: float = 1_000_000,
            strategy_params: Optional[Dict[str, Any]] = None,
            spot_returns: Optional[pd.Series] = None) -> PolymarketBacktestResult:
        """Run a Polymarket strategy across multiple markets.

        Parameters
        ----------
        strategy_name : str
            Internal name ('polymarket_arb' or 'polymarket_meanrev').
        market_data : dict of market_id -> DataFrame
            Each DataFrame must contain a ``price`` column (or ``Adj Close``).
        capital : float
            Starting capital.
        strategy_params : dict, optional
            Overrides for strategy parameters.
        spot_returns : pd.Series, optional
            Underlying spot returns for regime classification.

        Returns
        -------
        PolymarketBacktestResult
        """
        params = strategy_params or {}

        strat = self._get_strategy(strategy_name)
        market_results: Dict[str, Dict[str, Any]] = {}
        all_trades: List[pd.DataFrame] = []

        for mid, df in market_data.items():
            if df.empty:
                logger.warning("  Skipping market %s — empty data", mid)
                continue
            result = strat.run(df.copy(), capital, **params)
            if not result or result['returns'].empty:
                logger.warning("  Market %s returned empty result", mid)
                continue
            market_results[mid] = result
            trades = result.get('trades')
            if trades is not None and not trades.empty:
                trades = trades.copy()
                trades['market_id'] = mid
                all_trades.append(trades)
            logger.info("  %s: ret=%.4f trades=%d",
                        mid, result['returns'].sum(), len(trades) if trades is not None else 0)

        if not market_results:
            logger.error("No markets produced valid results")
            return PolymarketBacktestResult(strategy=strategy_name, n_markets=0)

        # ── Combine returns with vol-target sizing ─────────────────
        returns_pivot = self._build_returns_pivot(market_results)
        weights = self._risk_parity_weights(returns_pivot)
        scaled = self._scale_returns(returns_pivot, weights)
        portfolio_returns = scaled.sum(axis=1).dropna()
        portfolio_equity = capital * (1 + portfolio_returns).cumprod()

        # ── Aggregate trades ────────────────────────────────────────
        trades_agg = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()

        # ── Portfolio metrics ───────────────────────────────────────
        metrics = self._compute_portfolio_metrics(
            portfolio_returns, portfolio_equity, spot_returns
        )

        return PolymarketBacktestResult(
            strategy=strategy_name,
            n_markets=len(market_results),
            market_results=market_results,
            portfolio_returns=portfolio_returns,
            portfolio_equity=portfolio_equity,
            portfolio_metrics=metrics,
            allocation=weights,
            trades_aggregate=trades_agg,
        )

    # ── Internal ────────────────────────────────────────────────────

    def _get_strategy(self, name: str):
        strat = self._strategy_map.get(name)
        if strat is not None:
            return strat
        # Fall back to engine registry
        return StrategyEngine.get_strategy_instance(
            StrategyEngine.STRATEGIES.get(name, name)
        )

    def _build_returns_pivot(self,
                             results: Dict[str, Dict]) -> pd.DataFrame:
        """Align all market returns into a single DataFrame (date x market)."""
        series = {}
        for mid, r in results.items():
            rets = r.get('returns')
            if rets is not None and len(rets) > 0:
                series[mid] = rets
        if not series:
            return pd.DataFrame()
        return pd.DataFrame(series).fillna(0)

    def _risk_parity_weights(self, returns_pivot: pd.DataFrame,
                             lookback: int = 252) -> pd.Series:
        """Equal risk contribution via inverse-vol weighting."""
        if returns_pivot.empty or returns_pivot.shape[1] == 0:
            return pd.Series(dtype=float)
        vols = returns_pivot.iloc[-lookback:].std() * np.sqrt(self.annualization_factor)
        vols = vols.replace(0, np.nan)
        median_vol = vols.median()
        if pd.isna(median_vol) or median_vol == 0:
            return pd.Series(1.0 / len(vols), index=vols.index)
        vols = vols.fillna(median_vol)
        inv_vol = 1.0 / vols
        return inv_vol / inv_vol.sum()

    def _scale_returns(self, returns_pivot: pd.DataFrame,
                       weights: pd.Series) -> pd.DataFrame:
        """Scale each market's returns by weight and vol-target."""
        scaled = returns_pivot.copy()
        for col in scaled.columns:
            if col in weights.index:
                w = weights[col]
                vol = float(returns_pivot[col].std() * np.sqrt(self.annualization_factor))
                if vol > 0:
                    scale = w * (self.vol_target / vol)
                    scaled[col] = returns_pivot[col] * scale
        return scaled

    def _compute_portfolio_metrics(self, returns: pd.Series,
                                   equity: pd.Series,
                                   spot: Optional[pd.Series] = None) -> Dict[str, Any]:
        """Standard analytics on the portfolio return series."""
        return AnalyticsEngine.calculate_metrics(
            returns=returns,
            equity_curve=equity,
            benchmark_returns=spot,
            risk_free_rate=0.0,
        )
