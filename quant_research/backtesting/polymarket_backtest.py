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
    strategy_params: Dict[str, Any] = field(default_factory=dict)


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
                 annualization_factor: Optional[float] = None):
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
            stored = dict(result)
            stored['input_data'] = df.copy()
            market_results[mid] = stored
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

        # ── Combine returns with causal vol-target sizing ──────────
        returns_pivot = self._build_returns_pivot(market_results)
        ann = (self.annualization_factor
               if self.annualization_factor is not None
               else self._infer_annualization(returns_pivot.index))
        scaled, weights_by_date = self._causal_scaled_returns(returns_pivot, ann)
        portfolio_returns = scaled.sum(axis=1, min_count=1).dropna()
        portfolio_equity = capital * (1 + portfolio_returns).cumprod()
        weights = (weights_by_date.iloc[-1] if len(weights_by_date) > 0
                   else pd.Series(dtype=float))

        # ── Aggregate trades ────────────────────────────────────────
        trades_agg = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()

        # ── Portfolio metrics ───────────────────────────────────────
        metrics = self._compute_portfolio_metrics(
            portfolio_returns, portfolio_equity, spot_returns,
            annualization_factor=ann,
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
            strategy_params=dict(params),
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
        return pd.DataFrame(series)

    @staticmethod
    def _infer_annualization(index) -> float:
        try:
            idx = pd.Series(pd.to_datetime(index)).sort_values()
            diffs = idx.diff().dropna().dt.total_seconds()
            med = float(diffs.median()) if len(diffs) else 0.0
        except Exception:
            med = 0.0
        if med <= 0:
            return 252.0
        if 20 * 3600 <= med <= 2 * 86400:
            return 252.0
        return 365.25 * 86400.0 / med

    def _causal_scaled_returns(self, returns_pivot: pd.DataFrame,
                               annualization_factor: float):
        if returns_pivot.empty or returns_pivot.shape[1] == 0:
            return returns_pivot.copy(), pd.DataFrame(index=returns_pivot.index)
        lookback, min_periods = 252, 20
        ann = float(annualization_factor)
        vols = (returns_pivot.rolling(lookback, min_periods=min_periods).std()
                .shift(1) * np.sqrt(ann))
        inv = 1.0 / vols.replace(0.0, np.nan)
        w = inv.div(inv.sum(axis=1), axis=0).fillna(0.0)
        empty_rows = w.sum(axis=1) <= 0
        if empty_rows.any():
            w.loc[empty_rows, :] = 1.0 / returns_pivot.shape[1]
        weighted = returns_pivot.mul(w, axis=1)
        port = weighted.sum(axis=1, min_count=1)
        port_vol = (port.rolling(lookback, min_periods=min_periods).std()
                    .shift(1) * np.sqrt(ann))
        scale = pd.Series(1.0, index=returns_pivot.index, dtype=float)
        valid = port_vol.notna() & (port_vol > 0)
        scale.loc[valid] = (self.kelly_fraction * self.vol_target
                            / port_vol.loc[valid]).clip(0.0, 3.0)
        return weighted.mul(scale, axis=0), w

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
        """Apply risk-parity weights once and scale the portfolio to target vol."""
        scaled = returns_pivot.mul(weights.reindex(returns_pivot.columns).fillna(0.0), axis=1)
        port = scaled.sum(axis=1, min_count=1)
        port_vol = float(port.std() * np.sqrt(self.annualization_factor))
        if port_vol > 0 and np.isfinite(port_vol):
            scale = self.kelly_fraction * self.vol_target / port_vol
            scaled = scaled * scale
        return scaled

    def _compute_portfolio_metrics(self, returns: pd.Series,
                                   equity: pd.Series,
                                   spot: Optional[pd.Series] = None,
                                   annualization_factor: Optional[float] = None) -> Dict[str, Any]:
        """Standard analytics on the portfolio return series."""
        ann = (annualization_factor if annualization_factor is not None
               else self.annualization_factor or 252.0)
        return AnalyticsEngine.calculate_metrics(
            returns=returns,
            equity_curve=equity,
            benchmark_returns=spot,
            risk_free_rate=0.0,
            annualization_factor=ann,
        )
