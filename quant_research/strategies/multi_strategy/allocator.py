"""Capital allocation strategies for multi-strategy portfolios."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional
from dataclasses import dataclass
from ...config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)


@dataclass
class AllocationResult:
    """Result of capital allocation."""
    weights: Dict[str, float]
    method: str
    metadata: Dict = None


class CapitalAllocator:
    """Capital allocation across multiple strategies.

    Methods
    -------
    equal_weight : Equal weight allocation.
    risk_parity : Risk parity allocation based on volatility.
    kelly_criterion : Kelly criterion allocation based on Sharpe.
    inverse_volatility : Inverse volatility weighting.
    custom : Custom weight allocation.
    """

    def allocate(self, strategy_results: Dict[str, Dict],
                 total_capital: float, method: str = 'equal_weight',
                 **kwargs) -> AllocationResult:
        """Allocate capital across strategies.

        Parameters
        ----------
        strategy_results : dict
            Mapping of strategy name to result dict (must contain 'returns').
        total_capital : float
            Total capital to allocate.
        method : str
            Allocation method name.
        **kwargs
            Additional parameters for the allocation method.

        Returns
        -------
        AllocationResult
        """
        if method == 'equal_weight':
            return self._equal_weight(strategy_results, total_capital)
        elif method == 'risk_parity':
            return self._risk_parity(strategy_results, total_capital, **kwargs)
        elif method == 'kelly_criterion':
            return self._kelly_criterion(strategy_results, total_capital, **kwargs)
        elif method == 'inverse_volatility':
            return self._inverse_volatility(strategy_results, total_capital, **kwargs)
        raise ValueError(
            f"Unknown allocation method: {method!r}. "
            "Choose equal_weight, risk_parity, kelly_criterion, "
            "or inverse_volatility.")

    def _equal_weight(self, strategy_results: Dict[str, Dict],
                      total_capital: float) -> AllocationResult:
        """Equal weight allocation."""
        n = len(strategy_results)
        if n == 0:
            return AllocationResult(weights={}, method='equal_weight')

        weight = 1.0 / n
        weights = {name: weight for name in strategy_results}
        return AllocationResult(weights=weights, method='equal_weight')

    def _risk_parity(self, strategy_results: Dict[str, Dict],
                     total_capital: float, target_vol: Optional[float] = None,
                     **kwargs) -> AllocationResult:
        """Risk parity allocation based on inverse volatility.

        Parameters
        ----------
        target_vol : float or None
            If ``None`` the weights are inverse-volatility weights normalised
            to sum 1 (pure risk parity). If a positive target is given, the
            risk-parity weights are scaled so the resulting portfolio has
            approximately that annualised volatility — weights then sum to
            ``target_vol / portfolio_vol`` (<= 1), i.e. they are actual
            exposures and the remainder is cash.
        """
        vols = {}
        for name, result in strategy_results.items():
            returns = result.get('returns', pd.Series())
            if isinstance(returns, pd.Series) and len(returns) > 1:
                vol = returns.std() * np.sqrt(TRADING_DAYS)
                vols[name] = max(float(vol), 1e-6) if np.isfinite(vol) else 0.15
            else:
                vols[name] = 0.15

        total_inv_vol = sum(1.0 / v for v in vols.values())
        weights = {name: (1.0 / vol) / total_inv_vol for name, vol in vols.items()}

        if target_vol is not None and target_vol > 0:
            current_vol = self._portfolio_vol(strategy_results, weights)
            if current_vol > 0:
                scale = target_vol / current_vol
                weights = {k: v * scale for k, v in weights.items()}
        else:
            # Pure inverse-volatility allocation: normalise to sum 1.
            total_w = sum(weights.values())
            if total_w > 0:
                weights = {k: v / total_w for k, v in weights.items()}

        return AllocationResult(weights=weights, method='risk_parity',
                                metadata={'target_vol': target_vol})

    def _kelly_criterion(self, strategy_results: Dict[str, Dict],
                         total_capital: float, kelly_fraction: float = 0.5,
                         **kwargs) -> AllocationResult:
        """Kelly criterion allocation based on Sharpe ratios.

        Weights are Sharpe-proportional (sum 1) and then scaled by
        ``kelly_fraction``, so the total exposure equals ``kelly_fraction``
        (e.g. half-Kelly -> 50% invested, 50% cash).
        """
        sharpes = {}
        for name, result in strategy_results.items():
            returns = result.get('returns', pd.Series())
            if isinstance(returns, pd.Series) and len(returns) > 1:
                sharpe = returns.mean() / returns.std() * np.sqrt(TRADING_DAYS) if returns.std() > 0 else 0
                sharpes[name] = max(sharpe, 0)
            else:
                sharpes[name] = 0

        total_sharpe = sum(sharpes.values())
        if total_sharpe == 0:
            weights = {name: 1.0 / len(strategy_results)
                       for name in strategy_results}
        else:
            weights = {name: s / total_sharpe for name, s in sharpes.items()}

        # Scale total exposure by the fraction AFTER normalisation so the
        # fraction is not cancelled by renormalisation.
        kelly_fraction = float(kelly_fraction)
        weights = {k: v * kelly_fraction for k, v in weights.items()}

        return AllocationResult(weights=weights, method='kelly_criterion',
                                metadata={'kelly_fraction': kelly_fraction})

    def _inverse_volatility(self, strategy_results: Dict[str, Dict],
                            total_capital: float, **kwargs) -> AllocationResult:
        """Inverse volatility weighting."""
        return self._risk_parity(strategy_results, total_capital, target_vol=None)

    def _portfolio_vol(self, strategy_results: Dict[str, Dict],
                       weights: Dict[str, float]) -> float:
        """Calculate portfolio volatility."""
        series = {}
        for name, result in strategy_results.items():
            returns = result.get('returns', pd.Series())
            if isinstance(returns, pd.Series) and len(returns) > 0:
                series[name] = returns * weights.get(name, 0)
        if not series:
            return 0.15
        aligned = pd.concat(series, axis=1)
        portfolio_returns = aligned.sum(axis=1, min_count=1)
        vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS)
        return float(vol) if np.isfinite(vol) else 0.15
