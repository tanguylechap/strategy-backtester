"""Portfolio-level risk model – risk budgeting and vol targeting."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field

from ..config.constants import TRADING_DAYS
from .gates import (
    RiskGate, VaRGate, CVaRGate, ConcentrationGate,
    CorrelationGate, LeverageGate, DrawdownGate,
    VolatilityGate, RiskGateResult, RiskGatePipeline,
)

logger = logging.getLogger(__name__)


@dataclass
class RiskBudget:
    """Per-asset risk budget allocation."""
    ticker: str
    weight: float
    vol_contrib: float
    risk_pct: float


class PortfolioRiskModel:
    """Portfolio-level risk model with vol targeting and risk decomposition."""

    def __init__(self, config: Dict[str, Any]):
        self.vol_target = config.get('portfolio_vol_target', 0.15)
        self.max_leverage = config.get('max_leverage', 1.0)
        self.max_concentration = config.get('max_concentration', 0.25)
        self.max_correlation = config.get('max_correlation', 0.70)

        self._build_default_gates()

    def _build_default_gates(self):
        self.gates = RiskGatePipeline([
            VaRGate(confidence=0.05, threshold=-0.05),
            CVaRGate(confidence=0.05, threshold=-0.10),
            ConcentrationGate(max_weight=self.max_concentration),
            CorrelationGate(max_correlation=self.max_correlation),
            LeverageGate(max_leverage=self.max_leverage),
            DrawdownGate(max_drawdown=-0.25),
            VolatilityGate(max_vol=self.max_vol),
        ], fail_fast=False)

    @property
    def max_vol(self) -> float:
        return self.vol_target * 2.5

    def check_risk(self, returns: pd.Series,
                   weights: Optional[pd.DataFrame] = None,
                   returns_pivot: Optional[pd.DataFrame] = None,
                   **kwargs) -> List[RiskGateResult]:
        return self.gates.check_all(
            returns, weights=weights, returns_pivot=returns_pivot, **kwargs)

    def is_acceptable(self, returns: pd.Series,
                      weights: Optional[pd.DataFrame] = None,
                      returns_pivot: Optional[pd.DataFrame] = None,
                      **kwargs) -> Tuple[bool, List[RiskGateResult]]:
        results = self.check_risk(returns, weights, returns_pivot, **kwargs)
        return all(r.passed for r in results), results

    def scale_to_target_vol(self, returns: pd.Series,
                            target_vol: Optional[float] = None,
                            window: int = 21) -> pd.Series:
        target = self.vol_target if target_vol is None else target_vol
        realized_vol = returns.rolling(window, min_periods=10).std().shift(1) * np.sqrt(TRADING_DAYS)
        realized_vol = realized_vol.replace(0, np.nan).ffill().fillna(target)
        scalar = (target / realized_vol).clip(0.1, 3.0)
        return returns * scalar

    def risk_parity_weights(self, returns_pivot: pd.DataFrame,
                            lookback: int = TRADING_DAYS) -> pd.Series:
        """Compute risk parity weights (inverse vol weighting)."""
        vols = returns_pivot.iloc[-lookback:].std() * np.sqrt(TRADING_DAYS)
        vols = vols.replace(0, np.nan)
        fallback = vols.median()
        if pd.isna(fallback):
            fallback = 1.0
        vols = vols.fillna(fallback)
        inv_vol = 1.0 / vols
        weights = inv_vol / inv_vol.sum()
        return weights

    def risk_decomposition(self, returns_pivot: pd.DataFrame,
                           weights: pd.Series) -> List[RiskBudget]:
        """Decompose portfolio risk into per-asset contributions."""
        cov = returns_pivot.cov() * TRADING_DAYS
        aligned_w = weights.reindex(cov.index).fillna(0)
        port_var = float(aligned_w.values @ cov.values @ aligned_w.values)
        if port_var <= 0:
            return []

        # Align weights to the covariance index so mrc/rc are consistent
        # with port_var (weights outside cov.index contribute 0).
        mrc = cov.values @ aligned_w.values
        rc = aligned_w.values * mrc
        rc_pct = rc / port_var

        budgets = []
        for i, ticker in enumerate(cov.index):
            budgets.append(RiskBudget(
                ticker=ticker,
                weight=float(aligned_w.iloc[i]),
                vol_contrib=float(rc[i]),
                risk_pct=float(rc_pct[i]),
            ))
        return budgets

    def compute_var(self, returns: pd.Series,
                    confidence: float = 0.05) -> float:
        return float(np.percentile(returns.dropna(), confidence * 100))

    def compute_cvar(self, returns: pd.Series,
                     confidence: float = 0.05) -> float:
        ret = returns.dropna()
        var = np.percentile(ret, confidence * 100)
        tail = ret[ret < var]
        return float(tail.mean()) if len(tail) > 0 else float(var)
