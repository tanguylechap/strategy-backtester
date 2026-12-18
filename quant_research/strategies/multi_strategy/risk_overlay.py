"""Risk overlay for multi-strategy portfolios."""
import logging
import numpy as np
import pandas as pd
from typing import Dict
from dataclasses import dataclass
from ...config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)


@dataclass
class OverlayResult:
    """Result of risk overlay adjustment."""
    adjusted_weights: Dict[str, float]
    original_weights: Dict[str, float]
    adjustments: Dict[str, float]
    metadata: Dict = None


class RiskOverlay:
    """Risk overlay for correlation, volatility targeting, and drawdown reduction.

    Parameters
    ----------
    vol_target : float
        Target portfolio volatility.
    max_correlation : float
        Maximum allowed correlation between strategies.
    drawdown_reduce_threshold : float
        Drawdown threshold to start reducing exposure.
    drawdown_reduce_factor : float
        Fraction of exposure reduced per threshold-width of drawdown.
    correlation_penalty : float
        Penalty factor for high correlation.
    """

    def __init__(self, vol_target: float = 0.15,
                 max_correlation: float = 0.7,
                 drawdown_reduce_threshold: float = -0.10,
                 drawdown_reduce_factor: float = 0.5,
                 correlation_penalty: float = 0.3):
        self.vol_target = vol_target
        self.max_correlation = max_correlation
        self.drawdown_reduce_threshold = drawdown_reduce_threshold
        self.drawdown_reduce_factor = drawdown_reduce_factor
        self.correlation_penalty = correlation_penalty

    def apply(self, portfolio_returns: pd.Series,
              current_weights: Dict[str, float],
              strategy_returns: Dict[str, pd.Series],
              **kwargs) -> OverlayResult:
        """Apply risk overlay adjustments.

        Parameters
        ----------
        portfolio_returns : pd.Series
            Historical portfolio returns.
        current_weights : dict
            Current strategy weights.
        strategy_returns : dict
            Mapping of strategy name to returns series.

        Returns
        -------
        OverlayResult
        """
        vol_target = kwargs.get('vol_target', self.vol_target)
        max_correlation = kwargs.get('max_correlation', self.max_correlation)
        drawdown_reduce_threshold = kwargs.get(
            'drawdown_reduce_threshold', self.drawdown_reduce_threshold)
        drawdown_reduce_factor = kwargs.get(
            'drawdown_reduce_factor', self.drawdown_reduce_factor)
        correlation_penalty = kwargs.get('correlation_penalty', self.correlation_penalty)

        adjusted = current_weights.copy()
        adjustments = {name: 0.0 for name in current_weights}
        exposure_modified = False

        if len(portfolio_returns) > 20:
            current_vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS)
            if current_vol > vol_target * 1.2:
                exposure_modified = True
                vol_scale = vol_target / current_vol
                for name in adjusted:
                    adjustment = (vol_scale - 1.0) * adjusted[name]
                    adjusted[name] *= vol_scale
                    adjustments[name] = adjustment

        if len(portfolio_returns) > 0:
            cumulative = (1 + portfolio_returns).cumprod()
            peak = cumulative.expanding().max()
            drawdown = (cumulative - peak) / peak
            current_dd = drawdown.iloc[-1]

            if current_dd < drawdown_reduce_threshold:
                exposure_modified = True
                width = abs(drawdown_reduce_threshold) or 0.1
                severity = (drawdown_reduce_threshold - current_dd) / width
                dd_factor = 1.0 - drawdown_reduce_factor * severity
                dd_factor = max(0.2, min(1.0, dd_factor))
                for name in adjusted:
                    adjustment = (dd_factor - 1.0) * adjusted[name]
                    adjusted[name] *= dd_factor
                    adjustments[name] += adjustment

        if len(strategy_returns) > 1:
            returns_df = pd.DataFrame(strategy_returns).dropna()
            if len(returns_df) > 20:
                corr_matrix = returns_df.corr()
                names = list(current_weights.keys())
                high_corr_penalty = {}
                for i, n1 in enumerate(names):
                    penalty = 0.0
                    for j, n2 in enumerate(names):
                        if i != j and n1 in corr_matrix.index and n2 in corr_matrix.columns:
                            corr = corr_matrix.loc[n1, n2]
                            if abs(corr) > max_correlation:
                                penalty += (abs(corr) - max_correlation) * correlation_penalty
                    high_corr_penalty[n1] = min(penalty, 0.5)

                for name, penalty in high_corr_penalty.items():
                    if penalty > 0:
                        adjustment = -penalty * adjusted[name]
                        adjusted[name] *= (1 - penalty)
                        adjustments[name] += adjustment

        # Only renormalise when no exposure-modifying control fired: uniform
        # vol-target/drawdown scaling would otherwise be cancelled back to
        # sum 1 (dead controls). The correlation penalty redistributes
        # between strategies and keeps the normalisation.
        if not exposure_modified:
            total_w = sum(adjusted.values())
            if total_w > 0:
                adjusted = {k: v / total_w for k, v in adjusted.items()}

        return OverlayResult(
            adjusted_weights=adjusted,
            original_weights=current_weights,
            adjustments=adjustments,
            metadata={'vol_target': vol_target}
        )
