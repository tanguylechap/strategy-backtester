"""Per-strategy risk monitoring."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from dataclasses import dataclass
from .limits import StrategyLimits
from ..config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)


@dataclass
class StrategyRiskBreach:
    """Risk breach at strategy level."""
    strategy_name: str
    metric: str
    value: float
    limit: float
    severity: str  # 'warning', 'critical'
    message: str


class StrategyRiskMonitor:
    """Monitors risk for individual strategies.

    Parameters
    ----------
    limits : StrategyLimits
        Risk limits for strategies.
    """

    def __init__(self, limits: Optional[StrategyLimits] = None):
        self.limits = limits or StrategyLimits()

    def check(self, strategy_name: str,
              returns: pd.Series, **kwargs) -> list:
        """Check strategy against risk limits.

        Parameters
        ----------
        strategy_name : str
            Name of the strategy.
        returns : pd.Series
            Strategy returns.

        Returns
        -------
        list of StrategyRiskBreach
        """
        # max_position_size/max_holding_period_days need position-level data (not enforced here)
        breaches = []

        if len(returns) == 0:
            return breaches

        cumulative = (1 + returns).cumprod()
        peak = cumulative.expanding().max()
        drawdown = (cumulative - peak) / peak
        max_dd = drawdown.min()

        if max_dd < self.limits.max_drawdown:
            breaches.append(StrategyRiskBreach(
                strategy_name=strategy_name,
                metric='max_drawdown',
                value=max_dd,
                limit=self.limits.max_drawdown,
                severity='critical',
                message=f"Strategy {strategy_name} drawdown {max_dd:.4f} exceeds limit {self.limits.max_drawdown}"
            ))

        vol = returns.std() * np.sqrt(TRADING_DAYS)
        if vol > self.limits.max_volatility:
            breaches.append(StrategyRiskBreach(
                strategy_name=strategy_name,
                metric='volatility',
                value=vol,
                limit=self.limits.max_volatility,
                severity='warning',
                message=f"Strategy {strategy_name} volatility {vol:.4f} exceeds limit {self.limits.max_volatility}"
            ))

        if len(returns) >= 20:
            clean = returns.dropna()
            if len(clean) >= 20:
                var_95 = np.percentile(clean, 5)
                if var_95 < self.limits.max_var_95:
                    breaches.append(StrategyRiskBreach(
                        strategy_name=strategy_name,
                        metric='var_95',
                        value=var_95,
                        limit=self.limits.max_var_95,
                        severity='warning',
                        message=f"Strategy {strategy_name} VaR95 {var_95:.4f} exceeds limit {self.limits.max_var_95}"
                    ))

        return breaches

    def get_metrics(self, returns: pd.Series) -> Dict[str, float]:
        """Get risk metrics for a strategy."""
        if len(returns) == 0:
            return {}

        clean = returns.dropna()

        cumulative = (1 + returns).cumprod()
        peak = cumulative.expanding().max()
        drawdown = (cumulative - peak) / peak

        var_95 = np.percentile(clean, 5) if len(clean) >= 20 else np.nan
        std = clean.std() if len(clean) > 1 else np.nan
        mean = clean.mean() if len(clean) > 0 else np.nan
        sharpe = (mean / std * np.sqrt(TRADING_DAYS)) if std and std > 0 else np.nan

        return {
            'max_drawdown': drawdown.min(),
            'volatility': std * np.sqrt(TRADING_DAYS) if std and std > 0 else np.nan,
            'var_95': var_95,
            'sharpe': sharpe,
            'total_return': cumulative.iloc[-1] - 1 if len(cumulative) > 0 else 0,
        }
