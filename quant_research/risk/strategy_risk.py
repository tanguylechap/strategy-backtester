"""Per-strategy risk monitoring."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional
from dataclasses import dataclass
from .limits import StrategyLimits
from .policy import RiskPolicy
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

    def __init__(self, limits: Optional[StrategyLimits] = None,
                 policy: Optional[RiskPolicy] = None):
        self.policy = RiskPolicy.from_any(
            policy if policy is not None else limits)
        self.limits = self.policy.limits.strategy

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
        breaches = []

        if len(returns) == 0:
            return breaches

        drawdown = self.policy.drawdown_series(returns)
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

        vol = self.policy.annualized_volatility(returns, TRADING_DAYS)
        if vol > self.limits.max_volatility:
            breaches.append(StrategyRiskBreach(
                strategy_name=strategy_name,
                metric='volatility',
                value=vol,
                limit=self.limits.max_volatility,
                severity='warning',
                message=f"Strategy {strategy_name} volatility {vol:.4f} exceeds limit {self.limits.max_volatility}"
            ))

        var_95 = self.policy.historical_var(returns, min_obs=20)
        if var_95 is None:
            breaches.append(StrategyRiskBreach(
                strategy_name=strategy_name,
                metric='insufficient_observations',
                value=float(len(returns.dropna())),
                limit=20.0,
                severity='warning',
                message=f"Strategy {strategy_name} VaR95 not computed: fewer than 20 observations",
            ))
        elif var_95 < self.limits.max_var_95:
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

        var_value = self.policy.historical_var(returns, min_obs=20)
        var_95 = var_value if var_value is not None else np.nan
        std = clean.std() if len(clean) > 1 else np.nan
        mean = clean.mean() if len(clean) > 0 else np.nan
        sharpe = (mean / std * np.sqrt(TRADING_DAYS)) if std and std > 0 else np.nan

        return {
            'max_drawdown': self.policy.max_drawdown(returns),
            'volatility': std * np.sqrt(TRADING_DAYS) if std and std > 0 else np.nan,
            'var_95': var_95,
            'sharpe': sharpe,
            'total_return': ((1 + returns).cumprod().iloc[-1] - 1
                             if len(returns) > 0 else 0),
        }
