"""NAV Calculator for fund-level NAV computation."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class NAVResult:
    """NAV calculation result."""
    nav_curve: pd.Series
    initial_nav: float
    final_nav: float
    total_return: float
    daily_returns: pd.Series


class NAVCalculator:
    """Calculates NAV curves from strategy returns.

    Parameters
    ----------
    initial_nav : float
        Initial NAV value.
    """

    def __init__(self, initial_nav: float = 1.0):
        self.initial_nav = initial_nav

    def calculate(self, strategy_returns: Dict[str, pd.Series],
                  strategy_weights: Optional[Dict[str, float]] = None) -> NAVResult:
        """Calculate NAV curve from strategy returns.

        Parameters
        ----------
        strategy_returns : dict
            Mapping of strategy name to returns series.
        strategy_weights : dict, optional
            Mapping of strategy name to weight. If None, equal weights.

        Returns
        -------
        NAVResult
        """
        if not strategy_returns:
            return NAVResult(
                nav_curve=pd.Series([self.initial_nav]),
                initial_nav=self.initial_nav,
                final_nav=self.initial_nav,
                total_return=0.0,
                daily_returns=pd.Series([0.0])
            )

        if strategy_weights is None:
            n = len(strategy_returns)
            strategy_weights = {name: 1.0 / n for name in strategy_returns}

        returns_df = pd.DataFrame(strategy_returns).fillna(0)
        weights_series = pd.Series(strategy_weights)
        aligned_weights = weights_series.reindex(returns_df.columns, fill_value=0)

        portfolio_returns = (returns_df * aligned_weights).sum(axis=1)
        nav_curve = self.initial_nav * (1 + portfolio_returns).cumprod()

        return NAVResult(
            nav_curve=nav_curve,
            initial_nav=self.initial_nav,
            final_nav=nav_curve.iloc[-1] if len(nav_curve) > 0 else self.initial_nav,
            total_return=(nav_curve.iloc[-1] / self.initial_nav - 1) if len(nav_curve) > 0 else 0.0,
            daily_returns=portfolio_returns
        )

    def calculate_from_equity_curves(self, equity_curves: Dict[str, pd.Series],
                                     strategy_weights: Optional[Dict[str, float]] = None) -> NAVResult:
        """Calculate NAV from equity curves.

        Parameters
        ----------
        equity_curves : dict
            Mapping of strategy name to equity curve series.
        strategy_weights : dict, optional
            Mapping of strategy name to weight.

        Returns
        -------
        NAVResult
        """
        strategy_returns = {}
        for name, equity in equity_curves.items():
            if len(equity) > 0:
                strategy_returns[name] = equity.pct_change().fillna(0)

        return self.calculate(strategy_returns, strategy_weights)
