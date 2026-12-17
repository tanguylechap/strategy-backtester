"""Book-level risk aggregation."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass
from .limits import BookLimits
from .strategy_risk import StrategyRiskBreach
from ..config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)


@dataclass
class BookRiskBreach:
    """Risk breach at book level."""
    book_name: str
    metric: str
    value: float
    limit: float
    severity: str
    message: str


@dataclass
class BookRisk:
    """Aggregated risk metrics for a book."""
    book_name: str
    total_exposure: float
    net_exposure: float
    max_drawdown: float
    volatility: float
    var_95: float
    concentration: Dict[str, float]
    breaches: List[BookRiskBreach]


class BookRiskAggregator:
    """Aggregates risk across strategies in a book.

    Parameters
    ----------
    limits : BookLimits
        Risk limits for books.
    """

    def __init__(self, limits: Optional[BookLimits] = None):
        self.limits = limits or BookLimits()

    def aggregate(self, book_name: str,
                  strategy_returns: Dict[str, pd.Series],
                  strategy_weights: Dict[str, float]) -> BookRisk:
        """Aggregate risk across strategies in a book.

        Parameters
        ----------
        book_name : str
            Name of the book.
        strategy_returns : dict
            Mapping of strategy name to returns series.
        strategy_weights : dict
            Mapping of strategy name to weight.

        Returns
        -------
        BookRisk
        """
        # max_correlation is declared in BookLimits but not enforced here (correlation design pending)
        breaches = []

        if not strategy_returns:
            return BookRisk(
                book_name=book_name,
                total_exposure=0, net_exposure=0,
                max_drawdown=0, volatility=0, var_95=0,
                concentration={}, breaches=[]
            )

        returns_df = pd.DataFrame(strategy_returns).fillna(0)
        weights_series = pd.Series(strategy_weights)

        aligned_weights = weights_series.reindex(returns_df.columns, fill_value=0)
        portfolio_returns = (returns_df * aligned_weights).sum(axis=1)

        total_exposure = abs(aligned_weights).sum()
        net_exposure = aligned_weights.sum()

        if total_exposure > self.limits.max_leverage:
            breaches.append(BookRiskBreach(
                book_name=book_name,
                metric='total_exposure',
                value=total_exposure,
                limit=self.limits.max_leverage,
                severity='warning',
                message=f"Book {book_name} total exposure {total_exposure:.4f} exceeds leverage limit {self.limits.max_leverage}"
            ))

        cumulative = (1 + portfolio_returns).cumprod()
        peak = cumulative.expanding().max()
        drawdown = (cumulative - peak) / peak
        max_dd = drawdown.min()

        if max_dd < self.limits.max_drawdown:
            breaches.append(BookRiskBreach(
                book_name=book_name,
                metric='max_drawdown',
                value=max_dd,
                limit=self.limits.max_drawdown,
                severity='critical',
                message=f"Book {book_name} drawdown {max_dd:.4f} exceeds limit"
            ))

        vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS)
        if vol > self.limits.max_volatility:
            breaches.append(BookRiskBreach(
                book_name=book_name,
                metric='volatility',
                value=vol,
                limit=self.limits.max_volatility,
                severity='warning',
                message=f"Book {book_name} volatility {vol:.4f} exceeds limit"
            ))

        concentration = (aligned_weights.abs() / total_exposure).to_dict() if total_exposure > 0 else {}
        for name, conc in concentration.items():
            if conc > self.limits.max_concentration:
                breaches.append(BookRiskBreach(
                    book_name=book_name,
                    metric='concentration',
                    value=conc,
                    limit=self.limits.max_concentration,
                    severity='warning',
                    message=f"Book {book_name} strategy {name} concentration {conc:.4f} exceeds {self.limits.max_concentration}"
                ))

        var_95 = np.percentile(portfolio_returns, 5) if len(portfolio_returns) >= 20 else 0
        if len(portfolio_returns) >= 20 and var_95 < self.limits.max_var_95:
            breaches.append(BookRiskBreach(
                book_name=book_name,
                metric='var_95',
                value=var_95,
                limit=self.limits.max_var_95,
                severity='warning',
                message=f"Book {book_name} VaR95 {var_95:.4f} exceeds limit {self.limits.max_var_95}"
            ))

        return BookRisk(
            book_name=book_name,
            total_exposure=total_exposure,
            net_exposure=net_exposure,
            max_drawdown=max_dd,
            volatility=vol,
            var_95=var_95,
            concentration=concentration,
            breaches=breaches
        )
