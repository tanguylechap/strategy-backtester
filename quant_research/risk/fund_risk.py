"""Fund-level risk management."""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from dataclasses import dataclass
from .limits import FundLimits
from ..config.constants import TRADING_DAYS


@dataclass
class FundRiskBreach:
    """Risk breach at fund level."""
    metric: str
    value: float
    limit: float
    severity: str
    message: str


@dataclass
class FundRisk:
    """Fund-level risk metrics."""
    total_exposure: float
    net_exposure: float
    long_exposure: float
    short_exposure: float
    gross_exposure: float
    max_drawdown: float
    volatility: float
    var_95: float
    leverage: float
    breaches: List[FundRiskBreach]


class FundRiskManager:
    """Fund-level risk limit enforcement.

    Parameters
    ----------
    limits : FundLimits
        Fund-level risk limits.
    """

    def __init__(self, limits: Optional[FundLimits] = None):
        self.limits = limits or FundLimits()

    def check(self, book_returns: Dict[str, pd.Series],
              book_weights: Dict[str, float],
              benchmark_returns: Optional[pd.Series] = None) -> FundRisk:
        """Check fund-level risk limits.

        Exposure semantics: long_exposure is the sum of positive weights,
        short_exposure is the (positive) magnitude of negative weights,
        gross_exposure == total_exposure == leverage (long + short), and
        net_exposure is the signed sum of weights. In this weights-only
        model leverage equals gross exposure (no position-level data).

        Parameters
        ----------
        book_returns : dict
            Mapping of book name to returns series.
        book_weights : dict
            Mapping of book name to weight.
        benchmark_returns : pd.Series, optional
            Benchmark returns for correlation check.

        Returns
        -------
        FundRisk
        """
        # min_liquidity_ratio is declared in FundLimits but cannot be enforced from returns/weights alone (needs position-level data)
        breaches = []

        if not book_returns:
            return FundRisk(
                total_exposure=0, net_exposure=0,
                long_exposure=0, short_exposure=0, gross_exposure=0,
                max_drawdown=0, volatility=0, var_95=0,
                leverage=0, breaches=[]
            )

        returns_df = pd.DataFrame(book_returns).fillna(0)
        weights_series = pd.Series(book_weights)
        aligned_weights = weights_series.reindex(returns_df.columns, fill_value=0)

        long_exposure = aligned_weights.clip(lower=0).sum()
        short_exposure = -aligned_weights.clip(upper=0).sum()
        gross_exposure = long_exposure + short_exposure
        total_exposure = gross_exposure
        net_exposure = aligned_weights.sum()
        leverage = gross_exposure

        effective_limit = self.limits.max_leverage

        if total_exposure > effective_limit:
            breaches.append(FundRiskBreach(
                metric='total_exposure',
                value=total_exposure,
                limit=effective_limit,
                severity='critical',
                message=f"Fund gross exposure {total_exposure:.4f} exceeds limit {effective_limit}"
            ))

        if abs(net_exposure) > self.limits.max_net_exposure:
            breaches.append(FundRiskBreach(
                metric='net_exposure',
                value=net_exposure,
                limit=self.limits.max_net_exposure,
                severity='warning',
                message=f"Fund net exposure {net_exposure:.4f} exceeds limit {self.limits.max_net_exposure}"
            ))

        portfolio_returns = (returns_df * aligned_weights).sum(axis=1)

        cumulative = (1 + portfolio_returns).cumprod()
        peak = cumulative.expanding().max()
        drawdown = (cumulative - peak) / peak
        max_dd = drawdown.min()

        if max_dd < self.limits.max_drawdown:
            breaches.append(FundRiskBreach(
                metric='max_drawdown',
                value=max_dd,
                limit=self.limits.max_drawdown,
                severity='critical',
                message=f"Fund drawdown {max_dd:.4f} exceeds limit {self.limits.max_drawdown}"
            ))

        vol = portfolio_returns.std() * np.sqrt(TRADING_DAYS)
        if vol > self.limits.max_volatility:
            breaches.append(FundRiskBreach(
                metric='volatility',
                value=vol,
                limit=self.limits.max_volatility,
                severity='warning',
                message=f"Fund volatility {vol:.4f} exceeds limit {self.limits.max_volatility}"
            ))

        var_95 = np.percentile(portfolio_returns, 5) if len(portfolio_returns) >= 20 else 0
        if var_95 < self.limits.max_var_95:
            breaches.append(FundRiskBreach(
                metric='var_95',
                value=var_95,
                limit=self.limits.max_var_95,
                severity='warning',
                message=f"Fund VaR95 {var_95:.4f} exceeds limit {self.limits.max_var_95}"
            ))

        if benchmark_returns is not None:
            common = portfolio_returns.index.intersection(benchmark_returns.index)
            # Zero-filling the shorter series would inject phantom returns;
            # require a meaningful overlap before computing correlation.
            if len(common) >= 10:
                corr = portfolio_returns.loc[common].corr(
                    benchmark_returns.loc[common])
                if abs(corr) > self.limits.max_correlation_with_benchmark:
                    breaches.append(FundRiskBreach(
                        metric='correlation_with_benchmark',
                        value=corr,
                        limit=self.limits.max_correlation_with_benchmark,
                        severity='warning',
                        message=f"Fund correlation with benchmark {corr:.4f} exceeds limit"
                    ))

        return FundRisk(
            total_exposure=total_exposure,
            net_exposure=net_exposure,
            long_exposure=long_exposure,
            short_exposure=short_exposure,
            gross_exposure=gross_exposure,
            max_drawdown=max_dd,
            volatility=vol,
            var_95=var_95,
            leverage=leverage,
            breaches=breaches
        )
