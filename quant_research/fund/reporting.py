"""Fund Reporting - generates summaries and reports."""
import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional, Any
from dataclasses import dataclass
from ..analytics.engine import AnalyticsEngine

logger = logging.getLogger(__name__)


@dataclass
class ReportPeriod:
    """Period for reporting."""
    start_date: Optional[pd.Timestamp] = None
    end_date: Optional[pd.Timestamp] = None
    period_name: str = 'full'


class FundReporter:
    """Generates fund performance reports.

    Parameters
    ----------
    risk_free_rate : float
        Annual risk-free rate.
    trading_days : int
        Trading days per year.
    """

    def __init__(self, risk_free_rate: float = 0.0, trading_days: int = 252):
        self.risk_free_rate = risk_free_rate
        self.trading_days = trading_days

    def generate_summary(self, fund_returns: pd.Series,
                         period: Optional[ReportPeriod] = None) -> Dict[str, Any]:
        """Generate performance summary.

        Parameters
        ----------
        fund_returns : pd.Series
            Fund daily returns.
        period : ReportPeriod, optional
            Period to report on.

        Returns
        -------
        dict
        """
        if period and period.start_date:
            fund_returns = fund_returns[fund_returns.index >= period.start_date]
        if period and period.end_date:
            fund_returns = fund_returns[fund_returns.index <= period.end_date]

        fund_returns = fund_returns.dropna()
        if len(fund_returns) == 0:
            return {}

        equity = (1 + fund_returns).cumprod()
        metrics = AnalyticsEngine.calculate_metrics(
            fund_returns, equity,
            risk_free_rate=self.risk_free_rate,
            annualization_factor=self.trading_days,
        )
        if not metrics:
            return {}
        return {
            'total_return': metrics.get('total_return', 0.0),
            'annual_return': metrics.get('cagr', 0.0),
            'annual_volatility': metrics.get('annual_volatility', 0.0),
            'sharpe_ratio': metrics.get('sharpe_ratio', 0.0),
            'sortino_ratio': metrics.get('sortino_ratio', 0.0),
            'calmar_ratio': metrics.get('calmar_ratio', 0.0),
            'max_drawdown': metrics.get('max_drawdown', 0.0),
            'var_95': metrics.get('var_95', 0.0),
            'var_99': metrics.get('var_99', 0.0),
            'win_rate': metrics.get('win_rate', 0.0),
            'trading_days': metrics.get('total_days', len(fund_returns)),
            'positive_days': metrics.get('positive_days', 0),
            'negative_days': metrics.get('negative_days', 0),
        }

    def generate_monthly_returns(self, fund_returns: pd.Series) -> pd.DataFrame:
        """Generate monthly return table.

        Months are labelled by calendar month number, not by position in the
        table, so a table starting in March labels its first column "Mar".
        """
        if len(fund_returns) == 0:
            return pd.DataFrame()

        monthly = fund_returns.resample('ME').apply(lambda x: (1 + x).prod() - 1)
        monthly_df = monthly.to_frame('return')
        monthly_df['year'] = monthly_df.index.year
        monthly_df['month'] = monthly_df.index.month

        pivot = monthly_df.pivot_table(values='return', index='year', columns='month')
        pivot.columns = pivot.columns.map(
            {m: ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][m - 1]
             for m in range(1, 13)})

        return pivot

    def generate_drawdown_analysis(self, fund_returns: pd.Series) -> Dict[str, Any]:
        """Generate drawdown analysis."""
        if len(fund_returns) == 0:
            return {}

        cumulative = (1 + fund_returns).cumprod()
        peak = cumulative.expanding().max()
        drawdown = (cumulative - peak) / peak

        max_dd = drawdown.min()
        max_dd_date = drawdown.idxmin()

        recovery_date = None
        # Recovery: first date after the max-drawdown trough on which the
        # cumulative series reaches the peak that preceded the drawdown.
        peak_date = cumulative.loc[:max_dd_date].idxmax()
        peak_val = cumulative[peak_date]
        after_trough = cumulative[cumulative.index > max_dd_date]
        recovered = after_trough[after_trough >= peak_val]
        if len(recovered) > 0:
            recovery_date = recovered.index[0]

        return {
            'max_drawdown': max_dd,
            'max_drawdown_date': max_dd_date,
            'recovery_date': recovery_date,
            'current_drawdown': drawdown.iloc[-1] if len(drawdown) > 0 else 0,
        }
