"""Fund Reporting - generates summaries and reports."""
import logging
import pandas as pd
import numpy as np
from typing import Dict, Optional, Any
from dataclasses import dataclass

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

        if len(fund_returns) == 0:
            return {}

        cumulative = (1 + fund_returns).cumprod()
        total_return = cumulative.iloc[-1] - 1

        annual_return = (1 + total_return) ** (self.trading_days / len(fund_returns)) - 1
        annual_vol = fund_returns.std() * np.sqrt(self.trading_days)
        sharpe = (annual_return - self.risk_free_rate) / annual_vol if annual_vol > 0 else 0

        peak = cumulative.expanding().max()
        drawdown = (cumulative - peak) / peak
        max_drawdown = drawdown.min()

        calmar = annual_return / abs(max_drawdown) if max_drawdown != 0 else (np.inf if annual_return > 0 else 0)

        rf_daily = (1 + self.risk_free_rate) ** (1 / self.trading_days) - 1
        excess_returns = fund_returns - rf_daily
        downside_sq = np.where(excess_returns < 0, excess_returns, 0.0) ** 2
        sortino_vol = np.sqrt(np.mean(downside_sq)) * np.sqrt(self.trading_days)
        sortino = (annual_return - self.risk_free_rate) / sortino_vol if sortino_vol > 0 else 0

        var_95 = np.percentile(fund_returns, 5)
        var_99 = np.percentile(fund_returns, 1)

        positive_days = (fund_returns > 0).sum()
        win_rate = positive_days / len(fund_returns)

        return {
            'total_return': total_return,
            'annual_return': annual_return,
            'annual_volatility': annual_vol,
            'sharpe_ratio': sharpe,
            'sortino_ratio': sortino,
            'calmar_ratio': calmar,
            'max_drawdown': max_drawdown,
            'var_95': var_95,
            'var_99': var_99,
            'win_rate': win_rate,
            'trading_days': len(fund_returns),
            'positive_days': positive_days,
            'negative_days': len(fund_returns) - positive_days,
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
