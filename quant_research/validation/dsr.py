"""Deflated Sharpe Ratio (DSR) — Bailey & López de Prado probability."""
import logging
import math
import numpy as np
from dataclasses import dataclass
from typing import Dict

from ..config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)


@dataclass
class DSRResult:
    dsr: float
    dsr_pvalue: float
    n_trials: int
    sharpe_ratio: float
    passes: bool


class DSRAnalyzer:
    """Probability that the observed Sharpe exceeds the selection-adjusted null.

    ``dsr`` is a probability in ``[0, 1]``: the probability of observing a
    Sharpe ratio at least as large under a zero-skill null after accounting
    for non-normal returns and ``n_trials`` multiple tests.  ``passes`` uses
    ``dsr_threshold`` (default 0.95).
    """

    def __init__(self, config: Dict):
        self.threshold = float(config.get('dsr_threshold', 0.95))

    def compute_dsr(
        self,
        sharpe: float,
        n_obs: int,
        n_trials: int,
        skewness: float = 0.0,
        kurtosis: float = 0.0,
    ) -> DSRResult:
        """Compute the Deflated Sharpe Ratio probability.

        Parameters
        ----------
        sharpe : annualized Sharpe ratio.
        n_obs : number of return observations.
        n_trials : number of strategy/parameter trials searched.
        skewness : return skewness (0 for normal).
        kurtosis : excess kurtosis (0 for normal; pandas ``.kurtosis()``).
        """
        if n_obs <= 1 or not np.isfinite(sharpe):
            return DSRResult(dsr=0.0, dsr_pvalue=1.0, n_trials=n_trials,
                             sharpe_ratio=sharpe, passes=False)

        try:
            from scipy.stats import norm as _norm
        except ImportError:
            return DSRResult(dsr=0.0, dsr_pvalue=1.0, n_trials=n_trials,
                             sharpe_ratio=sharpe, passes=False)

        td = float(TRADING_DAYS)
        sr = float(sharpe) / math.sqrt(td)

        gamma = float(skewness) if np.isfinite(skewness) else 0.0
        kappa = float(kurtosis) if np.isfinite(kurtosis) else 0.0

        # Variance of the Sharpe estimator under the null (adjusted for
        # skewness and excess kurtosis).
        denom_sq = 1.0 - gamma * sr + (kappa + 2.0) / 4.0 * sr ** 2
        if denom_sq <= 0:
            denom_sq = 1e-8
        sr_sigma = math.sqrt(denom_sq / max(n_obs - 1, 1))

        n = max(int(n_trials), 1)
        if n <= 1:
            sr0 = 0.0
        else:
            euler_gamma = 0.5772156649015329
            z1 = float(_norm.ppf(1.0 - 1.0 / n))
            z2 = float(_norm.ppf(1.0 - 1.0 / (n * math.e)))
            sr0 = sr_sigma * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

        z = (sr - sr0) * math.sqrt(n_obs - 1) / math.sqrt(denom_sq)
        if not np.isfinite(z):
            return DSRResult(dsr=0.0, dsr_pvalue=1.0, n_trials=n_trials,
                             sharpe_ratio=sharpe, passes=False)
        dsr = float(_norm.cdf(z))
        dsr = min(1.0, max(0.0, dsr))
        pvalue = 1.0 - dsr
        passes = dsr > self.threshold

        return DSRResult(
            dsr=dsr,
            dsr_pvalue=pvalue,
            n_trials=n_trials,
            sharpe_ratio=sharpe,
            passes=passes,
        )
