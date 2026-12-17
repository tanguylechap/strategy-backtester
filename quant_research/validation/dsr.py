"""DeFlated Sharpe Ratio (DSR)"""
import logging
import numpy as np
from typing import Dict, Any, Optional
from dataclasses import dataclass
from ..config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)


class DSRAnalyzer:
    """DeFlated Sharpe Ratio with proper trial counting."""

    def __init__(self, config: Dict):
        self.threshold = config.get('dsr_threshold', -3.0)

    def compute_dsr(
        self,
        sharpe: float,
        n_obs: int,
        n_trials: int,
        skewness: float = 0.0,
        kurtosis: float = 0.0,
    ) -> 'DSRResult':
        """Compute Deflated Sharpe Ratio.
        
        Accounts for:
        - Multiple testing (n_trials)
        - Non-normal returns (skewness, kurtosis)
        - Sample size (n_obs)
        """
        if n_obs <= 1:
            return DSRResult(dsr=0.0, dsr_pvalue=1.0, n_trials=n_trials,
                           sharpe_ratio=sharpe, passes=False)
        
        try:
            from scipy.stats import norm as _norm
        except ImportError:
            return DSRResult(dsr=0.0, dsr_pvalue=1.0, n_trials=n_trials,
                           sharpe_ratio=sharpe, passes=False)

        sr = sharpe / np.sqrt(TRADING_DAYS)

        gamma = skewness if np.isfinite(skewness) else 0.0
        kappa = kurtosis if np.isfinite(kurtosis) else 0.0

        z = _norm.ppf(1 - 0.05 / max(n_trials, 1))

        denom_sq = 1 - gamma * sr + (kappa + 2) / 4.0 * sr ** 2
        if denom_sq <= 0:
            denom_sq = 1e-8

        if kappa != 0 or gamma != 0:
            z_cf = (z
                    + (gamma / 6.0) * (z ** 2 - 1)
                    + (kappa / 24.0) * (z ** 3 - 3.0 * z)
                    - (gamma ** 2 / 36.0) * (2.0 * z ** 3 - 5.0 * z))
            dsr = (sr * np.sqrt(n_obs - 1) - z_cf) / np.sqrt(denom_sq)
        else:
            dsr = (sr * np.sqrt(n_obs - 1) - z) / np.sqrt(1 + 0.5 * sr ** 2)

        dsr = 0.0 if not np.isfinite(dsr) else float(dsr)
        passes = dsr > self.threshold
        
        # Compute p-value
        pvalue = 1 - _norm.cdf(dsr) if dsr > 0 else 1.0
        
        return DSRResult(
            dsr=dsr,
            dsr_pvalue=pvalue,
            n_trials=n_trials,
            sharpe_ratio=sharpe,
            passes=passes
        )


@dataclass
class DSRResult:
    dsr: float
    dsr_pvalue: float
    n_trials: int
    sharpe_ratio: float
    passes: bool
