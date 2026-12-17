"""Probability of Backtest Overfitting (PBO)"""
import logging
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PBOResult:
    pbo: float
    pbo_ci: Tuple[float, float]
    best_params_idx: int
    best_params_in_sample: float
    best_params_oos_mean: float
    best_params_oos_median: float
    rank_correlation: float
    passes: bool


class PBOAnalyzer:
    """Probability of Backtest Overfitting (PBO) computation.
    
    PBO = proportion of CPCV paths where best in-sample params 
    underperform median out-of-sample performance.
    """

    def __init__(self, config: Dict):
        self.threshold = config.get('pbo_threshold', 0.95)
        self.bootstrap_samples = config.get('bootstrap_samples', 10000)
        self.seed = config.get('seed', 42)

    def compute_pbo(
        self,
        cpcv_paths: List[Dict],
        in_sample_metrics: np.ndarray,  # Shape: (n_param_combos, n_paths)
    ) -> PBOResult:
        """
        Compute PBO from CPCV results using Lopez de Prado definition.

        PBO = proportion of paths where the best in-sample param combo
        ranks in the bottom half of all combos by OOS performance.

        Args:
            cpcv_paths: List of CPCV path results with in-sample and OOS metrics
            in_sample_metrics: Array of shape (n_param_combos, n_paths) with in-sample metrics

        Returns:
            PBOResult with PBO value and diagnostics
        """
        n_combos, n_paths = in_sample_metrics.shape

        if n_combos < 2:
            logger.warning("PBO requires at least 2 param combos (got %d). Returning 0.5 (undefined).", n_combos)
            return PBOResult(
                pbo=0.5, pbo_ci=(0.5, 0.5), best_params_idx=-1,
                best_params_in_sample=0.0, best_params_oos_mean=0.0,
                best_params_oos_median=0.0, rank_correlation=0.0, passes=False
            )

        # Build OOS metrics matrix from cpcv_paths
        oos_matrix = np.full((n_combos, n_paths), np.nan)
        for path_idx, path in enumerate(cpcv_paths):
            path_oos = path.get('metrics', {}).get('oos_metrics', {})
            if isinstance(path_oos, dict):
                for combo_idx, val in path_oos.items():
                    if isinstance(combo_idx, int) and combo_idx < n_combos:
                        oos_matrix[combo_idx, path_idx] = val
            elif isinstance(path_oos, np.ndarray) and len(path_oos) >= n_combos:
                oos_matrix[:, path_idx] = path_oos[:n_combos]

        valid_paths = ~np.isnan(oos_matrix).any(axis=0)
        if not valid_paths.any():
            logger.warning("No valid OOS metrics available for PBO computation")
            return PBOResult(
                pbo=1.0, pbo_ci=(1.0, 1.0), best_params_idx=-1,
                best_params_in_sample=0.0, best_params_oos_mean=0.0,
                best_params_oos_median=0.0, rank_correlation=0.0, passes=False
            )

        is_valid = in_sample_metrics[:, valid_paths]
        oos_valid = oos_matrix[:, valid_paths]
        n_valid = is_valid.shape[1]

        # For each valid path, find best in-sample param combo
        best_per_path = np.argmax(is_valid, axis=0)  # (n_valid,)

        # Rank all combos by OOS per path (0 = worst, n_combos-1 = best)
        oos_ranks = np.argsort(np.argsort(oos_valid, axis=0), axis=0)

        # Get OOS rank of the best IS combo on each path
        best_ranks = oos_ranks[best_per_path, np.arange(n_valid)]

        # PBO = proportion where best IS combo's OOS rank is in bottom half
        pbo = float(np.mean(best_ranks < n_combos // 2))

        # Bootstrap confidence interval
        pbo_samples = []
        rng = np.random.default_rng(self.seed)
        for _ in range(self.bootstrap_samples):
            sample = rng.choice(n_valid, n_valid, replace=True)
            sample_ranks = oos_ranks[:, sample]
            sample_best = np.argmax(is_valid[:, sample], axis=0)
            sample_best_ranks = sample_ranks[sample_best, np.arange(n_valid)]
            pbo_samples.append(float(np.mean(sample_best_ranks < n_combos // 2)))

        ci_low = float(np.percentile(pbo_samples, 2.5))
        ci_high = float(np.percentile(pbo_samples, 97.5))

        # Best params overall (by average in-sample across all valid paths)
        best_overall = int(np.argmax(np.nanmean(is_valid, axis=1)))
        best_in_sample = float(np.nanmean(is_valid[best_overall, :]))
        best_oos = oos_valid[best_overall, :]
        best_oos_mean = float(np.nanmean(best_oos))
        best_oos_median = float(np.nanmedian(best_oos))

        # Rank correlation between IS and OOS across paths for each combo
        rank_correlations = []
        for path_idx in range(n_valid):
            is_r = np.argsort(np.argsort(is_valid[:, path_idx]))
            oos_r = np.argsort(np.argsort(oos_valid[:, path_idx]))
            if len(is_r) > 1:
                from scipy.stats import spearmanr
                corr, _ = spearmanr(is_r, oos_r)
                if np.isfinite(corr):
                    rank_correlations.append(float(corr))

        rank_correlation = float(np.mean(rank_correlations)) if rank_correlations else 0.0

        passes = pbo < self.threshold

        return PBOResult(
            pbo=pbo,
            pbo_ci=(ci_low, ci_high),
            best_params_idx=best_overall,
            best_params_in_sample=best_in_sample,
            best_params_oos_mean=best_oos_mean,
            best_params_oos_median=best_oos_median,
            rank_correlation=rank_correlation,
            passes=passes
        )
