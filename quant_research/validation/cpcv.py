"""Combinatorial Purged Cross-Validation (CPCV)"""
import logging
from dataclasses import dataclass
import numpy as np
import pandas as pd
from itertools import combinations
from typing import List, Tuple, Dict, Callable
from ..config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)


class CPCVValidator:
    """Combinatorial Purged Cross-Validation for strategy validation."""

    def __init__(self, config: Dict):
        self.n_splits = config.get('n_splits', 10)
        self.n_folds = config.get('n_folds', 5)
        self.purge_days = config.get('purge_days', 10)
        self.embargo_days = config.get('embargo_days', 5)
        self.min_train_days = config.get('min_train_days', TRADING_DAYS)
        self.min_test_days = config.get('min_test_days', 21)

    def generate_paths(self, dates: pd.DatetimeIndex) -> List[Tuple[pd.DatetimeIndex, pd.DatetimeIndex]]:
        """Generate all CPCV (train_dates, test_dates) path combinations.

        Purge and embargo are applied at each individual fold boundary where a
        training fold directly precedes a test fold in time, preventing
        data leakage from the overlapping purge/embargo zones.
        """
        n_dates = len(dates)
        paths = []

        # Pre-compute fold date ranges using numpy for even distribution
        fold_ranges = []
        split_indices = np.array_split(np.arange(n_dates), self.n_splits)
        for indices in split_indices:
            fold_ranges.append(dates[indices])

        for test_fold_indices in combinations(range(self.n_splits), self.n_folds):
            test_set = set(test_fold_indices)

            raw_train_parts = []
            raw_test_parts = []

            guard = self.purge_days + self.embargo_days
            for i in range(self.n_splits):
                fold = fold_ranges[i]
                if i in test_set:
                    raw_test_parts.append(fold)
                else:
                    if guard > 0:
                        if i < self.n_splits - 1 and (i + 1) in test_set:
                            fold = fold[:max(0, len(fold) - guard)]
                        if i > 0 and (i - 1) in test_set:
                            fold = fold[guard:]
                    if len(fold) > 0:
                        raw_train_parts.append(fold)

            if raw_train_parts and raw_test_parts:
                train_combined = raw_train_parts[0]
                for d in raw_train_parts[1:]:
                    train_combined = train_combined.union(d)
                test_combined = raw_test_parts[0]
                for d in raw_test_parts[1:]:
                    test_combined = test_combined.union(d)

                if len(train_combined) >= self.min_train_days and len(test_combined) >= self.min_test_days:
                    paths.append((train_combined, test_combined))

        logger.info(f"Generated {len(paths)} CPCV paths from {self.n_splits} choose {self.n_folds}")
        return paths

    def validate(
        self,
        strategy_fn: Callable,
        data: pd.DataFrame,
        params: Dict,
        metric: str = 'sharpe_ratio'
    ) -> 'CPCVResult':
        """Run strategy on all CPCV paths, return aggregated results."""
        paths = self.generate_paths(data.index)
        path_results = []

        for i, (train_dates, test_dates) in enumerate(paths):
            train_data = data.loc[train_dates]
            test_data = data.loc[test_dates]

            if train_data.empty or test_data.empty:
                continue

            # Run strategy on train (for fitting) and test (for OOS evaluation)
            # Strategy function should accept train_data, test_data, params
            try:
                result = strategy_fn(train_data, test_data, params)
                if not result:
                    continue
                metrics = result.get('metrics', result)
                metric_val = metrics.get(metric, result.get(metric))
                if metric_val is not None:
                    path_results.append({
                        'path': i,
                        'train_start': train_dates[0],
                        'train_end': train_dates[-1],
                        'test_start': test_dates[0],
                        'test_end': test_dates[-1],
                        'train_size': len(train_dates),
                        'test_size': len(test_dates),
                        'metric': metric_val,
                        'metrics': result
                    })
            except Exception as e:
                logger.warning(f"CPCV path {i} failed: {e}")
                continue

        if not path_results:
            raise ValueError("All CPCV paths failed")

        metric_values = np.array([r['metric'] for r in path_results])

        return CPCVResult(
            paths=path_results,
            metric_values=metric_values,
            metric_name=metric
        )


@dataclass
class CPCVResult:
    paths: List[Dict]
    metric_values: np.ndarray
    metric_name: str

    @property
    def oos_sharpe_mean(self) -> float:
        return float(np.mean(self.metric_values))

    @property
    def oos_sharpe_std(self) -> float:
        return float(np.std(self.metric_values))

    @property
    def oos_sharpe_median(self) -> float:
        return float(np.median(self.metric_values))

    @property
    def oos_sharpe_p5(self) -> float:
        return float(np.percentile(self.metric_values, 5))

    @property
    def oos_sharpe_p95(self) -> float:
        return float(np.percentile(self.metric_values, 95))

    def to_dict(self) -> Dict:
        return {
            'metric': self.metric_name,
            'paths': len(self.paths),
            'mean': self.oos_sharpe_mean,
            'std': self.oos_sharpe_std,
            'median': self.oos_sharpe_median,
            'p5': self.oos_sharpe_p5,
            'p95': self.oos_sharpe_p95,
            'path_details': self.paths
        }