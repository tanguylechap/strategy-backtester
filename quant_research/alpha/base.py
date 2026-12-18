"""Shared building blocks for alpha generators (Phase 3a).

Verbatim-hoisted helpers previously duplicated between
``ml_generator.MLAlphaGenerator`` and
``ranking_generator.RankingAlphaGenerator``. No behavior change:
each helper reproduces the original code path exactly; the two
generators keep their own hyperparameter tables, targets, scorers,
and weighting formulas.
"""
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Mapping, Sequence, Tuple

from .. import config

logger = logging.getLogger(__name__)

# Conditionally import XGBoost, LightGBM - use local variables, config flags are read-only
try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import lightgbm as lgb
except ImportError:
    lgb = None


# ------------------------------------------------------------------
def build_param_grid(tune_params: Mapping) -> Dict[str, List[int]]:
    """Build an sklearn ``ParameterGrid`` dict from ``tune_params``.

    Hoisted from ``MLAlphaGenerator.tune_hyperparameters`` and
    ``RankingAlphaGenerator._tune_hyperparameters`` (identical bodies).
    Returns ``{}`` when no tunable keys are present.
    """
    param_grid: Dict[str, List[int]] = {}
    if 'n_estimators' in tune_params:
        param_grid['n_estimators'] = [int(x) for x in tune_params['n_estimators']]
    if 'max_depth' in tune_params:
        param_grid['max_depth'] = [int(x) for x in tune_params['max_depth']]
    return param_grid


def iter_param_grid(tune_params: Mapping):
    """Yield parameter combos, or nothing when the grid is empty."""
    param_grid = build_param_grid(tune_params)
    if not param_grid:
        return
    yield from ParameterGrid(param_grid)


# ------------------------------------------------------------------
def purged_train_val_bounds(n_rows: int, validation_pct: float,
                            min_val_rows: int, purge_size: int) -> Tuple[int, int, bool]:
    """Compute purged train/val index bounds for ensemble validation.

    Hoisted from ``MLAlphaGenerator._train_ensemble`` (``min_val_rows=50``)
    and ``RankingAlphaGenerator._train_ensemble_ranking``
    (``min_val_rows=100``). The purge gap is never clamped into a
    contiguous split: when the gap leaves no room, ``use_val`` is False
    and callers fall back to equal weights.

    Returns ``(train_end, val_start, use_val)``.
    """
    val_size = max(int(n_rows * validation_pct), min_val_rows)
    if val_size >= n_rows:
        val_size = n_rows // 2
    # Shrink the validation slice (never fall back to a contiguous split,
    # which would leak labels across the train/val boundary) until the
    # purge gap leaves room for a real training set.
    val_size = min(val_size, max(0, n_rows - purge_size - 4))
    val_start = n_rows - val_size
    train_end = val_start - purge_size
    use_val = train_end >= 4 and val_size >= 4
    return train_end, val_start, use_val


def purged_train_val_masks(index, validation_pct: float,
                           min_val_rows: int, purge_size: int):
    """Date-grouped purged train/validation row masks.

    For MultiIndex (date, ticker) data the split is performed on unique
    dates and then expanded to rows, so purge_size is measured in trading
    dates (not individual ticker rows). Returns boolean numpy masks.
    """
    if isinstance(index, pd.MultiIndex) and 'date' in index.names:
        dates = index.get_level_values('date').unique().sort_values()
        n_dates = len(dates)
        ticker_level = 'ticker' if 'ticker' in index.names else None
        n_tickers = (max(1, index.get_level_values(ticker_level).nunique())
                     if ticker_level else 1)
        min_val_dates = max(4, int(np.ceil(min_val_rows / n_tickers)))
        train_end, val_start, use_val = purged_train_val_bounds(
            n_dates, validation_pct, min_val_dates, int(purge_size))
        if not use_val:
            return (np.zeros(len(index), dtype=bool),
                    np.zeros(len(index), dtype=bool), False)
        train_dates = set(dates[:train_end])
        val_dates = set(dates[val_start:])
        dvals = index.get_level_values('date')
        return (np.asarray(dvals.isin(train_dates)),
                np.asarray(dvals.isin(val_dates)), True)
    n_rows = len(index)
    train_end, val_start, use_val = purged_train_val_bounds(
        n_rows, validation_pct, min_val_rows, int(purge_size))
    train_mask = np.zeros(n_rows, dtype=bool)
    val_mask = np.zeros(n_rows, dtype=bool)
    if use_val:
        train_mask[:train_end] = True
        val_mask[val_start:] = True
    return train_mask, val_mask, use_val


# ------------------------------------------------------------------
def build_single_model(model_type: str, n_estimators: int, max_depth: int):
    """Build one unfitted regressor (MLAlphaGenerator's exact spec).

    Hoisted from ``MLAlphaGenerator._build_single_model`` verbatim,
    including ``n_jobs=-1`` on the XGBoost branch. Ranking keeps its
    own inline single-model path (no ``n_jobs``) untouched.
    """
    if model_type == 'xgb' and config.XGB_AVAILABLE:
        return xgb.XGBRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=0.01, subsample=0.8, colsample_bytree=0.8,
            random_state=42, n_jobs=-1, verbosity=0)
    elif model_type == 'lgb' and config.LGB_AVAILABLE:
        return lgb.LGBMRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            learning_rate=0.01, subsample=0.8, feature_fraction=0.8,
            random_state=42, n_jobs=-1, verbose=-1)
    elif model_type == 'rf' and config.SKLEARN_AVAILABLE:
        return RandomForestRegressor(
            n_estimators=n_estimators, max_depth=max_depth,
            random_state=42, n_jobs=-1)
    else:
        raise ValueError(f"Model type {model_type} not available")


# ------------------------------------------------------------------
def _as_pair(value):
    """Broadcast a single columns/index spec to both splits, or unpack a pair."""
    if isinstance(value, tuple):
        return value
    return value, value


def fit_scale_pair(X_train, X_test, columns=None, index=None):
    """Fit ``StandardScaler`` on train, transform both splits.

    Covers the three call-site variants exactly:
    - columns given, index None  -> DataFrames with default RangeIndex
      (``MLAlphaGenerator.walk_forward_fit_predict``; train and test may
      use different widths, pass a ``(train_columns, test_columns)`` pair);
    - columns None               -> bare ndarrays
      (``RankingAlphaGenerator.walk_forward_fit_predict``);
    - columns + index given      -> DataFrames preserving each split's index
      (``MLAlphaGenerator._walk_forward_cross_sectional``).
    """
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    if columns is None:
        return Xtr, Xte
    train_columns, test_columns = _as_pair(columns)
    train_index, test_index = _as_pair(index)
    return (pd.DataFrame(Xtr, columns=train_columns, index=train_index),
            pd.DataFrame(Xte, columns=test_columns, index=test_index))


# ------------------------------------------------------------------
def average_ensemble(test_preds: Mapping[str, np.ndarray],
                     names: Sequence[str],
                     weights: Mapping[str, float]) -> np.ndarray:
    """Weight-average per-model test predictions.

    Hoisted from both ``_train_ensemble*`` tails
    (``np.average(pred_array, axis=0, weights=weight_array)``).
    """
    pred_array = np.array([test_preds[n] for n in names])
    weight_array = np.array([weights[n] for n in names])
    return np.average(pred_array, axis=0, weights=weight_array)
