"""Shared ensemble training utilities."""
import logging
import numpy as np
from typing import List, Tuple, Dict, Optional
from sklearn.base import clone

try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    import lightgbm as lgb
except ImportError:
    lgb = None

logger = logging.getLogger(__name__)


def fit_ensemble_models(
    models: List[Tuple[str, object]],
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_train_full: np.ndarray,
    y_train_full: np.ndarray,
    X_test: np.ndarray,
    sample_weight_full: Optional[np.ndarray] = None,
    sw_tr: Optional[np.ndarray] = None,
    sw_val: Optional[np.ndarray] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, float]]:
    """
    Fit all ensemble models with early stopping and full‑data refit.

    Returns
    -------
    val_preds : dict {name: validation predictions}
    test_preds : dict {name: test predictions}
    oob_scores : dict {name: oob score if available}
    """
    val_preds = {}
    test_preds = {}
    oob_scores = {}

    for name, m in models:
        m_clone = clone(m)
        model_type = type(m_clone).__name__

        fit_kwargs_val = {}
        if model_type == 'XGBRegressor':
            # XGB 2.0+: early_stopping_rounds must be in constructor, not .fit()
            m_clone.set_params(early_stopping_rounds=20)
            fit_kwargs_val = dict(eval_set=[(X_val, y_val)], verbose=False)
            if sw_tr is not None:
                fit_kwargs_val['sample_weight'] = sw_tr
        elif model_type == 'LGBMRegressor':
            fit_kwargs_val = dict(eval_set=[(X_val, y_val)],
                                  callbacks=[lgb.early_stopping(20, verbose=False), lgb.log_evaluation(-1)])
            if sw_tr is not None:
                fit_kwargs_val['sample_weight'] = sw_tr
        elif model_type == 'RandomForestRegressor' and sw_tr is not None:
            fit_kwargs_val['sample_weight'] = sw_tr

        try:
            m_clone.fit(X_tr, y_tr, **fit_kwargs_val)
        except Exception as e:
            logger.warning("fit_ensemble_models: %s. Retrying without validation set/sample_weight.", e)
            try:
                m_clone.set_params(early_stopping_rounds=None)
            except Exception:
                pass
            m_clone.fit(X_tr, y_tr)

        val_preds[name] = m_clone.predict(X_val)

        # Transfer best iteration
        if model_type == 'XGBRegressor':
            best = getattr(m_clone, 'best_iteration', None)
            if best is not None:
                m = clone(m)
                m.set_params(n_estimators=best + 1, early_stopping_rounds=None)
        elif model_type == 'LGBMRegressor':
            best = getattr(m_clone, 'best_iteration_', None)
            if best is not None and best > 0:
                m = clone(m)
                m.set_params(n_estimators=best)

        m = clone(m)  # Always clone to avoid mutating caller's model

        # Full‑data refit
        try:
            if sample_weight_full is not None:
                m.fit(X_train_full, y_train_full, sample_weight=sample_weight_full)
            else:
                m.fit(X_train_full, y_train_full)
        except TypeError:
            logger.warning("fit_ensemble_models full refit: TypeError (sample_weight not accepted). Retrying without.")
            m.fit(X_train_full, y_train_full)
        except Exception as e:
            logger.warning("fit_ensemble_models full refit: %s. Retrying without kwargs.", e)
            m.fit(X_train_full, y_train_full)

        test_preds[name] = m.predict(X_test)
        if hasattr(m, 'oob_score_'):
            oob_scores[name] = m.oob_score_

    return val_preds, test_preds, oob_scores