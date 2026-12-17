"""Phase 3a: alpha/base.py hoist equivalence — shared helpers must
reproduce the original inlined code paths exactly."""
import numpy as np
import pandas as pd

from quant_research.alpha.base import (
    average_ensemble,
    build_param_grid,
    build_single_model,
    fit_scale_pair,
    purged_train_val_bounds,
)


def test_build_param_grid_matches_inline():
    tune = {'n_estimators': ['50', '100'], 'max_depth': ['3', '4']}
    grid = build_param_grid(tune)
    assert grid == {'n_estimators': [50, 100], 'max_depth': [3, 4]}
    assert build_param_grid({}) == {}
    assert build_param_grid({'other': [1]}) == {}


def test_purged_bounds_ml_spec():
    # Mirrors MLAlphaGenerator._train_ensemble constants (floor 50).
    n, pct, floor = 500, 0.2, 50
    val_size = max(int(n * pct), floor)
    purge = max(21, int(val_size * 0.2))
    assert purged_train_val_bounds(n, pct, floor, purge) == (379, 400, True)


def test_purged_bounds_ranking_spec():
    # Mirrors RankingAlphaGenerator._train_ensemble_ranking (floor 100).
    n, pct, floor = 500, 0.2, 100
    val_size = max(int(n * pct), floor)
    purge = max(1 + 1, int(val_size * 0.2))
    assert purged_train_val_bounds(n, pct, floor, purge) == (380, 400, True)


def test_purged_bounds_no_room_fails_closed():
    train_end, val_start, use_val = purged_train_val_bounds(10, 0.2, 50, 5)
    assert use_val is False
    assert (train_end, val_start) == (4, 9)


def test_build_single_model_ml_spec():
    from sklearn.ensemble import RandomForestRegressor
    m = build_single_model('rf', 10, 3)
    assert isinstance(m, RandomForestRegressor)
    assert (m.n_estimators, m.max_depth) == (10, 3)
    try:
        build_single_model('nope', 10, 3)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_scale_pair_variants():
    rng = np.random.default_rng(0)
    Xtr = pd.DataFrame(rng.normal(0, 1, (50, 3)), columns=list('abc'))
    Xte = pd.DataFrame(rng.normal(0, 1, (10, 3)), columns=list('abc'))
    # DataFrame variant with per-split widths (ML walk-forward).
    a, b = fit_scale_pair(Xtr, Xte, (list('abc'), list('abc')))
    assert list(a.columns) == list('abc') and len(a) == 50 and len(b) == 10
    assert abs(a.values.mean()) < 0.3
    # Bare ndarray variant (ranking walk-forward).
    c, d = fit_scale_pair(Xtr.values, Xte.values)
    assert isinstance(c, np.ndarray) and c.shape == (50, 3)
    # Index-preserving variant (ML cross-sectional).
    e, f = fit_scale_pair(Xtr, Xte, (Xtr.columns, Xte.columns),
                          (Xtr.index, Xte.index))
    assert e.index.equals(Xtr.index) and f.index.equals(Xte.index)


def test_average_ensemble():
    preds = {'a': np.array([1.0, 2.0]), 'b': np.array([3.0, 4.0])}
    out = average_ensemble(preds, ['a', 'b'], {'a': 0.25, 'b': 0.75})
    assert np.allclose(out, [2.5, 3.5])


def test_ensemble_member_lists_preserved(monkeypatch):
    # Per-class hyperparameter tables must NOT be homogenized by the hoist.
    from quant_research.alpha.ml_generator import MLAlphaGenerator
    from quant_research.alpha.ranking_generator import RankingAlphaGenerator
    from quant_research import config as _cfg

    # Force the sklearn-only path so the RF member names are deterministic
    # regardless of whether xgboost/lightgbm happen to be installed.
    monkeypatch.setattr(_cfg, 'XGB_AVAILABLE', False)
    monkeypatch.setattr(_cfg, 'LGB_AVAILABLE', False)
    ml_names = [n for n, _ in MLAlphaGenerator(
        model_type='rf', n_estimators=10, use_ensemble=True)._build_model(10, 3)]
    rk_names = [n for n, _ in RankingAlphaGenerator(
        model_type='rf', n_estimators=10, use_ensemble=True)._build_model(10, 3)]
    assert 'rf_stable' in ml_names and 'rf_bag' in rk_names
    assert ml_names != rk_names

    # Restore real availability and check the class-specific LightGBM names.
    monkeypatch.undo()
    if _cfg.LGB_AVAILABLE:
        ml_all = [n for n, _ in MLAlphaGenerator(
            model_type='rf', n_estimators=10, use_ensemble=True)._build_model(10, 3)]
        rk_all = [n for n, _ in RankingAlphaGenerator(
            model_type='rf', n_estimators=10, use_ensemble=True)._build_model(10, 3)]
        assert 'lgb_broad' in ml_all and 'lgb_deep' in ml_all
        assert 'lgb_leaf' in rk_all and 'lgb_broad' not in rk_all
