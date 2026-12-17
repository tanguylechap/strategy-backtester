"""Tests for fit_ensemble_models — shared ensemble training utilities."""

import pytest
import numpy as np
from quant_research.alpha.ensemble import fit_ensemble_models
from sklearn.ensemble import RandomForestRegressor


def _make_data(n=500, n_features=10, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 1, (n, n_features))
    y = X[:, 0] * 2 + X[:, 1] * (-1) + rng.normal(0, 0.1, n)
    return X, y


class TestFitEnsembleModels:
    def _make_split(self, n=500, n_features=5, seed=42):
        """Create proper train/val/test split with no leakage."""
        X, y = _make_data(n, n_features, seed)
        tr_end = int(n * 0.6)
        val_end = int(n * 0.8)
        X_tr, y_tr = X[:tr_end], y[:tr_end]
        X_val, y_val = X[tr_end:val_end], y[tr_end:val_end]
        X_test, y_test = X[val_end:], y[val_end:]
        X_full = X[:val_end]  # exclude test from refit
        y_full = y[:val_end]
        return X_tr, y_tr, X_val, y_val, X_full, y_full, X_test, y_test

    def test_basic_random_forest(self):
        X_tr, y_tr, X_val, y_val, X_full, y_full, X_test, y_test = self._make_split(500, 5)
        models = [('rf', RandomForestRegressor(n_estimators=10, random_state=42))]

        val_preds, test_preds, oob_scores = fit_ensemble_models(
            models, X_tr, y_tr, X_val, y_val, X_full, y_full, X_test)

        assert 'rf' in val_preds
        assert 'rf' in test_preds
        assert len(val_preds['rf']) == len(y_val)
        assert len(test_preds['rf']) == len(y_test)

    def test_multiple_models(self):
        X_tr, y_tr, X_val, y_val, X_full, y_full, X_test, y_test = self._make_split(500, 5)
        models = [
            ('rf1', RandomForestRegressor(n_estimators=10, random_state=42)),
            ('rf2', RandomForestRegressor(n_estimators=20, random_state=99)),
        ]
        val_preds, test_preds, _ = fit_ensemble_models(
            models, X_tr, y_tr, X_val, y_val, X_full, y_full, X_test)

        assert len(val_preds) == 2
        assert len(test_preds) == 2

    def test_output_shapes(self):
        X_tr, y_tr, X_val, y_val, X_full, y_full, X_test, y_test = self._make_split(500, 5)
        models = [('rf', RandomForestRegressor(n_estimators=10, random_state=42))]
        val_preds, test_preds, _ = fit_ensemble_models(
            models, X_tr, y_tr, X_val, y_val, X_full, y_full, X_test)

        assert val_preds['rf'].shape == (len(y_val),)
        assert test_preds['rf'].shape == (len(y_test),)

    def test_sample_weight_propagation(self):
        X_tr, y_tr, X_val, y_val, X_full, y_full, X_test, y_test = self._make_split(500, 5)
        sw = np.ones(len(y_full))
        sw_tr = np.ones(len(y_tr))
        sw_val = np.ones(len(y_val))

        models = [('rf', RandomForestRegressor(n_estimators=10, random_state=42))]
        val_preds, test_preds, _ = fit_ensemble_models(
            models, X_tr, y_tr, X_val, y_val, X_full, y_full, X_test,
            sample_weight_full=sw, sw_tr=sw_tr, sw_val=sw_val)

        assert 'rf' in val_preds
        assert len(val_preds['rf']) == len(y_val)

    def test_exception_recovery(self):
        """Should not crash if a model raises during refit, and should recover."""
        X_tr, y_tr, X_val, y_val, X_full, y_full, X_test, y_test = self._make_split(100, 3)

        # A model that fails when sample_weight is provided (triggers retry)
        # but succeeds without it — this tests the full-data refit recovery path.
        class _FailsWithWeight(RandomForestRegressor):
            def fit(self, X, y, sample_weight=None, **kwargs):
                if sample_weight is not None:
                    raise ValueError("Simulated fit failure (sample_weight)")
                return super().fit(X, y)

        models = [('fails_with_weight', _FailsWithWeight(n_estimators=5, random_state=42))]
        sw = np.ones(len(y_full))
        # Should not crash; retry without sample_weight should succeed
        val_preds, test_preds, oob_scores = fit_ensemble_models(
            models, X_tr, y_tr, X_val, y_val, X_full, y_full, X_test,
            sample_weight_full=sw)
        # Model should recover and produce predictions
        assert 'fails_with_weight' in val_preds
        assert 'fails_with_weight' in test_preds
        assert len(val_preds['fails_with_weight']) == len(y_val)
        assert len(test_preds['fails_with_weight']) == len(y_test)

    def test_return_types(self):
        X_tr, y_tr, X_val, y_val, X_full, y_full, X_test, y_test = self._make_split(200, 3)

        models = [('rf', RandomForestRegressor(n_estimators=5, random_state=42))]
        val_preds, test_preds, oob_scores = fit_ensemble_models(
            models, X_tr, y_tr, X_val, y_val, X_full, y_full, X_test)

        assert isinstance(val_preds, dict)
        assert isinstance(test_preds, dict)
        assert isinstance(oob_scores, dict)
        assert all(isinstance(v, np.ndarray) for v in val_preds.values())
        assert all(isinstance(v, np.ndarray) for v in test_preds.values())
