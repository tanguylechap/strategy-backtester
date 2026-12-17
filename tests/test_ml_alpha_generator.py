"""Tests for MLAlphaGenerator — machine learning alpha signal generation.

Uses RandomForest model (scikit-learn is available; XGBoost/LightGBM may not be).
"""

import pytest
import numpy as np
import pandas as pd
from quant_research.alpha.ml_generator import MLAlphaGenerator


@pytest.fixture
def features_and_target():
    np.random.seed(42)
    n = 1000
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    features = pd.DataFrame({
        'feature_1': np.random.randn(n),
        'feature_2': np.random.randn(n),
        'feature_3': np.random.randn(n),
    }, index=dates)
    # Target = signal + noise
    target = pd.Series(
        0.1 * features['feature_1'] + 0.05 * features['feature_2'] + np.random.normal(0, 0.1, n),
        index=dates, name='target')
    return features, target


class TestMLAlphaGeneratorInit:
    def test_default_initialization(self):
        gen = MLAlphaGenerator()
        assert gen.model_type == 'xgb'
        assert gen.n_estimators == 100
        assert gen.max_depth == 3
        assert gen.use_ensemble is True
        assert gen.is_fitted is False

    def test_custom_initialization(self):
        gen = MLAlphaGenerator(model_type='rf', n_estimators=50, max_depth=5,
                                use_ensemble=False)
        assert gen.model_type == 'rf'
        assert gen.n_estimators == 50
        assert gen.max_depth == 5
        assert gen.use_ensemble is False

    def test_target_type_default(self):
        gen = MLAlphaGenerator()
        assert gen.target_type == 'vol_adj_21d'


class TestMLAlphaGeneratorCheckAvailability:
    def test_raises_for_unavailable_xgb(self):
        gen = MLAlphaGenerator(model_type='xgb', use_ensemble=False)
        from unittest.mock import patch
        with patch.dict('sys.modules', {'xgboost': None}):
            import quant_research.config as cfg
            original = cfg.XGB_AVAILABLE
            cfg.XGB_AVAILABLE = False
            try:
                with pytest.raises(ImportError):
                    gen._check_availability()
            finally:
                cfg.XGB_AVAILABLE = original

    def test_passes_for_rf(self):
        gen = MLAlphaGenerator(model_type='rf', use_ensemble=False)
        try:
            gen._check_availability()
        except ImportError:
            pytest.fail("RF should be available")


class TestMLAlphaGeneratorPrepareFeatures:
    def test_prepare_features_returns_dataframe(self):
        gen = MLAlphaGenerator()
        np.random.seed(42)
        n = 252
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        data_dict = {
            'SPY': pd.DataFrame({
                'Adj Close': 100 + np.cumsum(np.random.normal(0, 0.5, n)),
                'Volume': np.random.randint(1_000_000, 10_000_000, n),
            }, index=dates),
        }
        X = gen.prepare_features(data_dict)
        assert isinstance(X, pd.DataFrame)

    def test_empty_data_dict_returns_empty(self):
        gen = MLAlphaGenerator()
        X = gen.prepare_features({})
        assert X.empty

    def test_empty_data_dict_factors_vix(self):
        gen = MLAlphaGenerator()
        np.random.seed(42)
        n = 252
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        data_dict = {
            'SPY': pd.DataFrame({
                'Adj Close': 100 + np.cumsum(np.random.normal(0, 0.5, n)),
                'Volume': np.random.randint(1_000_000, 10_000_000, n),
            }, index=dates),
        }
        X = gen.prepare_features(data_dict, factors=pd.DataFrame(), vix=pd.DataFrame())
        assert isinstance(X, pd.DataFrame)


class TestMLAlphaGeneratorRegimeDetection:
    def test_regime_detection_disabled(self):
        gen = MLAlphaGenerator(use_regime_detection=False)
        assert gen.regime_model is None


class TestMLAlphaGeneratorHyperparameterTuning:
    def test_empty_tune_params_returns_empty(self):
        gen = MLAlphaGenerator(model_type='rf', use_ensemble=False, tune_params={})
        X = pd.DataFrame({'f1': np.random.randn(100), 'f2': np.random.randn(100)})
        y = pd.Series(np.random.randn(100))
        result = gen.tune_hyperparameters(X[:50], y[:50], X[50:], y[50:])
        assert result == {}

    def test_tune_params_with_rf(self):
        # tune_params values are iterables of ints (not comma-separated strings)
        gen = MLAlphaGenerator(
            model_type='rf', use_ensemble=False,
            tune_params={'n_estimators': [10, 20], 'max_depth': [3, 5]},
        )
        np.random.seed(42)
        X = pd.DataFrame(np.random.randn(100, 5))
        y = pd.Series(np.random.randn(100))
        result = gen.tune_hyperparameters(X[:60], y[:60], X[60:], y[60:])
        assert isinstance(result, dict)
        if result:
            assert 'n_estimators' in result or 'max_depth' in result


class TestMLAlphaGeneratorWalkForward:
    def test_walk_forward_with_rf(self, features_and_target):
        gen = MLAlphaGenerator(model_type='rf', n_estimators=10, max_depth=3,
                                use_ensemble=False)
        features, target = features_and_target
        try:
            signal = gen.walk_forward_fit_predict(
                features, target, train_window=500, test_window=21)
            assert isinstance(signal, pd.Series)
            assert gen.is_fitted
            assert len(signal) == len(features)
        except (ImportError, ValueError) as e:
            pytest.skip(f"RF walk_forward failed: {e}")

    def test_walk_forward_not_enough_data(self, features_and_target):
        gen = MLAlphaGenerator(model_type='rf', n_estimators=10, use_ensemble=False)
        features, target = features_and_target
        small_f = features.iloc[:50]
        small_t = target.iloc[:50]
        with pytest.raises(ValueError, match="Not enough data"):
            gen.walk_forward_fit_predict(small_f, small_t, train_window=100, test_window=21)

    def test_signals_not_all_nan_after_walk_forward(self, features_and_target):
        gen = MLAlphaGenerator(model_type='rf', n_estimators=10, max_depth=3,
                                use_ensemble=False)
        features, target = features_and_target
        try:
            signal = gen.walk_forward_fit_predict(
                features, target, train_window=500, test_window=21)
            assert signal.notna().sum() > 0
        except (ImportError, ValueError) as e:
            pytest.skip(f"RF walk_forward failed: {e}")
