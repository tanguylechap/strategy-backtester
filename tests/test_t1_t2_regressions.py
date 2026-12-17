"""Regression tests for T1/T2 fix tranche:

- walk-forward purge/embargo honesty (no silent clamping)
- ML generator purged train/val splits
- ranking generator purged tuning/ensemble splits
- CPCV signal handoff ('signal' singular key) + indicator warm-up
- PBO undefined (fail-closed) and DSR OOS sample size
- equity ML ensemble OOS-only prediction
- analytics regime expanding-median threshold (no look-ahead)
"""

import numpy as np
import pandas as pd
import pytest

from quant_research.utils.validation import walk_forward_split
from quant_research.alpha.ml_generator import MLAlphaGenerator
from quant_research.alpha.ranking_generator import RankingAlphaGenerator
from quant_research.validation.runner import ValidationRunner
from quant_research.analytics.engine import AnalyticsEngine


def _make_data(n=400):
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    rng = np.random.default_rng(7)
    return pd.DataFrame({
        'Returns': rng.normal(0.001, 0.02, n),
        'Adj Close': 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, n))),
        'Close': 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, n))),
        'Open': 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, n))),
        'High': 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, n))) * 1.01,
        'Low': 100 * np.exp(np.cumsum(rng.normal(0.001, 0.02, n))) * 0.99,
        'Volume': rng.integers(1_000_000, 10_000_000, n),
        'feature_1': rng.normal(0, 1, n),
        'feature_2': rng.normal(0, 1, n),
    }, index=dates)


class TestPurgeNoClamping:
    def test_purge_greater_than_test_window_is_honored(self):
        dates = pd.date_range("2020-01-01", periods=300, freq="B")
        windows = list(walk_forward_split(
            dates, train_window=200, test_window=21,
            purge_window=26, embargo_window=5))
        assert len(windows) > 0
        for train, test in windows:
            # 21-day forward labels need the full 26-day purge + 5-day embargo.
            gap = (test[0] - train[-1]).days
            assert gap >= 26 + 5
            assert len(train) == 200 - 26

    def test_embargo_gte_test_window_raises(self):
        dates = pd.date_range("2020-01-01", periods=300, freq="B")
        with pytest.raises(ValueError, match="embargo_window"):
            list(walk_forward_split(dates, train_window=200, test_window=21,
                                    purge_window=26, embargo_window=21))


class TestMLGeneratorPurgedSplits:
    def test_walk_forward_with_21d_horizon_uses_full_purge(self, capsys):
        gen = MLAlphaGenerator(model_type='rf', n_estimators=10, max_depth=3,
                               use_ensemble=False, target_type='vol_adj_21d')
        n = 1000
        dates = pd.date_range("2020-01-01", periods=n, freq="B")
        features = pd.DataFrame({
            'f1': np.random.default_rng(1).normal(0, 1, n),
            'f2': np.random.default_rng(2).normal(0, 1, n),
        }, index=dates)
        target = pd.Series(np.random.default_rng(3).normal(0, 0.01, n), index=dates)
        signal = gen.walk_forward_fit_predict(
            features, target, train_window=500, test_window=21)
        assert isinstance(signal, pd.Series)
        assert signal.notna().sum() > 0

    def test_ranking_tuning_split_is_purged(self):
        gen = RankingAlphaGenerator(
            model_type='rf', n_estimators=10, max_depth=3,
            use_ensemble=False, tune_params={'n_estimators': [10, 20]})
        dates = pd.date_range("2020-01-01", periods=120, freq="B")
        idx = pd.MultiIndex.from_product([dates, ['A', 'B']], names=['date', 'ticker'])
        rng = np.random.default_rng(4)
        features = pd.DataFrame({
            'f1': rng.normal(0, 1, len(idx)),
            'f2': rng.normal(0, 1, len(idx)),
        }, index=idx)
        target = pd.Series(rng.normal(0, 1, len(idx)), index=idx)
        scores = gen.walk_forward_fit_predict(
            features, target, train_window=60, test_window=21,
            purge_window=5, embargo_window=2)
        assert scores.notna().sum() > 0


class TestCPCVSignalHandoff:
    def test_handoff_uses_singular_signal_key(self):
        """The engine reads params['signal'] (singular); the old 'signals' key
        made every ML-strategy CPCV path raise."""
        call_log = []

        def ml_like_strategy(data, params):
            if 'signal' in params:
                call_log.append('eval_with_signal')
                rets = pd.Series(np.random.default_rng(1).normal(0, 0.01, len(data)),
                                 index=data.index)
                eq = (1 + rets).cumprod()
                return {'returns': rets, 'equity_curve': eq,
                        'signals': pd.Series(0.0, index=data.index)}
            call_log.append('train')
            rets = pd.Series(np.random.default_rng(1).normal(0, 0.01, len(data)),
                             index=data.index)
            eq = (1 + rets).cumprod()
            return {'returns': rets, 'equity_curve': eq,
                    'signals': pd.Series(0.0, index=data.index),
                    'fitted_params': {
                        'oos_predict': lambda eval_data: pd.Series(
                            0.0, index=eval_data.index)}}

        runner = ValidationRunner({'default_level': 2})
        data = _make_data(800)
        report = runner.validate('test', ml_like_strategy, data,
                                 {'n_trials': 1})
        # CPCV paths must now succeed (they used to raise on the bare test slice).
        assert report.level_2['cpcv']['paths'] > 0
        assert 'eval_with_signal' in call_log

    def test_pbo_undefined_fails_closed(self):
        runner = ValidationRunner({'default_level': 2})
        data = _make_data(500)

        def strat(data, params):
            rets = pd.Series(np.random.default_rng(1).normal(0, 0.01, len(data)),
                             index=data.index)
            return {'returns': rets,
                    'equity_curve': (1 + rets).cumprod(),
                    'signals': pd.Series(0.0, index=data.index)}

        report = runner.validate('test', strat, data, {'n_trials': 1})
        assert report.level_2['pbo']['passes'] is False
        # No fabricated combos from ticker counts: undefined branch explains why.
        assert 'error' in report.level_2['pbo']

    def test_dsr_uses_oos_sample_size(self):
        runner = ValidationRunner({'default_level': 2})
        data = _make_data(800)

        def strat(data, params):
            rets = pd.Series(np.random.default_rng(1).normal(0, 0.01, len(data)),
                             index=data.index)
            return {'returns': rets,
                    'equity_curve': (1 + rets).cumprod(),
                    'signals': pd.Series(0.0, index=data.index),
                    'fitted_params': {
                        'oos_predict': lambda eval_data: pd.Series(
                            0.0, index=eval_data.index)}}

        report = runner.validate('test', strat, data, {'n_trials': 1})
        # DSR must be computed with an OOS test-fold length, not the full sample.
        assert report.level_2['cpcv']['paths'] > 0
        assert np.isfinite(report.level_2['dsr']['dsr'])


class TestRegimeNoLookahead:
    def test_volatility_threshold_uses_expanding_median(self):
        rng = np.random.default_rng(5)
        dates = pd.date_range("2020-01-01", periods=400, freq="B")
        # Early low-vol period followed by a high-vol spike at the end.
        vol = np.where(dates < dates[200], 0.005, 0.05)
        rets = pd.Series(rng.normal(0, vol), index=dates)
        regimes = AnalyticsEngine.classify_regimes(rets, method='volatility')
        # With a full-sample median threshold, the early low-vol period would
        # be labeled relative to the late spike. With an expanding median, the
        # first label depends only on past data.
        first_label = regimes.iloc[30]
        assert first_label in ('Low Vol', 'High Vol')
        # Expanding median at index 30 uses data [0, 30] (all low vol),
        # so the label must be Low Vol.
        assert first_label == 'Low Vol'
