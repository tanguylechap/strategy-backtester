"""Tests for ValidationRunner — multi-level validation pipeline."""

import pytest
import numpy as np
import pandas as pd
from quant_research.validation.runner import ValidationRunner, ValidationReport


def _make_mock_strategy(returns_col='returns'):
    """Return a strategy function that generates synthetic results."""
    def strategy_fn(data, params):
        n = len(data)
        rng = np.random.default_rng(42)
        rets = pd.Series(rng.normal(0.001, 0.02, n), index=data.index)
        eq = (1 + rets).cumprod()
        return {
            returns_col: rets,
            'equity_curve': eq,
            'signals': pd.Series(rng.normal(0, 1, n), index=data.index),
        }
    return strategy_fn


def _make_mock_data(n=252):
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    rng = np.random.default_rng(42)
    return pd.DataFrame({
        'Returns': rng.normal(0.001, 0.02, n),
        'Adj Close': 100 + np.cumsum(rng.normal(0, 1, n)),
        'Volume': rng.integers(1_000_000, 10_000_000, n),
    }, index=dates)


class TestValidationReport:
    def test_to_dict(self):
        report = ValidationReport(
            level=2, strategy_name='test',
            level_1={'pass': True, 'sharpe_ratio': 1.5},
            level_2={'pass': True, 'pbo': 0.3},
            overall_pass=True,
        )
        d = report.to_dict()
        assert d['strategy'] == 'test'
        assert d['level'] == 2
        assert d['overall_pass'] is True
        assert d['level_1']['sharpe_ratio'] == 1.5


class TestValidationRunnerInit:
    def test_default_level(self):
        runner = ValidationRunner({})
        assert runner.level == 2

    def test_custom_level(self):
        runner = ValidationRunner({'default_level': 3})
        assert runner.level == 3

    def test_creates_sub_validators(self):
        runner = ValidationRunner({})
        assert hasattr(runner, 'cpcv')
        assert hasattr(runner, 'pbo')
        assert hasattr(runner, 'dsr')
        assert hasattr(runner, 'regime')
        assert hasattr(runner, 'synthetic')

    def test_parses_level_configs(self):
        runner = ValidationRunner({
            'level_1': {'min_oos_sharpe': 0.5},
            'level_2': {'pbo_threshold': 0.9},
            'level_3': {'regime': {}},
        })
        assert runner.level_1_cfg['min_oos_sharpe'] == 0.5
        assert runner.level_2_cfg['pbo_threshold'] == 0.9


class TestValidate:
    def test_level_1_basic(self):
        runner = ValidationRunner({'default_level': 1})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        report = runner.validate('test', strat, data, {})
        assert isinstance(report, ValidationReport)
        assert 'sharpe_ratio' in report.level_1

    def test_level_2_with_cpcv(self):
        runner = ValidationRunner({'default_level': 2})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        report = runner.validate('test', strat, data, {'n_trials': 1})
        assert 'cpcv' in report.level_2

    def test_level_2_with_pbo(self):
        runner = ValidationRunner({'default_level': 2})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        report = runner.validate('test', strat, data, {'n_trials': 1})
        assert 'pbo' in report.level_2

    def test_level_2_with_dsr(self):
        runner = ValidationRunner({'default_level': 2})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        report = runner.validate('test', strat, data, {'n_trials': 1})
        assert 'dsr' in report.level_2

    def test_level_3_regime(self):
        runner = ValidationRunner({'default_level': 3})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        bench = pd.Series(np.random.default_rng(42).normal(0, 0.01, 252),
                          index=data.index)
        report = runner.validate('test', strat, data, {}, benchmark_returns=bench)
        assert 'regime' in report.level_3

    def test_empty_strategy_result(self):
        def empty_strat(data, params):
            return {}
        runner = ValidationRunner({'default_level': 1})
        data = _make_mock_data(100)
        report = runner.validate('test', empty_strat, data, {})
        assert not report.level_1.get('pass', False)

    def test_overall_pass_requires_all_levels(self):
        runner = ValidationRunner({'default_level': 3})
        strat = _make_mock_strategy()
        data = _make_mock_data(60)
        report = runner.validate('test', strat, data, {'n_trials': 1})
        assert isinstance(report.overall_pass, bool)
        # All three levels should be populated
        assert report.level_1 != {}
        assert report.level_2 != {}
        assert report.level_3 != {}

    def test_overall_pass_false_when_l1_fails(self):
        def bad_strat(data, params):
            return {}
        runner = ValidationRunner({'default_level': 1})
        data = _make_mock_data(100)
        report = runner.validate('test', bad_strat, data, {})
        assert not report.overall_pass
        assert not report.level_1.get('pass', True)


class TestLevel1:
    def test_sharpe_sanity(self):
        runner = ValidationRunner({})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        result = runner._run_level_1(strat, data, {})
        assert isinstance(result['sharpe_ratio'], float)

    def test_cost_shock_lowers_sharpe(self):
        runner = ValidationRunner({})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        result = runner._run_level_1(strat, data, {'cost_pct': 0.001})
        # Shocked sharpe should be <= base sharpe (costs reduce returns)
        assert result['shocked_sharpe'] <= result['sharpe_ratio'] + 1e-6

    def test_checks_are_bools(self):
        runner = ValidationRunner({})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        result = runner._run_level_1(strat, data, {})
        for check_name, check_val in result['checks'].items():
            assert isinstance(check_val, bool), f'{check_name} is not bool'


class TestLevel2:
    def test_cpcv_error_does_not_crash(self):
        """If CPCV fails, Level 2 should still complete."""
        runner = ValidationRunner({})
        strat = _make_mock_strategy()
        data = pd.DataFrame()  # empty data will cause CPCV to fail
        try:
            result = runner._run_level_2(strat, data, {})
            assert 'cpcv' in result
        except Exception:
            pytest.fail("Level 2 should not crash when CPCV fails")

    def test_pbo_in_result(self):
        runner = ValidationRunner({})
        strat = _make_mock_strategy()
        data = _make_mock_data(252)
        result = runner._run_level_2(strat, data, {'n_trials': 1})
        assert 'pbo' in result


class TestValidationRunnerEdgeCases:
    def test_validate_no_data(self):
        runner = ValidationRunner({'default_level': 1})
        strat = _make_mock_strategy()
        data = pd.DataFrame()
        report = runner.validate('test', strat, data, {})
        assert isinstance(report, ValidationReport)
        # With empty data, level 1 should report pass=False
        assert report.level_1.get('pass', True) is False
        assert report.overall_pass is False
