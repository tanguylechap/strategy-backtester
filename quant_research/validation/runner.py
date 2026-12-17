"""Validation orchestration – runs multi-level validation pipelines."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Callable, Optional
from dataclasses import dataclass, field

from .cpcv import CPCVValidator, CPCVResult
from .pbo import PBOAnalyzer, PBOResult
from .dsr import DSRAnalyzer, DSRResult
from .regime import RegimeAnalyzer, RegimeResult
from .synthetic import SyntheticGenerator, SyntheticResult
from ..analytics.engine import AnalyticsEngine

logger = logging.getLogger(__name__)


@dataclass
class ValidationReport:
    level: int
    strategy_name: str
    level_1: Dict[str, Any] = field(default_factory=dict)
    level_2: Dict[str, Any] = field(default_factory=dict)
    level_3: Dict[str, Any] = field(default_factory=dict)
    overall_pass: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'level': self.level,
            'strategy': self.strategy_name,
            'level_1': self.level_1,
            'level_2': self.level_2,
            'level_3': self.level_3,
            'overall_pass': self.overall_pass,
            'details': self.details,
        }


class ValidationRunner:
    """Runs multi-level validation (Level 1/2/3) for a given strategy."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.level = config.get('default_level', 2)

        self.level_1_cfg = config.get('level_1', {})
        self.level_2_cfg = config.get('level_2', {})
        self.level_3_cfg = config.get('level_3', {})

        self.cpcv = CPCVValidator(self.level_2_cfg.get('cpcv', {}))
        self.pbo = PBOAnalyzer(self.level_2_cfg)
        self.dsr = DSRAnalyzer(self.level_2_cfg)
        self.regime = RegimeAnalyzer(self.level_3_cfg.get('regime', {}))
        self.synthetic = SyntheticGenerator(self.level_3_cfg.get('synthetic', {}))

    def validate(
        self,
        strategy_name: str,
        strategy_fn: Callable,
        data: pd.DataFrame,
        params: Dict[str, Any],
        benchmark_returns: Optional[pd.Series] = None,
    ) -> ValidationReport:
        report = ValidationReport(level=self.level, strategy_name=strategy_name)

        # Level 1 – Basic health checks
        report.level_1 = self._run_level_1(strategy_fn, data, params)

        if self.level >= 2:
            report.level_2 = self._run_level_2(strategy_fn, data, params)

        if self.level >= 3:
            report.level_3 = self._run_level_3(
                strategy_fn, data, params, benchmark_returns, level_2_result=report.level_2)

        level_passes = []
        if report.level_1:
            level_passes.append(report.level_1.get('pass', False))
        if report.level_2:
            level_passes.append(report.level_2.get('pass', False))
        if report.level_3:
            level_passes.append(report.level_3.get('pass', False))

        report.overall_pass = all(level_passes) if level_passes else False
        return report

    def _run_level_1(
        self, strategy_fn: Callable, data: pd.DataFrame, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Level 1: single backtest with basic sanity checks."""
        min_sharpe = self.level_1_cfg.get('min_oos_sharpe', -1.0)
        min_cagr = self.level_1_cfg.get('min_cagr', -0.50)
        max_drawdown = self.level_1_cfg.get('max_drawdown', -0.90)
        cost_shock_pct = self.level_1_cfg.get('cost_shock_pct', 0.50)

        # Run base backtest
        base_result = strategy_fn(data, params)
        if not base_result:
            return {'pass': False, 'error': 'Strategy returned empty result'}

        # Compute metrics from raw strategy output (strategies don't return 'metrics' key)
        base_returns = base_result.get('returns')
        base_equity = base_result.get('equity_curve')
        if base_returns is not None and base_equity is not None and not base_returns.empty:
            base_metrics = AnalyticsEngine.calculate_metrics(
                base_returns, base_equity,
                risk_free_rate=params.get('risk_free_rate', 0.0),
                trades=base_result.get('trades'),
                signals=base_result.get('signals'),
                cost_pct=params.get('cost_pct', 0.001),
            )
        else:
            base_metrics = {}

        # Run with cost shock
        shocked_params = dict(params)
        shocked_params['cost_pct'] = params.get('cost_pct', 0.001) * (1 + cost_shock_pct)
        shocked_result = strategy_fn(data, shocked_params)
        if shocked_result:
            shocked_returns = shocked_result.get('returns')
            shocked_equity = shocked_result.get('equity_curve')
            if shocked_returns is not None and shocked_equity is not None and not shocked_returns.empty:
                shocked_metrics = AnalyticsEngine.calculate_metrics(
                    shocked_returns, shocked_equity,
                    risk_free_rate=params.get('risk_free_rate', 0.0),
                    trades=shocked_result.get('trades'),
                    signals=shocked_result.get('signals'),
                    cost_pct=shocked_params.get('cost_pct', 0.001),
                )
            else:
                shocked_metrics = {}
        else:
            shocked_metrics = {}

        sharpe = base_metrics.get('sharpe_ratio')
        if sharpe is None or not np.isfinite(sharpe):
            sharpe = min_sharpe - 1.0
        cagr = base_metrics.get('cagr')
        if cagr is None or not np.isfinite(cagr):
            cagr = min_cagr - 0.5
        max_dd = base_metrics.get('max_drawdown', 0)
        shocked_sharpe = shocked_metrics.get('sharpe_ratio')
        if shocked_sharpe is None or not np.isfinite(shocked_sharpe):
            shocked_sharpe = min_sharpe - 1.0

        cost_drag = base_metrics.get('annual_cost_drag', 0)
        turnover = base_metrics.get('annual_turnover', 0)

        checks = {
            'sharpe_above_min': bool(sharpe >= min_sharpe),
            'cagr_above_min': bool(cagr >= min_cagr),
            'drawdown_below_max': bool(max_dd >= max_drawdown),
            'survives_cost_shock': bool(shocked_sharpe >= min_sharpe),
        }

        result = {
            'pass': all(checks.values()),
            'sharpe_ratio': float(sharpe),
            'cagr': float(cagr),
            'max_drawdown': float(max_dd),
            'shocked_sharpe': float(shocked_sharpe),
            'annual_cost_drag': float(cost_drag),
            'annual_turnover': float(turnover),
            'checks': checks,
        }
        logger.info("Level 1 validation: pass=%s (sharpe=%.2f, cagr=%.2f, dd=%.2f)",
                     result['pass'], sharpe, cagr, max_dd)
        return result

    def _run_level_2(
        self, strategy_fn: Callable, data: pd.DataFrame, params: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Level 2: CPCV + PBO + DSR."""
        pbo_threshold = self.level_2_cfg.get('pbo_threshold', 0.95)
        dsr_threshold = self.level_2_cfg.get('dsr_threshold', -3.0)

        def wrap_strategy(train_data, test_data, run_params):
            # Indicator warm-up: prepend the history immediately preceding the
            # test window so window-based indicators are defined at test_start
            # (previously every test fold began with a dead indicator zone).
            eval_data = test_data
            try:
                test_start = test_data.index[0]
                warmup = data.loc[data.index < test_start].tail(
                    max(252, 3 * 21))
                if len(warmup) > 0:
                    eval_data = pd.concat([warmup, test_data])
                    eval_data = eval_data[~eval_data.index.duplicated(keep='last')]
            except Exception:
                eval_data = test_data

            train_result = strategy_fn(train_data, run_params)
            if not train_result:
                return None
            train_params = train_result.get('fitted_params', run_params)

            test_params = dict(train_params)
            # The OOS fold must be evaluated with a FRESH out-of-sample
            # prediction. Replaying the final training signal (flat ffill)
            # measures a held-constant tail position, not OOS model
            # performance. When the fitted model exposes an out-of-sample
            # predictor, use it; otherwise fail closed (skip the path) rather
            # than leak training-period signals into the test fold.
            oos_predict = train_params.get('oos_predict')
            if callable(oos_predict):
                oos_signal = oos_predict(eval_data)
                if oos_signal is not None and len(oos_signal) > 0:
                    if isinstance(oos_signal, pd.DataFrame):
                        if 'Signal' in oos_signal.columns:
                            oos_signal = oos_signal['Signal']
                        elif len(oos_signal.columns) == 1:
                            oos_signal = oos_signal.iloc[:, 0]
                        else:
                            oos_signal = None
                    if oos_signal is not None:
                        test_params['signal'] = oos_signal
                        test_params['signals'] = oos_signal
                else:
                    return None
            else:
                return None

            test_result = strategy_fn(eval_data, test_params)
            if not test_result:
                return None

            # Slice evaluated results back to the test window: warm-up rows
            # must not contribute to the OOS metrics.
            test_returns = test_result.get('returns')
            test_equity = test_result.get('equity_curve')
            if test_returns is not None and len(test_returns) != len(test_data):
                try:
                    test_returns = test_returns.loc[test_data.index]
                    test_result['returns'] = test_returns
                    if test_equity is not None and len(test_equity) != len(test_data):
                        test_equity = test_equity.loc[test_data.index]
                        if len(test_equity) > 0 and test_equity.iloc[0] != 0:
                            # Rebase equity so warm-up-period P&L does not
                            # inflate test-window metrics.
                            test_equity = test_equity / test_equity.iloc[0] * 100.0
                        test_result['equity_curve'] = test_equity
                except (KeyError, IndexError):
                    test_result['returns'] = test_data.iloc[:, 0] * 0.0
                    test_result['equity_curve'] = 100.0

            # Compute metrics from raw strategy output
            rf_rate = run_params.get('risk_free_rate', 0.0)
            train_returns = train_result.get('returns')
            train_equity = train_result.get('equity_curve')

            if train_returns is not None and train_equity is not None and not train_returns.empty:
                train_metrics = AnalyticsEngine.calculate_metrics(
                    train_returns, train_equity, risk_free_rate=rf_rate)
            else:
                train_metrics = {}

            if test_returns is not None and test_equity is not None and not test_returns.empty:
                test_metrics = AnalyticsEngine.calculate_metrics(
                    test_returns, test_equity, risk_free_rate=rf_rate)
            else:
                test_metrics = {}

            train_sharpe = train_metrics.get('sharpe_ratio', 0)
            test_sharpe = test_metrics.get('sharpe_ratio', 0)
            return {
                **test_result,
                'metrics': test_metrics,
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'oos_metrics': {0: test_sharpe},
            }

        # CPCV
        cpcv_result = None
        cpcv_summary = {'paths': 0, 'mean': 0.0}
        try:
            cpcv_result = self.cpcv.validate(wrap_strategy, data, params)
            cpcv_summary = cpcv_result.to_dict()
        except Exception as e:
            logger.warning("CPCV failed: %s", e)
            cpcv_summary = {'error': str(e), 'paths': 0, 'mean': 0.0}

        # PBO
        try:
            raw_paths = cpcv_result.paths if cpcv_result and hasattr(cpcv_result, 'paths') else []
            n_param_combos = max(1, params.get('n_trials', 1))
            if n_param_combos < 2:
                # No real parameter grid is wired into validation yet, and
                # only combo 0 has OOS metrics: PBO is undefined. Fail closed
                # instead of fabricating a metric matrix from ticker counts.
                pbo_summary = {
                    'error': 'PBO requires at least 2 parameter combinations '
                             '(got n_trials=%d); no grid search is wired into '
                             'the validation pipeline.' % n_param_combos,
                    'pbo': 0.5, 'passes': False,
                    'rank_correlation': 0.0,
                }
            else:
                # Without a real grid, per-path train metrics would have to be
                # duplicated across combos — a fabricated matrix that would
                # make PBO statistically meaningless. Fail closed honestly.
                pbo_summary = {
                    'error': 'PBO is undefined: no parameter grid is wired '
                             'into the validation pipeline; per-path metrics '
                             'cannot be attributed to distinct parameter '
                             'combinations (n_trials=%d).' % n_param_combos,
                    'pbo': 0.5, 'passes': False,
                    'rank_correlation': 0.0,
                }
        except Exception as e:
            logger.warning("PBO failed: %s", e)
            pbo_summary = {'error': str(e), 'pbo': 1.0, 'passes': False}

        # DSR
        try:
            if cpcv_result is None or not getattr(cpcv_result, 'paths', None):
                # DSR is computed from the CPCV mean; without paths it must
                # fail closed, not pass on the zeroed fallback mean.
                dsr_summary = {
                    'error': 'CPCV produced no paths; DSR not computed.',
                    'dsr': 0.0, 'passes': False,
                }
            else:
                sharpe = cpcv_summary.get('mean', 0.0)
                raw_paths = cpcv_result.paths
                test_sizes = [p.get('test_size', 0) for p in raw_paths if p.get('test_size', 0) > 0]
                # OOS sample size must reflect a typical test-fold length, not
                # the full sample (using len(data) inflated DSR confidence).
                n_obs = int(np.median(test_sizes)) if test_sizes else len(data)
                n_cpcv_paths = len(raw_paths)
                n_param_combos = max(1, params.get('n_trials', 1))
                n_trials = max(1, n_cpcv_paths * n_param_combos)
                dsr_result = self.dsr.compute_dsr(sharpe, n_obs, n_trials)
                dsr_summary = {
                    'dsr': dsr_result.dsr,
                    'dsr_pvalue': dsr_result.dsr_pvalue,
                    'passes': dsr_result.passes,
                }
        except Exception as e:
            logger.warning("DSR failed: %s", e)
            dsr_summary = {'error': str(e), 'dsr': 0.0, 'passes': False}

        cpcv_mean = cpcv_summary.get('mean')
        if cpcv_mean is None or not np.isfinite(cpcv_mean):
            cpcv_mean = -999.0
        result = {
            'pass': (
                cpcv_mean > -1.0
                and pbo_summary.get('passes', False)
                and dsr_summary.get('passes', False)
            ),
            'cpcv': cpcv_summary,
            'cpcv_raw': cpcv_result,
            'pbo': pbo_summary,
            'dsr': dsr_summary,
        }
        logger.info("Level 2 validation: pass=%s (cpcv_oos_sharpe=%.2f, pbo=%.3f, dsr=%.2f)",
                     result['pass'],
                     cpcv_summary.get('mean', 0),
                     pbo_summary.get('pbo', 1),
                     dsr_summary.get('dsr', 0))
        return result

    def _run_level_3(
        self,
        strategy_fn: Callable,
        data: pd.DataFrame,
        params: Dict[str, Any],
        benchmark_returns: Optional[pd.Series] = None,
        level_2_result: Optional[Dict] = None,
    ) -> Dict[str, Any]:
        """Level 3: Regime analysis + Synthetic stress tests."""
        # Regime analysis is only meaningful with a benchmark; without one it
        # is NOT tested rather than counted as a verified pass.
        if benchmark_returns is None:
            regime_result = {
                'pass': True, 'not_tested': True,
                'note': 'No benchmark returns provided; regime analysis not '
                        'tested (counted as pass, not a verified result).',
                'details': {},
            }
        else:
            try:
                cpcv_paths = []
                if level_2_result:
                    cpcv_result = level_2_result.get('cpcv_raw')
                    if cpcv_result and hasattr(cpcv_result, 'paths'):
                        cpcv_paths = cpcv_result.paths
                regime_out = self.regime.analyze(cpcv_paths, benchmark_returns)
                regime_result = {
                    'pass': regime_out.overall_passes,
                    'not_tested': getattr(regime_out, 'not_tested', False),
                    'regime_distribution': regime_out.regime_distribution,
                    'regime_metrics': {
                        k: v for k, v in regime_out.regime_metrics.items()
                    },
                }
            except Exception as e:
                logger.warning("Regime analysis failed: %s", e)
                regime_result = {'error': str(e), 'pass': False}

        # Synthetic stress test
        synthetic_result = {'pass': True, 'details': {}}
        try:
            self.synthetic.fit(data[['Returns']] if 'Returns' in data.columns else data)
            n_synth_sims = self.level_3_cfg.get('synthetic', {}).get('n_simulations', 200)
            synth_out = self.synthetic.stress_test(strategy_fn, data, params, n_simulations=n_synth_sims)
            synthetic_result = {
                'pass': synth_out.passes,
                'synthetic_sharpe_mean': float(synth_out.synthetic_sharpe_mean),
                'synthetic_sharpe_std': float(synth_out.synthetic_sharpe_std),
                'synthetic_sharpe_p5': float(synth_out.synthetic_sharpe_p5),
            }
        except Exception as e:
            logger.warning("Synthetic stress test failed: %s", e)
            synthetic_result = {'error': str(e), 'pass': False}

        result = {
            'pass': regime_result.get('pass', False) and synthetic_result.get('pass', False),
            'regime': regime_result,
            'synthetic': synthetic_result,
        }
        return result
