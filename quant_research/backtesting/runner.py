"""Pure business logic for running backtests – no UI dependencies."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any
from ..strategies.engine import StrategyEngine
from ..strategies.orchestrator import StrategyOrchestrator
from ..strategies.registry import StrategyType
from ..analytics.engine import AnalyticsEngine
from ..alpha.ranking_generator import RankingAlphaGenerator
from .. import config as config_module
from ..config.constants import TRADING_DAYS
from ..execution.costs import CostModel
from .config import BacktestConfig
from .result import BacktestResult
from ._shared import (
    extract_benchmark_returns as _extract_benchmark_returns,
    aggregate_regimes as _aggregate_regimes,
    apply_drawdown_kill as _apply_drawdown_kill,
    apply_regime_multipliers as _apply_regime_multipliers,
    inject_composite_signal as _inject_composite_signal,
    process_single_ticker as _process_single_ticker,
)

logger = logging.getLogger(__name__)

# Map display names (used by UI) to internal names (used by registry)
DISPLAY_TO_INTERNAL: Dict[str, str] = {s.display: s.internal for s in StrategyType}


class BacktestRunner:
    """
    Takes all required data and parameters, runs a strategy, and returns a
    dictionary containing all results, metrics, and auxiliary information.
    Intentionally stateless – no UI code, no widgets.

    When *plugin_registry* is provided, strategy dispatch goes through the
    plugin system instead of ``StrategyEngine.run_strategy()``.
    """

    def __init__(self, plugin_registry=None):
        self._plugin_registry = plugin_registry
        self._config = None

    @staticmethod
    def _apply_regime_multipliers(raw_returns: pd.Series,
                                  regimes: pd.Series,
                                  multipliers: Dict[str, float]) -> pd.Series:
        return _apply_regime_multipliers(raw_returns, regimes, multipliers)

    def _inject_composite_signal(self, df: pd.DataFrame, ticker: str,
                                 composite_signal: pd.DataFrame) -> pd.DataFrame:
        return _inject_composite_signal(df, ticker, composite_signal)

    def run(self,
            strategy: str = "",
            tickers: Optional[List[str]] = None,
            data_dict: Optional[Dict[str, pd.DataFrame]] = None,
            capital: float = 1_000_000.0,
            params: Dict[str, Any] = None,
            regimes_dict: Dict[str, str] = None,
            benchmark_data: Optional[pd.DataFrame] = None,
            factor_data: Optional[pd.DataFrame] = None,
            composite_signal: Optional[pd.DataFrame] = None,
            cross_asset_data: Dict[str, pd.Series] = None,
            vix_data: Optional[pd.DataFrame] = None,
            ml_model_type: str = 'xgb',
            ml_n_estimators: int = 100,
            ml_max_depth: int = 5,
            ml_train_window: int = 756,
            ml_test_window: int = 21,
            ml_purge_window: int = 10,
            ml_embargo_window: int = 5,
            ml_regime_checkbox: bool = True,
            ml_n_regimes: int = 3,
            ml_vol_scale: bool = False,
            ml_vol_window: int = 20,
            ml_signal_type: str = 'continuous',
            ml_threshold: float = 0.5,
            ml_tune_checkbox: bool = False,
            ml_tune_n_estimators: str = '50,100,200',
            ml_tune_max_depth: str = '3,4,5',
            ml_retune_every: int = 4,
            ml_signal_smoothing: int = 0,
            ml_target_vol: float = 0.15,
            use_ensemble: bool = True,
            ensemble_weighting: str = 'sharpe',
            ensemble_validation_pct: float = 0.2,
            ensemble_stability_floor: float = 0.1,
            ensemble_regime_adapt: bool = True,
            ensemble_max_correlation: float = 0.7,
            ensemble_diversity_force: bool = True,
            use_cross_sectional: bool = True,
            use_state_machine: bool = False,
            state_min_hold: int = 5,
            state_entry_threshold: float = 0.3,
            state_exit_threshold: float = 0.15,
            target_type: str = 'vol_adj_21d',
            ranking_loss_type: str = 'spearman',
            ranking_score_threshold: float = 0.0,
            sector_neutral: bool = False,
            rebalance_freq: str = 'W',
            ls_rebalance_freq: str = 'ME',
            use_orchestrator: bool = False,
            orchestrator_strategies: List[str] = None,
            orchestrator_lookback: int = TRADING_DAYS,
            orchestrator_max_weight: float = 0.4,
            orchestrator_rebalance_freq: int = 63,
            orchestrator_window_type: str = 'expanding',
            mc_checkbox: bool = False,
            risk_free_rate: float = 0.0,
            leverage_cost: float = 0.0,
            max_drawdown_kill: float = 0.0,
            regime_multipliers: Dict[str, float] = None,
            regime_multipliers_by_ticker: Optional[Dict[str, Dict[str, float]]] = None,
            config: Optional[BacktestConfig] = None,
            mode: str = 'single',
            strategies: Optional[List[Dict[str, Any]]] = None,
            composer_name: str = 'equal_weight',
            ) -> Dict[str, Any]:
        """
        Returns a dictionary with:
            'results_dict' : dict of ticker/COMPOSITE -> {'results':..., 'metrics':...}
            'raw_returns' : pd.Series
            'monte_carlo_results' : optional
            'last_ml_gen' : optional
            'last_orchestrator_regimes' : optional
            'last_orchestrator_raw_returns' : optional
        """
        if config is not None:
            return self.run_with_config(
                strategy=strategy, tickers=tickers, data_dict=data_dict,
                capital=capital, params=params, regimes_dict=regimes_dict,
                benchmark_data=benchmark_data, factor_data=factor_data,
                composite_signal=composite_signal,
                cross_asset_data=cross_asset_data, vix_data=vix_data,
                config=config, mode=mode, strategies=strategies,
                composer_name=composer_name)

        params = dict(params or {})
        tickers = tickers or []
        data_dict = data_dict or {}
        regimes_dict = regimes_dict or {}
        cross_asset_data = cross_asset_data or {}
        orchestrator_strategies = orchestrator_strategies or []
        params.setdefault('risk_free_rate', risk_free_rate)
        params.setdefault('leverage_cost', leverage_cost)
        params.setdefault('cost_pct', 0.001)

        if mode == 'compose':
            if len(tickers) != 1:
                raise ValueError("Composer mode requires exactly one ticker.")
            return self.compose_strategies(
                ticker=tickers[0], data=data_dict[tickers[0]], capital=capital,
                strategies=strategies or [], composer_name=composer_name,
                risk_free_rate=risk_free_rate,
                cost_pct=params.get('cost_pct', 0.001),
            )

        # --- Orchestrator path ---
        if use_orchestrator:
            return self._run_orchestrator_walk_forward(
                tickers, data_dict, capital, params,
                regimes_dict, benchmark_data, composite_signal,
                orchestrator_strategies, orchestrator_lookback,
                orchestrator_max_weight, orchestrator_rebalance_freq,
                orchestrator_window_type,
                mc_checkbox, risk_free_rate, leverage_cost,
                regime_multipliers, max_drawdown_kill)

        # --- Long-Short (merged plugin+legacy; _dispatch falls back to StrategyEngine) ---
        if strategy == 'Long-Short Portfolio':
            return self._run_long_short(
                tickers, data_dict, capital, params,
                regimes_dict, benchmark_data, composite_signal,
                mc_checkbox, risk_free_rate, regime_multipliers,
                leverage_cost, ls_rebalance_freq, max_drawdown_kill)

        # --- Ranking Alpha ---
        if strategy == 'Ranking Alpha':
            if len(tickers) < 2:
                raise ValueError("Ranking Alpha requires at least 2 tickers.")
            if not ((config_module.XGB_AVAILABLE or config_module.LGB_AVAILABLE) and config_module.SKLEARN_AVAILABLE):
                raise ValueError("ML libraries not installed.")

            tune_params = {}
            if ml_tune_checkbox:
                try:
                    tune_params['n_estimators'] = [int(x.strip()) for x in ml_tune_n_estimators.split(',')]
                except Exception as e:
                    logger.warning("Failed to parse tuning param n_estimators: %s", e)
                try:
                    tune_params['max_depth'] = [int(x.strip()) for x in ml_tune_max_depth.split(',')]
                except Exception as e:
                    logger.warning("Failed to parse tuning param max_depth: %s", e)

            rank_gen = RankingAlphaGenerator(
                model_type=ml_model_type,
                n_estimators=ml_n_estimators,
                max_depth=ml_max_depth,
                tune_params=tune_params,
                use_ensemble=use_ensemble,
                ensemble_validation_pct=ensemble_validation_pct,
                ensemble_stability_floor=ensemble_stability_floor,
                ranking_loss_type=ranking_loss_type,
                sector_neutral=sector_neutral,
                purge_window=ml_purge_window,
                embargo_window=ml_embargo_window,
            )
            last_ml_gen = rank_gen

            scores = rank_gen.generate_scores(
                data_dict,
                forward_days=1,
                train_window=ml_train_window,
                test_window=ml_test_window,
                cross_asset=cross_asset_data,
            )

            if scores is None or scores.empty:
                raise ValueError("No scores generated.")

            if use_state_machine:
                processed = []
                for _t in scores.index.get_level_values('ticker').unique():
                    _t_scores = scores.xs(_t, level='ticker')
                    _t_proc = self._apply_state_machine(_t_scores, state_min_hold, state_entry_threshold, state_exit_threshold)
                    _t_proc.index = pd.MultiIndex.from_arrays(
                        [_t_proc.index, [_t] * len(_t_proc)], names=['date', 'ticker'])
                    processed.append(_t_proc)
                scores = pd.concat(processed).sort_index() if processed else scores

            score_df = scores.unstack('ticker').fillna(0.0)
            top_pct = 0.2
            ranking_weighting = params.get('ranking_weighting', 'score')
            weights = pd.DataFrame(0.0, index=score_df.index, columns=score_df.columns)
            for date in score_df.index:
                row = score_df.loc[date]
                row_filt = row[np.abs(row) > ranking_score_threshold]
                if row_filt.empty:
                    continue
                ranks = row_filt.rank()
                n = len(row_filt)
                if n < 2:
                    continue
                top_n = max(1, int(n * top_pct))
                long_t = ranks.nlargest(top_n).index
                short_t = ranks.nsmallest(top_n).index
                if ranking_weighting == 'score':
                    if len(long_t) > 0:
                        long_scores = row_filt[long_t].abs()
                        weights.loc[date, long_t] = long_scores / long_scores.sum()
                    if len(short_t) > 0:
                        short_scores = row_filt[short_t].abs()
                        weights.loc[date, short_t] = -short_scores / short_scores.sum()
                else:
                    if n < 2:
                        weights.loc[date, long_t] = 1.0 / top_n
                    else:
                        weights.loc[date, long_t] = 1.0 / top_n
                        weights.loc[date, short_t] = -1.0 / top_n

            # Apply rebalance frequency to weights
            if rebalance_freq != 'D':
                weights = weights.resample(rebalance_freq).last().reindex(weights.index, method='ffill').fillna(0.0)

            ret_pivot_actual = pd.DataFrame(index=weights.index)
            for ticker in tickers:
                orig_ret = data_dict[ticker]['Returns']
                # Preserve NaNs: zero-filling non-trading dates of a ticker
                # fabricates 0% returns that dilute portfolio return and vol.
                ret_pivot_actual[ticker] = orig_ret.reindex(weights.index)

            # min_count=1 keeps days where at least one held ticker traded;
            # days where every holding lacks data are not portfolio days and
            # are dropped below.
            gross_returns = (weights.shift(1) * ret_pivot_actual).sum(
                axis=1, min_count=1)

            cost_pct = params.get('cost_pct', 0.001)
            # Position at t is weights[t-1] (weights.shift(1)); turnover
            # charged at t is the position change weights[t-1]-weights[t-2].
            weight_changes = weights.shift(1).diff().abs().sum(axis=1).fillna(0)
            weight_changes = weight_changes.reindex(gross_returns.index, fill_value=0)
            net_returns = CostModel.from_cost_pct(cost_pct).net_returns(
                gross_returns, weight_changes)
            net_returns = net_returns.dropna()

            # Deduct leverage cost on excess gross exposure (> 100%)
            gross_exposure = weights.abs().sum(axis=1)
            if leverage_cost > 0:
                net_returns -= (leverage_cost / TRADING_DAYS) * (gross_exposure - 1).clip(lower=0)

            equity_curve = capital * (1 + net_returns).cumprod()
            raw_returns = net_returns.copy()

            # Apply regime multipliers
            if regime_multipliers and regimes_dict:
                regimes_series = _aggregate_regimes(regimes_dict)
                net_returns = self._apply_regime_multipliers(raw_returns, regimes_series, regime_multipliers)
                equity_curve = capital * (1 + net_returns).cumprod()

            net_returns = self._apply_drawdown_kill(net_returns, max_drawdown_kill)
            raw_returns = raw_returns.reindex(net_returns.index, fill_value=0.0)
            raw_returns = self._apply_drawdown_kill(raw_returns, max_drawdown_kill)
            equity_curve = capital * (1 + net_returns).cumprod()

            bench_ret = _extract_benchmark_returns(benchmark_data)
            param_combos = max(1, len(tune_params.get('n_estimators', [])) * len(tune_params.get('max_depth', []))) if ml_tune_checkbox else 1
            n_trials_ra = max(1, len(tickers) * param_combos)
            metrics = AnalyticsEngine.calculate_metrics(
                net_returns, equity_curve, bench_ret,
                risk_free_rate=risk_free_rate, cost_pct=cost_pct,
                n_trials=n_trials_ra,
            )
            annual_turnover_ra = float(weight_changes.sum() * TRADING_DAYS / max(len(weight_changes), 1))
            metrics['annual_turnover'] = annual_turnover_ra
            metrics['annual_cost_drag'] = annual_turnover_ra * cost_pct

            results_dict = {
                'PORTFOLIO': {
                    'results': {
                        'returns': net_returns,
                        'raw_returns': raw_returns,
                        'gross_returns': gross_returns,
                        'equity_curve': equity_curve,
                        'trades': pd.DataFrame(),
                        'signals': weights,
                    },
                    'metrics': metrics,
                }
            }
            return BacktestResult.from_legacy({
                'results_dict': results_dict,
                'raw_returns': raw_returns,
                'last_ml_gen': last_ml_gen,
            })

        # --- ML Alpha ---
        if strategy == 'ML Alpha':
            if not ((config_module.XGB_AVAILABLE or config_module.LGB_AVAILABLE) and config_module.SKLEARN_AVAILABLE):
                raise ValueError("ML libraries not installed.")

            tune_params = {}
            if ml_tune_checkbox:
                try:
                    tune_params['n_estimators'] = [int(x.strip()) for x in ml_tune_n_estimators.split(',')]
                except Exception as e:
                    logger.warning("Failed to parse tuning param n_estimators: %s", e)
                try:
                    tune_params['max_depth'] = [int(x.strip()) for x in ml_tune_max_depth.split(',')]
                except Exception as e:
                    logger.warning("Failed to parse tuning param max_depth: %s", e)

            use_cs = use_cross_sectional and len(tickers) > 1
            results_dict = {}

            if use_cs:
                from ..alpha.ml_generator import MLAlphaGenerator
                ml_gen = MLAlphaGenerator(
                    model_type=ml_model_type,
                    n_estimators=ml_n_estimators,
                    max_depth=ml_max_depth,
                    use_regime_detection=ml_regime_checkbox,
                    n_regimes=ml_n_regimes,
                    vol_scale=ml_vol_scale,
                    vol_window=ml_vol_window,
                    signal_type=ml_signal_type,
                    threshold=ml_threshold,
                    tune_params=tune_params,
                    target_vol=ml_target_vol,
                    purge_window=ml_purge_window,
                    embargo_window=ml_embargo_window,
                    retune_every=ml_retune_every,
                    target_type=target_type,
                    use_ensemble=use_ensemble,
                    ensemble_weighting=ensemble_weighting,
                    ensemble_validation_pct=ensemble_validation_pct,
                    ensemble_stability_floor=ensemble_stability_floor,
                    ensemble_regime_adapt=ensemble_regime_adapt,
                    ensemble_max_correlation=ensemble_max_correlation,
                    ensemble_diversity_force=ensemble_diversity_force,
                    use_cross_sectional=use_cs,
                )
                last_ml_gen = ml_gen
                target_returns_dict = {t: data_dict[t]['Returns'].dropna() for t in tickers if 'Returns' in data_dict[t].columns}
                all_signals = ml_gen.generate_signals_cross_sectional(
                    data_dict,
                    factors=factor_data,
                    vix=vix_data,
                    cross_asset=cross_asset_data,
                    target_returns_dict=target_returns_dict,
                    train_window=ml_train_window,
                    test_window=ml_test_window,
                )
                per_ticker_capital = capital / max(len(tickers), 1)
                for ticker in tickers:
                    df = data_dict[ticker].copy()
                    try:
                        signal = all_signals.xs(ticker, level='ticker')
                    except KeyError:
                        continue
                    if use_state_machine:
                        signal = self._apply_state_machine(signal, state_min_hold, state_entry_threshold, state_exit_threshold)
                    if ml_signal_smoothing > 0:
                        signal = signal.ewm(span=ml_signal_smoothing).mean()
                    df['ml_signal'] = signal.reindex(df.index, method='ffill').fillna(0.0)
                    rd = self._process_single_ticker(ticker, df, per_ticker_capital, 'ML Alpha', params,
                                                     regimes_dict, benchmark_data, factor_data,
                                                     regime_multipliers, leverage_cost,
                                                     use_plugin=False)
                    if rd:
                        results_dict[ticker] = rd
            else:
                per_ticker_capital = capital / max(len(tickers), 1)
                last_ml_gen = None
                for ticker in tickers:
                    from ..alpha.ml_generator import MLAlphaGenerator
                    ml_gen = MLAlphaGenerator(
                        model_type=ml_model_type,
                        n_estimators=ml_n_estimators,
                        max_depth=ml_max_depth,
                        use_regime_detection=ml_regime_checkbox,
                        n_regimes=ml_n_regimes,
                        vol_scale=ml_vol_scale,
                        vol_window=ml_vol_window,
                        signal_type=ml_signal_type,
                        threshold=ml_threshold,
                        tune_params=tune_params,
                        target_vol=ml_target_vol,
                        purge_window=ml_purge_window,
                        embargo_window=ml_embargo_window,
                        retune_every=ml_retune_every,
                        target_type=target_type,
                        use_ensemble=use_ensemble,
                        ensemble_weighting=ensemble_weighting,
                        ensemble_validation_pct=ensemble_validation_pct,
                        ensemble_stability_floor=ensemble_stability_floor,
                        ensemble_regime_adapt=ensemble_regime_adapt,
                        ensemble_max_correlation=ensemble_max_correlation,
                        ensemble_diversity_force=ensemble_diversity_force,
                        use_cross_sectional=use_cs,
                    )
                    df = data_dict[ticker].copy()
                    target_returns = df['Returns'].dropna()
                    if target_returns.empty:
                        continue
                    single_data = {ticker: df}
                    signal = ml_gen.generate_signals(
                        single_data,
                        factors=factor_data,
                        vix=vix_data,
                        cross_asset=cross_asset_data,
                        target_returns=target_returns,
                        train_window=ml_train_window,
                        test_window=ml_test_window,
                    )
                    if use_state_machine:
                        signal = self._apply_state_machine(signal, state_min_hold, state_entry_threshold, state_exit_threshold)
                    if ml_signal_smoothing > 0:
                        signal = signal.ewm(span=ml_signal_smoothing).mean()
                    df['ml_signal'] = signal.reindex(df.index, method='ffill').fillna(0.0)
                    rd = self._process_single_ticker(ticker, df, per_ticker_capital, 'ML Alpha', params,
                                                     regimes_dict, benchmark_data, factor_data,
                                                     regime_multipliers, leverage_cost,
                                                     use_plugin=False)
                    if rd:
                        results_dict[ticker] = rd
                    last_ml_gen = ml_gen

            if not results_dict:
                raise ValueError("No successful backtests for ML Alpha.")

            all_raw = [rd['results'].get('raw_returns', rd['results']['returns']) for rd in results_dict.values()]
            all_signals = [rd['results'].get('signals') for rd in results_dict.values()]
            common_idx = all_raw[0].index
            for r in all_raw[1:]:
                common_idx = common_idx.intersection(r.index)
            aligned_returns = [r.reindex(common_idx, fill_value=0.0) for r in all_raw]
            
            # Proper portfolio: sum of weighted returns, not mean of returns
            # Each ticker has 1/N capital, so portfolio return = sum(returns)
            raw_returns = pd.concat(aligned_returns, axis=1).mean(axis=1)
            raw_returns = self._apply_drawdown_kill(raw_returns, max_drawdown_kill)

            return BacktestResult.from_legacy({
                'results_dict': results_dict,
                'raw_returns': raw_returns,
                'last_ml_gen': last_ml_gen,
            })

        # --- General strategies (Composite Alpha, Buy & Hold, etc.) ---
        plugin = None
        if self._plugin_registry is not None:
            plugin_cls = self._resolve_plugin(strategy)
            if plugin_cls is None:
                known = self._plugin_registry.list_strategies()
                raise ValueError(
                    f"Strategy '{strategy}' not found. Known: {known}")
            plugin = plugin_cls()
            params = self._merge_plugin_config(strategy, plugin, params)

        results_dict = {}
        all_raw = []
        for ticker in tickers:
            df = data_dict[ticker].copy()
            if composite_signal is not None and strategy == 'Composite Alpha':
                df = self._inject_composite_signal(df, ticker, composite_signal)
            ticker_regime_multipliers = (
                (regime_multipliers_by_ticker or {}).get(ticker, regime_multipliers)
            )
            rd = self._process_single_ticker(ticker, df, capital, strategy, params,
                                             regimes_dict, benchmark_data, factor_data,
                                             ticker_regime_multipliers, leverage_cost,
                                             plugin=plugin)
            if rd:
                results_dict[ticker] = rd
                all_raw.append(rd['results'].get('raw_returns', rd['results']['returns']))

        if not results_dict:
            raise ValueError("No successful backtests.")

        common_idx = all_raw[0].index
        for r in all_raw[1:]:
            common_idx = common_idx.intersection(r.index)
        aligned = [r.reindex(common_idx, fill_value=0.0) for r in all_raw]
        raw_returns = pd.concat(aligned, axis=1).mean(axis=1)
        raw_returns = self._apply_drawdown_kill(raw_returns, max_drawdown_kill)
        scaled_returns_list = [
            rd['results']['returns'].reindex(common_idx, fill_value=0.0)
            for rd in results_dict.values()
        ]
        portfolio_returns = pd.concat(scaled_returns_list, axis=1).mean(axis=1)
        portfolio_returns = self._apply_drawdown_kill(portfolio_returns, max_drawdown_kill)

        return BacktestResult.from_legacy({
            'results_dict': results_dict,
            'raw_returns': raw_returns,
            'portfolio_returns': portfolio_returns,
        })

    def run_with_config(self,
                        strategy: str,
                        tickers: List[str],
                        data_dict: Dict[str, pd.DataFrame],
                        capital: float,
                        params: Dict[str, Any] = None,
                        regimes_dict: Dict[str, str] = None,
                        benchmark_data=None,
                        factor_data=None,
                        composite_signal=None,
                        cross_asset_data=None,
                        vix_data=None,
                        config: BacktestConfig = None,
                        mode: str = 'single',
                        strategies: Optional[List[Dict[str, Any]]] = None,
                        composer_name: str = 'equal_weight') -> Dict[str, Any]:
        """Run with parameters bundled in a BacktestConfig.

        This is the compact alternative to the 70-param ``run()`` method.
        All ML/ensemble/risk/ranking parameters come from the config object.
        """
        if config is None:
            config = BacktestConfig()
        return self.run(
            strategy=strategy, tickers=tickers, data_dict=data_dict,
            capital=capital, params=params,
            regimes_dict=regimes_dict, benchmark_data=benchmark_data,
            factor_data=factor_data, composite_signal=composite_signal,
            cross_asset_data=cross_asset_data,
            mode=mode, strategies=strategies, composer_name=composer_name,
            **config.to_kwargs(),
        )

    @staticmethod
    def _apply_drawdown_kill(returns: pd.Series, threshold: float) -> pd.Series:
        return _apply_drawdown_kill(returns, threshold)

    def _process_single_ticker(self, ticker, data, capital, strategy,
                               params, regimes_dict, benchmark_data, factor_data,
                               regime_multipliers=None, leverage_cost=0.0,
                               plugin=None, use_plugin: bool = True):
        if plugin is not None:
            def dispatch(_strategy, _data, _capital, **_params):
                return plugin.run({ticker: _data}, _capital, **_params)
        elif use_plugin:
            def dispatch(_strategy, _data, _capital, **_params):
                return self._dispatch_run_strategy(_strategy, _data, _capital, **_params)
        else:
            def dispatch(_strategy, _data, _capital, **_params):
                return StrategyEngine.run_strategy(_strategy, _data, _capital, **_params)
        return _process_single_ticker(
            ticker, data, capital, strategy, params,
            regimes_dict, benchmark_data, factor_data,
            dispatch,
            regime_multipliers=regime_multipliers,
            leverage_cost=leverage_cost)

    def validate(self, strategy: str, ticker: str, data,
                 params: Optional[Dict[str, Any]] = None,
                 benchmark_returns: Optional[pd.Series] = None,
                 validation_config: Optional[Dict[str, Any]] = None):
        """Run built-in strategy validation on one ticker's data."""
        from ..validation.runner import ValidationRunner
        runner = ValidationRunner(validation_config)
        return runner.validate_builtin(
            strategy, data, params=params,
            benchmark_returns=benchmark_returns)

    def _merge_plugin_config(self, strategy: str, plugin: Any,
                             caller_params: Dict[str, Any]) -> Dict[str, Any]:
        """Load YAML plugin config & merge with caller params, validate against schema."""
        from ..config.plugin_config import load_plugin_config, validate_against_schema
        schema = getattr(plugin, 'params_schema', None)
        if schema is None:
            schema = plugin.get_schema() if hasattr(plugin, 'get_schema') else None
        yaml_params = {}
        internal_name = DISPLAY_TO_INTERNAL.get(
            strategy, strategy.lower().replace(' ', '_'))
        try:
            yaml_params = load_plugin_config(internal_name, schema=None)
        except (FileNotFoundError, IOError):
            pass
        merged = {**yaml_params, **caller_params}
        if schema:
            merged = validate_against_schema(merged, schema)
        return merged

    def _resolve_plugin(self, strategy: str):
        if self._plugin_registry is None:
            return None
        plugin_cls = self._plugin_registry.get_strategy(strategy)
        if plugin_cls is None:
            internal_name = DISPLAY_TO_INTERNAL.get(strategy)
            if internal_name:
                plugin_cls = self._plugin_registry.get_strategy(internal_name)
        return plugin_cls

    @staticmethod
    def _apply_state_machine(signal, min_hold, entry_threshold, exit_threshold):
        positions = []
        current_pos = 0
        bars_held = 0
        for i, s in enumerate(signal):
            if current_pos == 0:
                start_i = max(0, i - min_hold)
                window = signal.iloc[start_i:i]  # EXCLUDE current bar (i) to avoid look-ahead
                if len(window) == min_hold:
                    if (window > entry_threshold).all():
                        current_pos = 1
                        bars_held = 0
                    elif (window < -entry_threshold).all():
                        current_pos = -1
                        bars_held = 0
            else:
                bars_held += 1
                if bars_held >= min_hold and (
                        (current_pos == 1 and s < -exit_threshold) or
                        (current_pos == -1 and s > exit_threshold)):
                    current_pos = 0
                    bars_held = 0
            positions.append(current_pos)
        # Shift by 1 so position at t is based on signal at t-1
        pos_series = pd.Series(positions, index=signal.index, dtype=float).fillna(0)
        return pos_series

    def _run_orchestrator_walk_forward(self, tickers, data_dict, capital, params,
                                       regimes_dict, benchmark_data, composite_signal,
                                       strategies, lookback, max_weight, rebalance_freq,
                                       window_type, mc_checkbox, rf_rate, leverage_cost,
                                       regime_multipliers, max_drawdown_kill: float = 0.0):
        """Full orchestrator walk‑forward logic."""
        # Inject composite signal into copies (runner must stay stateless).
        if composite_signal is not None:
            data_dict = {k: v.copy() for k, v in data_dict.items()}
            for t in tickers:
                if t in data_dict:
                    data_dict[t] = self._inject_composite_signal(data_dict[t], t, composite_signal)

        # Compute daily returns for each strategy on UNIT capital
        strat_returns = pd.DataFrame()
        for strat in strategies:
            try:
                ret_series = self._run_strategy_portfolio(strat, data_dict, 1.0, params,
                                                          composite_signal)
                if ret_series is None or ret_series.empty:
                    continue
                strat_returns[strat] = ret_series
            except ValueError:
                continue
            except Exception:
                continue

        if strat_returns.empty:
            raise ValueError("No valid strategy returns generated.")

        strat_returns = strat_returns.dropna()
        if strat_returns.empty:
            raise ValueError("All strategy returns are NaN after warm‑up.")

        # Degradation handling is applied causally inside the walk-forward
        # loop: each window's kill decision uses only the train tail and
        # zeroes only that window's test rows.

        min_train = lookback + rebalance_freq
        if len(strat_returns) < min_train:
            raise ValueError(f"Not enough data for walk‑forward (need {min_train}, have {len(strat_returns)}).")

        from ..utils.validation import walk_forward_split
        dates = strat_returns.index
        purge_days = params.get('purge_days', 10)
        embargo_days = params.get('embargo_days', 5)
        composite_parts = []
        weights_history = []
        for step, (train_dates, test_dates) in enumerate(walk_forward_split(dates, lookback, rebalance_freq, purge_days, embargo_days)):
            train = strat_returns.loc[train_dates]
            test = strat_returns.loc[test_dates]

            if len(train) < 2 or len(test) == 0:
                continue

            # Degradation kill: decide on the TRAIN tail only (no hindsight),
            # zeroing this window's TEST rows of a degrading strategy.
            monitor_window = 126
            for strat_name in list(train.columns):
                recent = train[strat_name].tail(monitor_window).dropna()
                recent_sharpe = 0.0
                if len(recent) > 60 and recent.mean() < 0:
                    std = recent.std()
                    recent_sharpe = ((recent.mean() * TRADING_DAYS)
                                     / (std * np.sqrt(TRADING_DAYS))) if std > 0 else 0.0
                if recent_sharpe < -0.3:
                    logger.warning("Strategy '%s' degrading on train tail "
                                   "(Sharpe %.2f). Zeroing test window.",
                                   strat_name, recent_sharpe)
                    test.loc[:, strat_name] = 0.0

            orch = StrategyOrchestrator(strategies=train.columns.tolist(),
                                        lookback=lookback,
                                        max_weight=max_weight)
            orch.fit_from_returns(train, 1.0, params, window_type=window_type)
            weights_history.append({'date': test.index[0], 'weights': dict(zip(orch.strategies, orch.weights))})
            composite_parts.append((test.reindex(columns=orch.strategies) * orch.weights).sum(axis=1))

        if not composite_parts:
            raise ValueError("No walk‑forward windows succeeded.")
        composite = pd.concat(composite_parts).groupby(level=0).mean().sort_index()

        # Apply regime multipliers
        composite_raw = composite.copy()
        if regime_multipliers and regimes_dict:
            regimes_series = _aggregate_regimes(regimes_dict)
            composite = self._apply_regime_multipliers(composite_raw, regimes_series, regime_multipliers)

        composite = self._apply_drawdown_kill(composite, max_drawdown_kill)
        composite_raw = self._apply_drawdown_kill(composite_raw, max_drawdown_kill)
        eq_curve = capital * (1 + composite).cumprod()
        bench_ret = _extract_benchmark_returns(benchmark_data)
        if bench_ret is not None:
            bench_ret = bench_ret.reindex(composite.index, fill_value=0)
        metrics = AnalyticsEngine.calculate_metrics(composite, eq_curve, bench_ret,
                                                    risk_free_rate=rf_rate, cost_pct=params.get('cost_pct', 0.0),
                                                    n_trials=max(1, len(tickers)))

        orch_res = {
            'returns': composite,
            'equity_curve': eq_curve,
            'trades': pd.DataFrame(),
            'signals': pd.DataFrame(),
            'raw_returns': composite_raw,
            'weights_history': weights_history,
        }
        results_dict = {'COMPOSITE': {'results': orch_res, 'metrics': metrics}}
        return BacktestResult.from_legacy({
            'results_dict': results_dict,
            'raw_returns': composite_raw,
            'last_orchestrator_regimes': list(regimes_dict.values())[0] if regimes_dict else None,
            'last_orchestrator_raw_returns': composite_raw,
        })

    def _dispatch_run_strategy(self, strategy: str, data, capital: float,
                               ticker: Optional[str] = None, **params):
        """Dispatch to plugin or legacy StrategyEngine."""
        if self._plugin_registry:
            plugin_cls = self._resolve_plugin(strategy)
            if plugin_cls is not None:
                plugin = plugin_cls()
                merged = self._merge_plugin_config(strategy, plugin, params)
                payload = {ticker: data} if ticker is not None else data
                return plugin.run(payload, capital, **merged)
        return StrategyEngine.run_strategy(strategy, data, capital, **params)

    def _run_long_short(self, tickers, data_dict, capital, params,
                        regimes_dict, benchmark_data, composite_signal,
                        mc_checkbox, rf_rate, regime_multipliers,
                        leverage_cost, ls_rebalance_freq='ME',
                        max_drawdown_kill: float = 0.0):
        """Long-short portfolio with regime multipliers applied."""
        params = dict(params)
        params.setdefault('rebalance_freq', ls_rebalance_freq)
        params.setdefault('risk_free_rate', rf_rate)
        params.setdefault('leverage_cost', leverage_cost)
        metrics_cost_pct = params.get('cost_pct', 0.0)
        plugin = None
        if self._plugin_registry is not None:
            plugin_cls = self._resolve_plugin('Long-Short Portfolio')
            if plugin_cls is None:
                known = self._plugin_registry.list_strategies()
                raise ValueError(
                    f"Strategy 'Long-Short Portfolio' not found. Known: {known}")
            plugin = plugin_cls()
            params = self._merge_plugin_config(
                'Long-Short Portfolio', plugin, params)
        elif composite_signal is None:
            raise ValueError("Composite signal required for Long-Short Portfolio.")
        if composite_signal is not None:
            data_dict = {k: v.copy() for k, v in data_dict.items()}
            for t in tickers:
                if t in data_dict:
                    data_dict[t] = self._inject_composite_signal(
                        data_dict[t], t, composite_signal)

        regimes_series = _aggregate_regimes(regimes_dict)
        params['regimes'] = regimes_series
        params['multipliers'] = regime_multipliers if regime_multipliers else {}
        params['benchmark_returns'] = _extract_benchmark_returns(benchmark_data)
        params['beta_neutral'] = params.get('beta_neutral', False)

        if plugin is not None:
            res = plugin.run(data_dict, capital, **params)
        else:
            res = self._dispatch_run_strategy(
                'Long-Short Portfolio', data_dict, capital, **params)
        if not res:
            raise ValueError("Long-Short Portfolio strategy failed.")

        res = dict(res)
        if leverage_cost > 0 and isinstance(res.get('signals'), pd.DataFrame):
            sig = res['signals']
            if 'Signal' not in sig.columns:
                gross = sig.select_dtypes(include='number').abs().sum(axis=1)
                gross = gross.reindex(res['returns'].index).fillna(0.0)
                charge = (leverage_cost / TRADING_DAYS) * (gross - 1.0).clip(lower=0.0)
                res['returns'] = res['returns'] - charge
                res['equity_curve'] = capital * (1 + res['returns']).cumprod()
        raw_returns = res.get('raw_returns', res['returns']).copy()
        if max_drawdown_kill > 0:
            res['returns'] = self._apply_drawdown_kill(
                res['returns'], max_drawdown_kill)
            raw_returns = self._apply_drawdown_kill(
                raw_returns, max_drawdown_kill)
            res['raw_returns'] = raw_returns
            res['equity_curve'] = capital * (1 + res['returns']).cumprod()

        bench_ret = _extract_benchmark_returns(benchmark_data)
        metrics = AnalyticsEngine.calculate_metrics(
            res['returns'], res['equity_curve'], bench_ret,
            signals=res.get('signals'), trades=res.get('trades'),
            risk_free_rate=rf_rate, cost_pct=metrics_cost_pct,
            n_trials=1)

        results_dict = {
            'PORTFOLIO': {'results': res, 'metrics': metrics},
        }
        return BacktestResult.from_legacy({
            'results_dict': results_dict,
            'raw_returns': raw_returns,
        })

    def _run_strategy_portfolio(self, strategy_name, data_dict, capital, params,
                                composite_signal=None):
        """Equal-weighted composite returns for a strategy across all tickers."""
        if strategy_name in ('ML Alpha', 'Ranking Alpha'):
            raise ValueError(f"{strategy_name} cannot be used inside the Orchestrator.")
        if strategy_name == 'Composite Alpha' and composite_signal is None:
            raise ValueError("Composite Alpha requires composite_signal file.")

        if strategy_name == 'Long-Short Portfolio':
            res = self._dispatch_run_strategy(strategy_name, data_dict, capital, **params)
            if res and 'returns' in res:
                return res['returns']
            raise ValueError(f"Strategy {strategy_name} failed.")

        all_returns = []
        for ticker, df in data_dict.items():
            if strategy_name == 'Composite Alpha' and composite_signal is not None:
                df = self._inject_composite_signal(df, ticker, composite_signal)
            res = self._dispatch_run_strategy(
                strategy_name, df, capital, ticker=ticker, **params)
            if res and 'returns' in res:
                all_returns.append(res['returns'])
        if not all_returns:
            raise ValueError("No valid returns.")
        common = all_returns[0].index
        for s in all_returns[1:]:
            common = common.intersection(s.index)
        return pd.concat([s.reindex(common, fill_value=0.0) for s in all_returns], axis=1).mean(axis=1)

    def compose_strategies(
        self,
        ticker: str,
        data: pd.DataFrame,
        capital: float,
        strategies: List[Dict[str, Any]],
        composer_name: str = "equal_weight",
        risk_free_rate: float = 0.0,
        cost_pct: float = 0.001,
    ) -> Dict[str, Any]:
        """Run multiple strategies and compose their signals into a single result.

        Each strategy is run individually via :meth:`run`. The composer plugin
        blends their signals, then the blended signal drives a final backtest.
        """
        if self._plugin_registry is None:
            raise ValueError("Plugin registry required for compose mode.")
        individual_results: Dict[str, Dict[str, Any]] = {}
        all_signals: Dict[str, pd.DataFrame] = {}

        for entry in strategies:
            strat_name = entry.get("strategy", "")
            params = entry.get("params", {})
            if not strat_name:
                continue

            try:
                res = self.run(
                    strategy=strat_name,
                    tickers=[ticker],
                    data_dict={ticker: data.copy()},
                    capital=capital,
                    params={**params, "cost_pct": cost_pct,
                            "risk_free_rate": risk_free_rate},
                    risk_free_rate=risk_free_rate,
                )
            except Exception as e:
                logger.warning("Strategy '%s' failed in composer: %s", strat_name, e)
                continue

            rd = res.get("results_dict", {})
            if ticker not in rd:
                continue
            ticker_res = rd[ticker]
            result_data = ticker_res.get("results", {})
            metrics = ticker_res.get("metrics", {})

            individual_results[strat_name] = {
                "results": result_data,
                "metrics": metrics,
            }

            raw_sig = result_data.get("signals", None)
            if raw_sig is not None:
                if isinstance(raw_sig, pd.Series):
                    sig_df = raw_sig.to_frame(name="Signal")
                elif isinstance(raw_sig, pd.DataFrame):
                    sig_df = raw_sig
                else:
                    sig_df = pd.DataFrame(raw_sig, columns=["Signal"])
                all_signals[strat_name] = sig_df

        if not all_signals:
            raise ValueError("No strategies produced valid signals for composition.")

        composer_cls = self._plugin_registry.get_composer(composer_name)
        if composer_cls is None:
            raise ValueError(f"Composer '{composer_name}' not found in registry.")
        composer = composer_cls()

        data_dict = {ticker: data.copy()}
        composed_signal = composer.compose(data_dict, all_signals)

        df = data.copy()
        signal_series = (composed_signal.iloc[:, 0]
                         if isinstance(composed_signal, pd.DataFrame)
                         else composed_signal)
        pos = signal_series.reindex(df.index, fill_value=0.0).shift(1).fillna(0.0)
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        ret = df[price_col].pct_change().fillna(0)
        gross_ret = pos * ret
        net_ret = CostModel.from_cost_pct(cost_pct).net_returns(
            gross_ret, pos.diff().fillna(0.0).abs())
        eq = capital * (1 + net_ret).cumprod()

        metrics = AnalyticsEngine.calculate_metrics(
            net_ret, eq,
            signals=composed_signal,
            trades=pd.DataFrame(),
            risk_free_rate=risk_free_rate,
            cost_pct=cost_pct,
        )

        return BacktestResult.from_legacy({
            "individual_results": individual_results,
            "composed_signal": composed_signal,
            "composed_returns": net_ret,
            "metrics": metrics,
            "equity_curve": eq,
        })
