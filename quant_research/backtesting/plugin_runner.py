"""Backtest runner using PluginRegistry for strategy dispatch."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Any

from ..core.registry import PluginRegistry, get_registry
from ..analytics.engine import AnalyticsEngine
from ..strategies.engine import StrategyEngine
from ..strategies.registry import StrategyType
from .. import config
from ..execution.costs import CostModel
from ._shared import (
    extract_benchmark_returns,
    aggregate_regimes,
    apply_drawdown_kill,
    apply_regime_multipliers,
    inject_composite_signal,
    process_single_ticker,
)
from .config import BacktestConfig
from .result import BacktestResult

# Map display names (used by UI) to internal names (used by registry)
DISPLAY_TO_INTERNAL: Dict[str, str] = {s.display: s.internal for s in StrategyType}

logger = logging.getLogger(__name__)


class PluginBacktestRunner:
    """Backtest runner that dispatches strategy execution through PluginRegistry.

    Handles general strategies (BuyHold, MA, RSI, MeanRev, Momentum, MACD,
    Composite, Long-Short) via the plugin system. Falls back to the legacy
    BacktestRunner for special cases (ML Alpha, Ranking Alpha, Orchestrator).
    """

    def __init__(self, registry: Optional[PluginRegistry] = None):
        self.registry = registry or get_registry()

    def _merge_plugin_config(self, strategy: str, plugin: Any,
                              caller_params: Dict[str, Any]) -> Dict[str, Any]:
        """Load YAML plugin config & merge with caller params, validate against schema."""
        from ..config.plugin_config import load_plugin_config, validate_against_schema
        schema = getattr(plugin, 'params_schema', None)
        if schema is None:
            schema = plugin.get_schema() if hasattr(plugin, 'get_schema') else None
        yaml_params = {}
        internal_name = DISPLAY_TO_INTERNAL.get(strategy, strategy.lower().replace(' ', '_'))
        try:
            yaml_params = load_plugin_config(internal_name, schema=None)
        except (FileNotFoundError, IOError):
            pass
        merged = {**yaml_params, **caller_params}
        if schema:
            merged = validate_against_schema(merged, schema)
        return merged

    def run(self,
            *,
            strategy: str = "",
            tickers: List[str],
            data_dict: Dict[str, pd.DataFrame],
            capital: float,
            params: Dict[str, Any] = None,
            regimes_dict: Dict[str, str] = None,
            benchmark_data: Optional[pd.DataFrame] = None,
            factor_data: Optional[pd.DataFrame] = None,
            composite_signal: Optional[pd.DataFrame] = None,
            cross_asset_data: Dict[str, pd.Series] = None,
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
            use_expanding_window: bool = False,
            target_type: str = 'vol_adj_21d',
            ranking_loss_type: str = 'spearman',
            ranking_score_threshold: float = 0.0,
            sector_neutral: bool = True,
            rebalance_freq: str = 'W',
            ls_rebalance_freq: str = 'ME',
            use_orchestrator: bool = False,
            orchestrator_strategies: List[str] = None,
            orchestrator_lookback: int = 252,
            orchestrator_max_weight: float = 0.4,
            orchestrator_rebalance_freq: int = 63,
            orchestrator_window_type: str = 'expanding',
            mc_checkbox: bool = False,
            risk_free_rate: float = 0.0,
            leverage_cost: float = 0.0,
            max_drawdown_kill: float = 0.0,
            regime_multipliers: Dict[str, float] = None,
            mode: str = 'single',
            strategies: Optional[List[Dict[str, Any]]] = None,
            composer_name: str = 'equal_weight',
            ) -> Dict[str, Any]:

        params = params or {}
        regimes_dict = regimes_dict or {}
        cross_asset_data = cross_asset_data or {}
        orchestrator_strategies = orchestrator_strategies or []

        # ── Composer mode: blend multiple strategies via a composer plugin ──
        if mode == 'compose':
            if len(tickers) != 1:
                raise ValueError("Composer mode requires exactly one ticker.")
            data = data_dict[tickers[0]]
            return self.compose_strategies(
                ticker=tickers[0],
                data=data,
                capital=capital,
                strategies=strategies or [],
                composer_name=composer_name,
                risk_free_rate=risk_free_rate,
                cost_pct=params.get('cost_pct', 0.001),
            )

        # ── Special cases that need the full legacy BacktestRunner ──
        special_cases = ('ML Alpha', 'Ranking Alpha')
        if strategy in special_cases or use_orchestrator:
            from .runner import BacktestRunner
            br = BacktestRunner()
            _cfg = BacktestConfig.from_kwargs(
                ml_model_type=ml_model_type, ml_n_estimators=ml_n_estimators,
                ml_max_depth=ml_max_depth,
                ml_train_window=ml_train_window, ml_test_window=ml_test_window,
                ml_purge_window=ml_purge_window,
                ml_embargo_window=ml_embargo_window,
                ml_regime_checkbox=ml_regime_checkbox,
                ml_n_regimes=ml_n_regimes, ml_vol_scale=ml_vol_scale,
                ml_vol_window=ml_vol_window,
                ml_signal_type=ml_signal_type, ml_threshold=ml_threshold,
                ml_tune_checkbox=ml_tune_checkbox,
                ml_tune_n_estimators=ml_tune_n_estimators,
                ml_tune_max_depth=ml_tune_max_depth,
                ml_retune_every=ml_retune_every,
                ml_signal_smoothing=ml_signal_smoothing,
                ml_target_vol=ml_target_vol,
                use_ensemble=use_ensemble,
                ensemble_weighting=ensemble_weighting,
                ensemble_validation_pct=ensemble_validation_pct,
                ensemble_stability_floor=ensemble_stability_floor,
                ensemble_regime_adapt=ensemble_regime_adapt,
                ensemble_max_correlation=ensemble_max_correlation,
                ensemble_diversity_force=ensemble_diversity_force,
                use_cross_sectional=use_cross_sectional,
                use_state_machine=use_state_machine,
                state_min_hold=state_min_hold,
                state_entry_threshold=state_entry_threshold,
                state_exit_threshold=state_exit_threshold,
                use_expanding_window=use_expanding_window,
                target_type=target_type,
                ranking_loss_type=ranking_loss_type,
                ranking_score_threshold=ranking_score_threshold,
                sector_neutral=sector_neutral,
                rebalance_freq=rebalance_freq,
                ls_rebalance_freq=ls_rebalance_freq,
                use_orchestrator=use_orchestrator,
                orchestrator_strategies=orchestrator_strategies,
                orchestrator_lookback=orchestrator_lookback,
                orchestrator_max_weight=orchestrator_max_weight,
                orchestrator_rebalance_freq=orchestrator_rebalance_freq,
                orchestrator_window_type=orchestrator_window_type,
                mc_checkbox=mc_checkbox,
                risk_free_rate=risk_free_rate,
                leverage_cost=leverage_cost,
                max_drawdown_kill=max_drawdown_kill,
                regime_multipliers=regime_multipliers,
            )
            return br.run_with_config(
                strategy=strategy, tickers=tickers, data_dict=data_dict,
                capital=capital, params=params,
                regimes_dict=regimes_dict, benchmark_data=benchmark_data,
                factor_data=factor_data, composite_signal=composite_signal,
                cross_asset_data=cross_asset_data,
                config=_cfg,
            )

        # ── Plugin-backed dispatch ──
        plugin_cls = self.registry.get_strategy(strategy)
        if plugin_cls is None:
            internal_name = DISPLAY_TO_INTERNAL.get(strategy)
            if internal_name:
                plugin_cls = self.registry.get_strategy(internal_name)
        if plugin_cls is None:
            known = self.registry.list_strategies()
            raise ValueError(f"Strategy '{strategy}' not found. Known: {known}")
        plugin = plugin_cls()

        # Merge YAML config params with caller params, then validate against schema
        merged_params = self._merge_plugin_config(strategy, plugin, params)

        is_multi_ticker = (strategy == 'Long-Short Portfolio')
        results_dict: Dict[str, Dict] = {}
        all_raw_returns: List[pd.Series] = []

        # ── Long-Short (multi-ticker) ──
        if is_multi_ticker:
            self._prepare_multi_ticker_data(data_dict, composite_signal)
            regimes_series = aggregate_regimes(regimes_dict)
            ls_specific = {
                'regimes': regimes_series,
                'multipliers': regime_multipliers if regime_multipliers else {},
                'benchmark_returns': extract_benchmark_returns(benchmark_data),
                'beta_neutral': params.get('beta_neutral', False),
                'optimization_objective': params.get('optimization_objective', 'sharpe'),
            }
            merged_params.update(ls_specific)
            res = plugin.run(data_dict, capital, **merged_params)
            if not res:
                raise ValueError(f"Strategy '{strategy}' failed.")

            bench_ret = extract_benchmark_returns(benchmark_data)
            metrics = AnalyticsEngine.calculate_metrics(
                res['returns'], res['equity_curve'], bench_ret,
                signals=res.get('signals'), trades=res.get('trades'),
                risk_free_rate=risk_free_rate,
                cost_pct=params.get('cost_pct', 0.0),
                n_trials=1)

            results_dict['PORTFOLIO'] = {'results': res, 'metrics': metrics}
            raw_returns = res.get('raw_returns', res['returns'])

        # ── Single-ticker strategies ──
        else:
            for ticker in tickers:
                df = data_dict[ticker].copy()
                if composite_signal is not None and strategy == 'Composite Alpha':
                    df = inject_composite_signal(df, ticker, composite_signal)

                rd = self._process_single_ticker(
                    ticker, df, capital, strategy, merged_params,
                    plugin, regimes_dict, benchmark_data, factor_data,
                    regime_multipliers, leverage_cost)
                if rd:
                    results_dict[ticker] = rd
                    all_raw_returns.append(
                        rd['results'].get('raw_returns', rd['results']['returns']))

            if not results_dict:
                raise ValueError("No successful backtests.")

            common_idx = all_raw_returns[0].index
            for r in all_raw_returns[1:]:
                common_idx = common_idx.intersection(r.index)
            aligned = [r.reindex(common_idx, fill_value=0.0) for r in all_raw_returns]
            raw_returns = pd.concat(aligned, axis=1).mean(axis=1)

        raw_returns = apply_drawdown_kill(raw_returns, max_drawdown_kill)

        return BacktestResult.from_legacy({
            'results_dict': results_dict,
            'raw_returns': raw_returns,
        })

    def _process_single_ticker(self, ticker, data, capital, strategy,
                               params, plugin, regimes_dict, benchmark_data,
                               factor_data, regime_multipliers=None,
                               leverage_cost=0.0):
        def _plugin_dispatch(_strategy, _data, _capital, **_params):
            return plugin.run({ticker: _data}, _capital, **_params)

        return process_single_ticker(
            ticker, data, capital, strategy, params,
            regimes_dict, benchmark_data, factor_data,
            _plugin_dispatch,
            regime_multipliers=regime_multipliers,
            leverage_cost=leverage_cost)

    @staticmethod
    def _prepare_multi_ticker_data(data_dict, composite_signal):
        """Inject composite_signal into all tickers for long-short strategies."""
        if composite_signal is None:
            return
        for t in list(data_dict.keys()):
            data_dict[t] = inject_composite_signal(data_dict[t], t, composite_signal)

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

        Args:
            ticker: Ticker symbol.
            data: OHLCV DataFrame.
            capital: Starting capital.
            strategies: List of dicts with keys ``strategy`` (display name)
                and ``params`` (param dict).
            composer_name: Internal name of the composer plugin
                (default ``"equal_weight"``).
            risk_free_rate: Annual risk-free rate.
            cost_pct: Transaction cost fraction.

        Returns:
            Dict with keys ``individual_results``, ``composed_signal``,
            ``composed_returns``, ``metrics``, ``equity_curve``, ``trades``.
        """
        # 1. Run each strategy individually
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

        # 2. Look up and use composer plugin
        composer_cls = self.registry.get_composer(composer_name)
        if composer_cls is None:
            raise ValueError(f"Composer '{composer_name}' not found in registry.")
        composer = composer_cls()

        data_dict = {ticker: data.copy()}
        composed_signal = composer.compose(data_dict, all_signals)

        # 3. Run a simple signal-following backtest on the composed signal
        df = data.copy()
        signal_series = composed_signal.iloc[:, 0] if isinstance(composed_signal, pd.DataFrame) else composed_signal
        pos = signal_series.reindex(df.index, fill_value=0.0).shift(1).fillna(0.0)
        price_col = "Adj Close" if "Adj Close" in df.columns else "Close"
        ret = df[price_col].pct_change().fillna(0)
        gross_ret = pos * ret
        net_ret = CostModel.from_cost_pct(cost_pct).net_returns(
            gross_ret, pos.diff().abs())
        eq = capital * (1 + net_ret).cumprod()

        metrics = AnalyticsEngine.calculate_metrics(
            net_ret, eq,
            signals=composed_signal,
            trades=pd.DataFrame(),  # simplified — no trade list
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
