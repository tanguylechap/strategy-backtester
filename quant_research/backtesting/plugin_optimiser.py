"""Plugin-aware parameter optimization with schema-driven grid search."""

from __future__ import annotations

import logging
import numpy as np
import pandas as pd
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..core.schema_types import ParamDef
from ..analytics.engine import AnalyticsEngine
from .plugin_runner import PluginBacktestRunner
from ._shared import extract_benchmark_returns as _extract_benchmark_returns

logger = logging.getLogger(__name__)


class OptimizationCancelled(Exception):
    """Raised when a cooperative optimisation run is cancelled."""

    def __init__(self, completed: int, partial_results: Optional[List[Dict[str, Any]]] = None,
                 total: Optional[int] = None):
        self.completed = int(completed)
        self.partial_results = list(partial_results or [])
        self.total = total
        super().__init__(f"Optimisation cancelled after {self.completed} combination(s)")


def param_grid_from_schema(
    schema: List[ParamDef],
    filter_fn: Optional[Callable[[str, Any], bool]] = None,
) -> List[Dict[str, Any]]:
    """Build a full factorial parameter grid from a ParamDef schema.

    Args:
        schema: Plugin's ``params_schema``.
        filter_fn: Optional ``(param_name, value) -> bool`` to reject combos.

    Returns:
        List of param dicts — one per combination.
    """
    combos = ParamDef.grid_from_schema(schema, filter_fn=filter_fn)
    return combos


def _score_result(metrics: Dict[str, Any],
                  metric: str = "sharpe_ratio",
                  turnover_penalty: float = 0.0) -> float:
    """Compute a scalar score from a metrics dict.

    Applies *turnover_penalty* as a fraction subtracted from the raw metric.
    Returns float('-inf') when the metric is missing or non-finite.
    """
    raw = metrics.get(metric)
    if raw is None or not np.isfinite(raw):
        return float('-inf')
    if turnover_penalty > 0:
        ann_to = metrics.get("annual_turnover", 0.0)
        ann_vol = metrics.get("annual_volatility", 1.0)
        if ann_vol > 0:
            raw -= (ann_to * turnover_penalty) / ann_vol
    return float(raw)


class PluginOptimiser:
    """Parameter optimizer that works with the plugin system.

    Uses ``ParamDef`` schemas for grid generation and ``PluginBacktestRunner``
    for strategy execution. Supports single-ticker and multi-ticker (universe)
    grid search, plus walk-forward optimization with purge/embargo windows.
    """

    def __init__(self, runner: Optional[PluginBacktestRunner] = None):
        self.runner = runner or PluginBacktestRunner()

    def grid_search_ticker(
        self,
        strategy: str,
        ticker: str,
        data: pd.DataFrame,
        capital: float = 1_000_000.0,
        schema: Optional[List[ParamDef]] = None,
        param_grid: Optional[List[Dict[str, Any]]] = None,
        filter_fn: Optional[Callable[[str, Any], bool]] = None,
        opt_metric: str = "sharpe_ratio",
        turnover_penalty: float = 0.0,
        risk_free_rate: float = 0.0,
        cost_pct: float = 0.001,
        use_regimes: bool = False,
        regimes_dict: Optional[Dict[str, pd.Series]] = None,
        regime_multipliers: Optional[Dict[str, float]] = None,
        benchmark_data: Optional[pd.DataFrame] = None,
        return_overlay: Optional[Callable[[Dict[str, pd.Series]], pd.Series]] = None,
    ) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
        """Grid search over parameters for a single ticker.

        Args:
            strategy: Display name (e.g. ``"Moving Average Crossover"``).
            ticker: Ticker symbol.
            data: OHLCV DataFrame for *ticker*.
            capital: Starting capital.
            schema: Plugin ParamDef schema (auto-resolved from registry if
                    not given).
            param_grid: Pre-built list of param dicts (if not given, generated
                        from schema).
            filter_fn: ``(param_name, value) -> bool`` to reject combos.
            opt_metric: Metric name to maximize (e.g. ``"sharpe_ratio"``).
            turnover_penalty: Fraction subtracted per turnover unit.
            risk_free_rate: Annual risk-free rate.
            cost_pct: Transaction cost fraction.
            use_regimes: If True, apply regime multipliers.
            regimes_dict: Map ticker -> regime Series.
            regime_multipliers: Map regime label -> multiplier.

        Returns:
            ``(best_params, results_list)`` where each result is a dict with
            keys ``params``, ``metrics``, ``score``.
        """
        # Resolve schema
        if schema is None:
            schema = self._resolve_schema(strategy)

        # Build grid
        if param_grid is None:
            param_grid = param_grid_from_schema(schema or [], filter_fn=filter_fn)

        if not param_grid:
            return None, []

        data_dict = {ticker: data.copy()}

        base_params = {
            "risk_free_rate": risk_free_rate,
            "cost_pct": cost_pct,
        }

        results: List[Dict[str, Any]] = []
        for params in param_grid:
            merged = {**base_params, **params}
            try:
                res = self.runner.run(
                    strategy=strategy,
                    tickers=[ticker],
                    data_dict=data_dict,
                    capital=capital,
                    params=merged,
                    regimes_dict=regimes_dict or {},
                    regime_multipliers=regime_multipliers or {},
                    risk_free_rate=risk_free_rate,
                    benchmark_data=benchmark_data,
                )
            except Exception as e:
                logger.debug("Param combo %s failed: %s", params, e)
                continue

            rd = res.get("results_dict", {})
            if ticker not in rd:
                continue
            metrics = rd[ticker].get("metrics", {})
            if not metrics:
                continue
            if return_overlay is not None:
                try:
                    rres = rd[ticker].get("results", {}) or {}
                    raw = rres.get("raw_returns", rres.get("returns"))
                    scaled = pd.Series(return_overlay({ticker: raw})).dropna()
                    if scaled.empty:
                        continue
                    metrics = AnalyticsEngine.calculate_metrics(
                        scaled, capital * (1 + scaled).cumprod(),
                        benchmark_returns=_extract_benchmark_returns(benchmark_data),
                        risk_free_rate=risk_free_rate, cost_pct=cost_pct,
                    )
                except Exception as exc:
                    logger.debug("Return overlay failed for %s: %s", ticker, exc)
                    continue

            score = _score_result(metrics, opt_metric, turnover_penalty)
            results.append({
                "params": dict(params),
                "metrics": metrics,
                "score": score,
                "deflated_sharpe": metrics.get("deflated_sharpe", None),
            })

        if not results:
            return None, []

        results.sort(key=lambda r: r["score"], reverse=True)
        return results[0]["params"], results

    def grid_search_universe(
        self,
        strategy: str,
        data_dict: Dict[str, pd.DataFrame],
        capital: float = 1_000_000.0,
        schema: Optional[List[ParamDef]] = None,
        param_grid: Optional[List[Dict[str, Any]]] = None,
        filter_fn: Optional[Callable[[str, Any], bool]] = None,
        opt_metric: str = "sharpe_ratio",
        turnover_penalty: float = 0.0,
        risk_free_rate: float = 0.0,
        cost_pct: float = 0.001,
        benchmark_data: Optional[pd.DataFrame] = None,
        min_success_fraction: float = 0.0,
        progress_callback: Optional[Callable[[int, int, Dict[str, Any]], None]] = None,
        cancel_event: Optional[Any] = None,
        return_overlay: Optional[Callable[[Dict[str, pd.Series]], pd.Series]] = None,
    ) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Grid search over parameters across a universe of tickers.

        For each param combo, runs all tickers, equally weights them, and
        scores the portfolio.

        Returns:
            ``(results_list, best_params)`` where each result has ``params``,
            ``metrics`` (portfolio-level), and ``score``.
        """
        if schema is None:
            schema = self._resolve_schema(strategy)
        if param_grid is None:
            param_grid = param_grid_from_schema(schema or [], filter_fn=filter_fn)

        if not param_grid or not data_dict:
            return [], None

        tickers = list(data_dict.keys())
        base_params = {"risk_free_rate": risk_free_rate, "cost_pct": cost_pct}

        results: List[Dict[str, Any]] = []
        total_combos = len(param_grid)
        for combo_index, params in enumerate(param_grid, start=1):
            if cancel_event is not None and cancel_event.is_set():
                raise OptimizationCancelled(combo_index - 1, results, total_combos)
            merged = {**base_params, **params}
            all_returns: List[pd.Series] = []
            returns_by_ticker: Dict[str, pd.Series] = {}
            all_metrics: List[Dict[str, Any]] = []

            for ticker in tickers:
                if cancel_event is not None and cancel_event.is_set():
                    raise OptimizationCancelled(combo_index - 1, results, total_combos)
                dd = {ticker: data_dict[ticker].copy()}
                try:
                    res = self.runner.run(
                        strategy=strategy,
                        tickers=[ticker],
                        data_dict=dd,
                        capital=capital,
                        params=merged,
                        risk_free_rate=risk_free_rate,
                    )
                except Exception as e:
                    logger.debug("Ticker %s failed: %s", ticker, e)
                    continue

                rd = res.get("results_dict", {})
                if ticker not in rd:
                    continue
                r = rd[ticker].get("results")
                m = rd[ticker].get("metrics")
                if r is None or m is None:
                    continue
                raw_ret = r.get("raw_returns", r.get("returns", pd.Series(dtype=float)))
                all_returns.append(raw_ret)
                returns_by_ticker[ticker] = raw_ret
                all_metrics.append(m)

            if not all_returns:
                if progress_callback is not None:
                    progress_callback(combo_index, total_combos, {
                        "best_score": None, "best_params": None,
                        "n_results": len(results),
                    })
                continue
            if (min_success_fraction > 0
                    and len(all_returns) < max(1, int(len(tickers) * min_success_fraction))):
                if progress_callback is not None:
                    progress_callback(combo_index, total_combos, {
                        "best_score": None, "best_params": None,
                        "n_results": len(results),
                    })
                continue

            # Align to common index, equally weight, then optionally apply regime overlay
            if return_overlay is not None:
                try:
                    port_ret = pd.Series(return_overlay(returns_by_ticker)).dropna()
                except Exception as exc:
                    logger.debug("Universe return overlay failed: %s", exc)
                    if progress_callback is not None:
                        progress_callback(combo_index, total_combos, {
                            "best_score": None, "best_params": None,
                            "n_results": len(results),
                        })
                    continue
                if port_ret.empty:
                    continue
            else:
                common_idx = all_returns[0].index
                for sr in all_returns[1:]:
                    common_idx = common_idx.intersection(sr.index)
                aligned = [sr.reindex(common_idx, fill_value=0.0) for sr in all_returns]
                port_ret = pd.concat(aligned, axis=1).mean(axis=1)
            port_eq = capital * (1 + port_ret).cumprod()

            bench_returns = _extract_benchmark_returns(benchmark_data)
            port_metrics = AnalyticsEngine.calculate_metrics(
                port_ret, port_eq, benchmark_returns=bench_returns,
                risk_free_rate=risk_free_rate, cost_pct=cost_pct,
            )
            score = _score_result(port_metrics, opt_metric, turnover_penalty)
            results.append({
                "params": dict(params),
                "metrics": port_metrics,
                "score": score,
                "deflated_sharpe": port_metrics.get("deflated_sharpe", None),
            })
            if progress_callback is not None:
                best = max(results, key=lambda r: r["score"])
                progress_callback(combo_index, total_combos, {
                    "best_score": best.get("score"),
                    "best_params": best.get("params"),
                    "n_results": len(results),
                })

        if not results:
            return [], None

        results.sort(key=lambda r: r["score"], reverse=True)
        return results, results[0]["params"]

    def walk_forward(
        self,
        strategy: str,
        ticker: str,
        data: pd.DataFrame,
        capital: float = 1_000_000.0,
        schema: Optional[List[ParamDef]] = None,
        param_grid: Optional[List[Dict[str, Any]]] = None,
        filter_fn: Optional[Callable[[str, Any], bool]] = None,
        train_window: int = 504,
        test_window: int = 126,
        purge_window: int = 10,
        embargo_window: int = 5,
        opt_metric: str = "sharpe_ratio",
        turnover_penalty: float = 0.0,
        risk_free_rate: float = 0.0,
        cost_pct: float = 0.001,
    ) -> List[Dict[str, Any]]:
        """Walk-forward optimization with purge/embargo windows.

        Splits data chronologically, finds best params on each training
        window, evaluates on the following test window, collects OOS metrics.

        Returns:
            List of window results, each with ``train_start``, ``train_end``,
            ``test_start``, ``test_end``, ``best_params``, ``oos_metrics``,
            ``oos_score``, ``dsr``.
        """
        from ..utils.validation import walk_forward_split

        dates = data.index.unique()
        windows = list(walk_forward_split(
            dates, train_window, test_window,
            purge_window=purge_window, embargo_window=embargo_window,
        ))

        if not windows:
            logger.warning("No walk-forward windows generated.")
            return []

        if schema is None:
            schema = self._resolve_schema(strategy)
        if param_grid is None:
            param_grid = param_grid_from_schema(schema or [], filter_fn=filter_fn)

        window_results: List[Dict[str, Any]] = []
        for train_dates, test_dates in windows:
            train_data = data.loc[train_dates].copy()
            test_data = data.loc[test_dates].copy()

            # Optimize on training window
            train_best, train_results = self.grid_search_ticker(
                strategy=strategy,
                ticker="WF",
                data=train_data,
                capital=capital,
                schema=schema,
                param_grid=param_grid,
                filter_fn=filter_fn,
                opt_metric=opt_metric,
                turnover_penalty=turnover_penalty,
                risk_free_rate=risk_free_rate,
                cost_pct=cost_pct,
            )

            best_params = train_best or {}
            if not best_params and train_results:
                best_dict = max(train_results, key=lambda r: r.get("score", float('-inf')))
                best_params = best_dict.get("params", {})

            # Run on test window with indicator warm-up
            warm_up = pd.concat([train_data.iloc[-purge_window:], test_data])
            dd = {"WF": warm_up.copy()}
            try:
                res = self.runner.run(
                    strategy=strategy,
                    tickers=["WF"],
                    data_dict=dd,
                    capital=capital,
                    params={**best_params, "cost_pct": cost_pct,
                            "risk_free_rate": risk_free_rate},
                    risk_free_rate=risk_free_rate,
                )
            except Exception as e:
                logger.debug("WF test failed: %s", e)
                continue

            rd = res.get("results_dict", {})
            wf_res = rd.get("WF", {})
            oos_metrics = wf_res.get("metrics", {})

            # Metrics computed inside the runner cover the warm-up + test
            # concatenation; ~purge_window in-sample days would contaminate
            # every "out-of-sample" statistic. Re-slice to the test window
            # and rebase the equity curve before scoring.
            wf_returns = wf_res.get("results", {}).get("returns")
            wf_equity = wf_res.get("results", {}).get("equity_curve")
            if wf_returns is not None and not wf_returns.index.equals(test_data.index):
                try:
                    wf_returns = wf_returns.loc[test_dates]
                    if wf_equity is not None:
                        wf_equity = wf_equity.loc[test_dates]
                        if len(wf_equity) > 0 and wf_equity.iloc[0] != 0:
                            wf_equity = wf_equity / wf_equity.iloc[0] * 100.0
                    oos_metrics = AnalyticsEngine.calculate_metrics(
                        wf_returns, wf_equity,
                        risk_free_rate=risk_free_rate)
                except (KeyError, IndexError):
                    pass

            if not oos_metrics:
                continue

            oos_score = _score_result(oos_metrics, opt_metric, turnover_penalty)
            window_results.append({
                "train_start": train_dates[0],
                "train_end": train_dates[-1],
                "test_start": test_dates[0],
                "test_end": test_dates[-1],
                "best_params": best_params,
                "oos_metrics": oos_metrics,
                "oos_score": oos_score,
                "deflated_sharpe": oos_metrics.get("deflated_sharpe", None),
            })

        return window_results

    def _resolve_schema(self, strategy: str) -> Optional[List[ParamDef]]:
        """Look up the plugin's param schema by strategy display name."""
        from ..backtesting.plugin_runner import DISPLAY_TO_INTERNAL
        internal = DISPLAY_TO_INTERNAL.get(strategy)
        if internal is None:
            return None
        plugin_cls = self.runner.registry.get_strategy(internal)
        if plugin_cls is None:
            return None
        schema = getattr(plugin_cls, "params_schema", None)
        return schema
