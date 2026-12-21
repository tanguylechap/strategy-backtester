"""Pure business logic for parameter and multiplier optimisation."""
import itertools
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from ..data.manager import DataManager
from ..strategies.engine import StrategyEngine
from ..analytics.engine import AnalyticsEngine
from ..config.constants import TRADING_DAYS
from .plugin_optimiser import PluginOptimiser
import logging

logger = logging.getLogger(__name__)

class OptimisationRunner:
    """
    Handles grid search, walk‑forward optimisation, and multiplier tuning.
    No UI dependencies – receives all parameters explicitly.
    """

    _OPT_METRIC_KEYS = {
        'Sharpe Ratio': 'sharpe_ratio', 'CAGR': 'cagr', 'Calmar Ratio': 'calmar_ratio',
        'Sortino Ratio': 'sortino_ratio', 'Win Rate': 'win_rate',
    }
    _LEGACY_PRESERVE_COLUMNS = [
        'Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Returns',
        'Log_Returns', 'Dollar_Volume', 'ADV_dollar', 'composite_signal',
    ]

    def __init__(self, optimiser: Optional[PluginOptimiser] = None):
        self._optimiser = optimiser or PluginOptimiser()
        self._ind_cache = {}

    @staticmethod
    def _params_key(params: Dict[str, Any]) -> tuple:
        return tuple(sorted(params.items()))

    @staticmethod
    def _range_values(lo, hi, step) -> list:
        lo, hi, step = float(lo), float(hi), float(step)
        if step <= 0 or hi < lo:
            raise ValueError(
                f"Invalid optimisation range: min={lo}, max={hi}, step={step}")
        if lo.is_integer() and hi.is_integer() and step.is_integer():
            return list(range(int(lo), int(hi) + 1, int(step)))
        vals = []
        val = lo
        while val <= hi + 1e-9:
            vals.append(round(val, 10))
            val += step
        return vals

    @staticmethod
    def _legacy_grid_combos(strategy: str, param_ranges: Dict[str, Any],
                            base_params: Dict[str, Any]):
        if strategy == 'Buy & Hold':
            return None
        p1_values = OptimisationRunner._range_values(
            param_ranges['p1_min'], param_ranges['p1_max'], param_ranges['p1_step'])
        p2_values = OptimisationRunner._range_values(
            param_ranges['p2_min'], param_ranges['p2_max'], param_ranges['p2_step'])
        if not p1_values or not p2_values:
            return None
        three_param_strategies = ('RSI Strategy', 'MACD Crossover')
        if strategy in three_param_strategies:
            p3_values = OptimisationRunner._range_values(
                param_ranges['p3_min'], param_ranges['p3_max'], param_ranges['p3_step'])
            if not p3_values:
                return None
        else:
            p3_values = [None]

        combos = []
        for p1, p2, p3 in itertools.product(p1_values, p2_values, p3_values):
            params = dict(base_params)
            fields: Dict[str, Any] = {}
            if strategy == 'Moving Average Crossover':
                if p1 >= p2:
                    continue
                params.update({'short_ma': p1, 'long_ma': p2})
                fields.update({'param1': p1, 'param2': p2})
            elif strategy == 'RSI Strategy':
                overbought = p3 if p3 is not None else 70
                if p2 >= overbought:
                    continue
                params.update({'rsi_period': p1, 'oversold': p2,
                               'overbought': overbought})
                fields.update({'param1': p1, 'param2': p2, 'param3': p3})
            elif strategy == 'MACD Crossover':
                fast, slow = min(p1, p2), max(p1, p2)
                if fast == slow:
                    continue
                signal_period = p3 if p3 is not None else 9
                params.update({'macd_fast': fast, 'macd_slow': slow,
                               'macd_signal': signal_period})
                fields.update({'param1': fast, 'param2': slow, 'param3': p3})
            elif strategy == 'Mean Reversion (BB)':
                params.update({'bb_period': p1, 'bb_std': p2})
                fields.update({'param1': p1, 'param2': p2})
            elif strategy == 'Momentum':
                params.update({'lookback': p1, 'threshold': p2 / 100.0})
                fields.update({'param1': p1, 'param2': p2})
            else:
                continue
            combos.append((params, fields))
        return combos

    def _prepare_legacy_data(self, data: pd.DataFrame,
                             max_return_cap: float) -> pd.DataFrame:
        cols = [c for c in data.columns if c in self._LEGACY_PRESERVE_COLUMNS]
        base = data[cols].copy()
        if max_return_cap > 0 and 'Returns' in base.columns:
            base['Returns'] = base['Returns'].clip(-max_return_cap, max_return_cap)
        return base

    def _map_legacy_results(self, combos, plugin_results, metric_key: str,
                            include_raw_metric: bool) -> List[Dict[str, Any]]:
        buckets: Dict[tuple, List[Dict[str, Any]]] = {}
        for r in plugin_results:
            key = self._params_key(r.get('params', {}))
            buckets.setdefault(key, []).append(r)
        out = []
        for params, fields in combos:
            bucket = buckets.get(self._params_key(params))
            if not bucket:
                continue
            r = bucket.pop(0)
            metrics = r.get('metrics', {})
            entry = dict(fields)
            entry['metric'] = r.get('score')
            if include_raw_metric:
                entry['raw_metric'] = metrics.get(metric_key)
            entry['metrics'] = metrics
            out.append(entry)
        return out

    def grid_search_ticker(self, data, strategy, param_ranges, indicators,
                           macd_ind_fast, macd_ind_slow, macd_ind_signal,
                           bb_ind_period, bb_ind_std, max_return_cap,
                           capital, commission, slippage, rf_rate,
                           benchmark_returns, opt_metric,
                           score_overlay=None,
                           ) -> Tuple[Optional[Dict], List[Dict]]:
        """
        Runs a grid search over parameter ranges for a single ticker.
        Returns (best_params_dict, all_results_list).
        """
        if strategy == 'Buy & Hold':
            return None, []
        cost_pct = commission + slippage
        base_params = {'cost_pct': cost_pct, 'risk_free_rate': rf_rate}
        combos = self._legacy_grid_combos(strategy, param_ranges, base_params)
        if not combos:
            return None, []

        data_clean = self._prepare_legacy_data(data, max_return_cap)
        metric_key = self._OPT_METRIC_KEYS.get(opt_metric, opt_metric)
        _, plugin_results = self._optimiser.grid_search_ticker(
            strategy=strategy, ticker='OPT', data=data_clean, capital=capital,
            param_grid=[c[0] for c in combos], opt_metric=metric_key,
            turnover_penalty=cost_pct, risk_free_rate=rf_rate,
            cost_pct=cost_pct, benchmark_data=benchmark_returns,
            return_overlay=score_overlay)
        if not plugin_results:
            return None, []

        out = self._map_legacy_results(combos, plugin_results, metric_key,
                                       include_raw_metric=True)
        if not out:
            return None, []
        best = max(out, key=lambda x: x['metric'])
        return best, out

    def grid_search_universe(self, data_dict, strategy, param_ranges, indicators,
                             macd_ind_fast, macd_ind_slow, macd_ind_signal,
                             bb_ind_period, bb_ind_std, max_return_cap,
                             capital, commission, slippage, rf_rate, leverage_cost,
                             top_pct, weighting, stability_filter, min_weight_change,
                             ls_max_weight,
                             use_market_impact, market_impact_coef, max_adv_fraction,
                             benchmark_returns, opt_metric,
                             progress_callback=None, cancel_event=None,
                             score_overlay=None,
                              ) -> Tuple[Dict, List[Dict]]:
        """Grid search across all tickers simultaneously (universe optimisation)."""
        if strategy == 'Buy & Hold' or not data_dict:
            return {}, []
        cost_pct = commission + slippage
        base_params = {
            'cost_pct': cost_pct, 'risk_free_rate': rf_rate,
            'leverage_cost': leverage_cost, 'top_pct': top_pct,
            'weighting': weighting, 'stability_filter': stability_filter,
            'min_weight_change': min_weight_change, 'ls_max_weight': ls_max_weight,
            'use_market_impact': use_market_impact,
            'market_impact_coef': market_impact_coef,
            'max_adv_fraction': max_adv_fraction,
        }
        combos = self._legacy_grid_combos(strategy, param_ranges, base_params)
        if not combos:
            return {}, []

        clean_data = {t: self._prepare_legacy_data(df, max_return_cap)
                      for t, df in data_dict.items()}
        metric_key = self._OPT_METRIC_KEYS.get(opt_metric, opt_metric)
        plugin_results, _ = self._optimiser.grid_search_universe(
            strategy=strategy, data_dict=clean_data, capital=capital,
            param_grid=[c[0] for c in combos], opt_metric=metric_key,
            turnover_penalty=cost_pct, risk_free_rate=rf_rate,
            cost_pct=0.0, benchmark_data=benchmark_returns,
            min_success_fraction=0.5,
            progress_callback=progress_callback, cancel_event=cancel_event,
            return_overlay=score_overlay)
        if not plugin_results:
            return {}, []

        out = self._map_legacy_results(combos, plugin_results, metric_key,
                                       include_raw_metric=False)
        if not out:
            return {}, []
        best = max(out, key=lambda x: x['metric'])
        return best, out

    def optimize_per_ticker_multipliers(
        self,
        raw_returns_by_ticker,
        regimes_by_ticker,
        weights=None,
        mult_grid="0.0,0.5,1.0,1.5,2.0,2.5,3.0",
        capital=1_000_000.0,
        rf_rate=0.0,
        leverage_cost=0.0,
        opt_metric="Sharpe Ratio",
        shrinkage: float = 0.5,
    ) -> Dict:
        """Optimise per-ticker state maps, shrunk toward the shared portfolio map.

        shrinkage=0 -> shared map only
        shrinkage=1 -> raw per-ticker maps
        """
        shrinkage = float(max(0.0, min(1.0, shrinkage)))
        shared_best, shared_train, shared_test, states = self.optimize_portfolio_multipliers(
            raw_returns_by_ticker, regimes_by_ticker, weights=weights,
            mult_grid=mult_grid, capital=capital, rf_rate=rf_rate,
            leverage_cost=leverage_cost, opt_metric=opt_metric,
        )
        if shared_best is None or not states:
            return {}
        shared_map = {s: float(v) for s, v in zip(states, shared_best)}

        tickers = [t for t in raw_returns_by_ticker
                   if t in regimes_by_ticker and raw_returns_by_ticker[t] is not None
                   and regimes_by_ticker[t] is not None]
        raw_clean, reg_clean = {}, {}
        for t in tickers:
            raw = raw_returns_by_ticker[t].copy()
            reg = regimes_by_ticker[t].copy()
            if getattr(raw.index, "tz", None) is not None:
                raw.index = raw.index.tz_localize(None)
            if getattr(reg.index, "tz", None) is not None:
                reg.index = reg.index.tz_localize(None)
            raw.index = pd.to_datetime(raw.index).normalize()
            reg.index = pd.to_datetime(reg.index).normalize()
            raw = raw[~raw.index.duplicated(keep="last")].sort_index()
            reg = reg[~reg.index.duplicated(keep="last")].sort_index()
            raw_clean[t] = raw
            reg_clean[t] = reg.reindex(raw.index, fill_value="Unknown").shift(1).fillna("Unknown")
        common_idx = None
        for raw in raw_clean.values():
            common_idx = raw.index if common_idx is None else common_idx.intersection(raw.index)
        if common_idx is None or len(common_idx) == 0:
            return {}
        common_idx = common_idx.sort_values()
        raw_clean = {t: raw_clean[t].reindex(common_idx).fillna(0.0) for t in tickers}
        reg_clean = {t: reg_clean[t].reindex(common_idx).fillna("Unknown") for t in tickers}
        if weights is None:
            weights = {t: 1.0 / len(tickers) for t in tickers}
        total_w = sum(float(weights.get(t, 0.0)) for t in tickers)
        weights = {t: (float(weights.get(t, 0.0)) / total_w if total_w else 1.0 / len(tickers)) for t in tickers}
        try:
            mult_values = [float(x.strip()) for x in mult_grid.split(",")]
        except Exception:
            mult_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

        purge_days, embargo_days = 10, 5
        n = len(common_idx)
        cutoff = max(int(n * 0.70), 63 + purge_days + embargo_days)
        train_idx = common_idx[:max(0, cutoff - purge_days - embargo_days)]
        test_idx = common_idx[cutoff:]
        rf_d = rf_rate / TRADING_DAYS

        def _metric(sc: pd.Series) -> float:
            if len(sc) == 0:
                return 0.0
            exc = sc - rf_d
            vol = sc.std() * np.sqrt(TRADING_DAYS)
            ann = exc.mean() * TRADING_DAYS
            if opt_metric == "Sharpe Ratio":
                return ann / vol if vol else 0.0
            if opt_metric == "Sortino Ratio":
                downside = np.sqrt(np.mean(np.minimum(exc, 0.0) ** 2)) * np.sqrt(TRADING_DAYS)
                return ann / downside if downside else 0.0
            if opt_metric == "Calmar Ratio":
                cp = (1 + sc).cumprod()
                dd = ((cp - cp.cummax()) / cp.cummax()).min()
                cg = cp.iloc[-1] ** (TRADING_DAYS / len(sc)) - 1
                return cg / abs(dd) if dd != 0 else (np.inf if cg > 0 else 0.0)
            if opt_metric == "CAGR":
                return (1 + sc).prod() ** (TRADING_DAYS / len(sc)) - 1
            return 0.0

        def _scaled_ticker(t: str, combo, indices) -> pd.Series:
            mm = dict(zip(states, combo))
            raw = raw_clean[t].reindex(indices).fillna(0.0)
            reg = reg_clean[t].reindex(indices).fillna("Unknown")
            ms = reg.map(lambda st: float(mm.get(st, 1.0))).astype(float).fillna(1.0)
            out = raw * ms
            if leverage_cost > 0:
                out = out - (leverage_cost / TRADING_DAYS) * (ms - 1.0).clip(lower=0.0)
            return out

        local_maps: Dict[str, Dict[str, float]] = {}
        for t in tickers:
            best_val = -np.inf
            best_combo = list(shared_best)
            for combo in itertools.product(*([mult_values] * len(states))):
                value = _metric(_scaled_ticker(t, combo, train_idx))
                if value > best_val:
                    best_val, best_combo = value, combo
            local_maps[t] = {s: float(v) for s, v in zip(states, best_combo)}

        final_maps: Dict[str, Dict[str, float]] = {}
        for t in tickers:
            final_maps[t] = {
                s: (1.0 - shrinkage) * shared_map[s] + shrinkage * local_maps[t][s]
                for s in states
            }

        def _portfolio(indices) -> pd.Series:
            out = pd.Series(0.0, index=indices)
            for t in tickers:
                out = out + weights[t] * _scaled_ticker(
                    t, [final_maps[t][s] for s in states], indices
                )
            return out

        train_sc = _portfolio(train_idx)
        test_sc = _portfolio(test_idx)
        return {
            "states": states,
            "shared_combo": shared_best,
            "shared_multipliers": shared_map,
            "local_ticker_multipliers": local_maps,
            "ticker_multipliers": final_maps,
            "shrinkage": shrinkage,
            "shared_train_value": shared_train,
            "shared_test_value": shared_test,
            "train_value": _metric(train_sc),
            "test_value": _metric(test_sc),
        }

    def optimize_portfolio_multipliers(
        self,
        raw_returns_by_ticker,
        regimes_by_ticker,
        weights=None,
        mult_grid="0.0,0.5,1.0,1.5,2.0,2.5,3.0",
        capital=1_000_000.0,
        rf_rate=0.0,
        leverage_cost=0.0,
        opt_metric="Sharpe Ratio",
    ):
        """Optimise one shared state->multiplier map across per-ticker regimes.

        Each ticker has its own regime timeline, but a single multiplier map is
        chosen to maximise the combined portfolio score. Regimes are shifted
        one day so the state known at t's close scales t+1.
        """
        tickers = [t for t in raw_returns_by_ticker
                   if t in regimes_by_ticker and raw_returns_by_ticker[t] is not None
                   and regimes_by_ticker[t] is not None]
        if not tickers:
            return None, None, None, []
        raw_clean, reg_clean = {}, {}
        for t in tickers:
            raw = raw_returns_by_ticker[t].copy()
            reg = regimes_by_ticker[t].copy()
            if getattr(raw.index, "tz", None) is not None:
                raw.index = raw.index.tz_localize(None)
            if getattr(reg.index, "tz", None) is not None:
                reg.index = reg.index.tz_localize(None)
            raw.index = pd.to_datetime(raw.index).normalize()
            reg.index = pd.to_datetime(reg.index).normalize()
            raw = raw[~raw.index.duplicated(keep="last")].sort_index()
            reg = reg[~reg.index.duplicated(keep="last")].sort_index()
            raw_clean[t] = raw
            reg_clean[t] = reg.reindex(raw.index, fill_value="Unknown").shift(1).fillna("Unknown")

        common_idx = None
        for raw in raw_clean.values():
            common_idx = raw.index if common_idx is None else common_idx.intersection(raw.index)
        if common_idx is None or len(common_idx) == 0:
            return None, None, None, []
        common_idx = common_idx.sort_values()
        raw_clean = {t: raw_clean[t].reindex(common_idx).fillna(0.0) for t in tickers}
        reg_clean = {t: reg_clean[t].reindex(common_idx).fillna("Unknown") for t in tickers}

        if weights is None:
            weights = {t: 1.0 / len(tickers) for t in tickers}
        total_w = sum(float(weights.get(t, 0.0)) for t in tickers)
        if total_w == 0:
            weights = {t: 1.0 / len(tickers) for t in tickers}
        else:
            weights = {t: float(weights.get(t, 0.0)) / total_w for t in tickers}

        all_states = set()
        for reg in reg_clean.values():
            all_states.update(r for r in reg.unique() if pd.notna(r) and r != "Unknown")
        unique_regimes = sorted(
            all_states,
            key=lambda s: (0, int(str(s).split()[-1])) if str(s).startswith("State ") else (1, str(s)),
        )
        if not unique_regimes:
            return None, None, None, []

        try:
            mult_values = [float(x.strip()) for x in mult_grid.split(",")]
        except Exception:
            mult_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

        purge_days, embargo_days = 10, 5
        n = len(common_idx)
        cutoff = max(int(n * 0.70), 63 + purge_days + embargo_days)
        rf_d = rf_rate / TRADING_DAYS

        def _score(indices, combo):
            mult_map = dict(zip(unique_regimes, combo))
            port = pd.Series(0.0, index=indices)
            lev = pd.Series(0.0, index=indices)
            for t in tickers:
                raw = raw_clean[t].reindex(indices).fillna(0.0)
                reg = reg_clean[t].reindex(indices).fillna("Unknown")
                mseries = reg.map(lambda s: float(mult_map.get(s, 1.0))).astype(float).fillna(1.0)
                port = port + weights[t] * raw * mseries
                if leverage_cost > 0:
                    lev = lev + weights[t] * (leverage_cost / TRADING_DAYS) * (mseries - 1.0).clip(lower=0.0)
            sc = port - lev
            exc = sc - rf_d
            vol = sc.std() * np.sqrt(TRADING_DAYS)
            ann = exc.mean() * TRADING_DAYS
            if opt_metric == "Sharpe Ratio":
                return ann / vol if vol else 0.0
            if opt_metric == "Sortino Ratio":
                downside = np.sqrt(np.mean(np.minimum(exc, 0.0) ** 2)) * np.sqrt(TRADING_DAYS)
                return ann / downside if downside else 0.0
            if opt_metric == "Calmar Ratio":
                cp = (1 + sc).cumprod()
                dd = ((cp - cp.cummax()) / cp.cummax()).min()
                cg = cp.iloc[-1] ** (TRADING_DAYS / len(sc)) - 1
                return cg / abs(dd) if dd != 0 else (np.inf if cg > 0 else 0.0)
            if opt_metric == "CAGR":
                return (1 + sc).prod() ** (TRADING_DAYS / len(sc)) - 1
            return 0.0

        train_idx = common_idx[:max(0, cutoff - purge_days - embargo_days)]
        test_idx = common_idx[cutoff:]
        if len(train_idx) == 0:
            return None, None, None, unique_regimes
        best_val = -np.inf
        best_combo = None
        for combo in itertools.product(*([mult_values] * len(unique_regimes))):
            val = _score(train_idx, combo)
            if val > best_val:
                best_val, best_combo = val, combo
        if best_combo is None:
            return None, None, None, unique_regimes
        test_val = _score(test_idx, best_combo) if len(test_idx) else 0.0
        return list(best_combo), best_val, test_val, unique_regimes

    def run_walk_forward(self, data, strategy, param_ranges, indicators,
                         macd_ind_fast, macd_ind_slow, macd_ind_signal,
                         bb_ind_period, bb_ind_std, max_return_cap,
                         capital, commission, slippage, rf_rate,
                         benchmark_returns, opt_metric,
                         wf_train_years, wf_test_months,
                         regime_checkbox, benchmark_regimes,
                         ) -> Dict[str, Any]:
        """Walk‑forward optimisation. Returns a dict with 'metrics', 'formatted_metrics', 'n_windows'."""
        self._ind_cache = {}  # Clear cache at start
        train_days = int(wf_train_years * TRADING_DAYS)
        test_days = int(wf_test_months * 21)
        if len(data) < train_days + test_days:
            return {}

        oos_metrics = []
        start = 0
        while start + train_days + test_days <= len(data):
            t_end = start + train_days
            p_end = t_end + test_days
            td = data.iloc[start:t_end].copy()
            test_data = data.iloc[t_end:p_end].copy()

            if benchmark_returns is not None and not benchmark_returns.empty:
                if isinstance(benchmark_returns, pd.DataFrame) and 'Returns' in benchmark_returns.columns:
                    # reindex-with-NaN: partial benchmark coverage must not
                    # raise (strict .loc) or fabricate zeros.
                    tb = benchmark_returns['Returns'].reindex(td.index)
                elif isinstance(benchmark_returns, pd.Series):
                    tb = benchmark_returns.reindex(td.index)
                else:
                    tb = None
            else:
                tb = None
            best, _ = self.grid_search_ticker(td, strategy, param_ranges, indicators,
                                              macd_ind_fast, macd_ind_slow, macd_ind_signal,
                                              bb_ind_period, bb_ind_std, max_return_cap,
                                              capital, commission, slippage, rf_rate,
                                              tb, opt_metric)
            if best is None:
                start += test_days
                continue

            # Regime info (for logging only, no filtering to avoid survivorship bias)
            if regime_checkbox and benchmark_regimes is not None:
                train_regimes = benchmark_regimes.reindex(td.index, method='ffill')
                if not train_regimes.empty:
                    dominant_regime = train_regimes.value_counts().idxmax()
                    logger.info("Dominant regime in train window: %s", dominant_regime)

            # Re-run on test slice with best params
            cost_pct = commission + slippage
            params = {'cost_pct': cost_pct, 'risk_free_rate': rf_rate}
            if strategy == 'Moving Average Crossover':
                params.update({'short_ma': int(best['param1']), 'long_ma': int(best['param2'])})
            elif strategy == 'RSI Strategy':
                params.update({'rsi_period': int(best['param1']), 'oversold': int(best['param2']),
                               'overbought': int(best.get('param3', 70))})
            elif strategy == 'MACD Crossover':
                params.update({'macd_fast': int(best['param1']), 'macd_slow': int(best['param2']),
                               'macd_signal': int(best.get('param3', 9))})
            elif strategy == 'Mean Reversion (BB)':
                params.update({'bb_period': int(best['param1']), 'bb_std': float(best['param2'])})
            elif strategy == 'Momentum':
                params.update({'lookback': int(best['param1']), 'threshold': float(best['param2']) / 100.0})

            base_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Returns',
                         'Log_Returns', 'Dollar_Volume', 'ADV_dollar']
            test_clean = test_data[[c for c in test_data.columns if c in base_cols]].copy()
            mf = params.get('macd_fast', macd_ind_fast)
            ms = params.get('macd_slow', macd_ind_slow)
            msig = params.get('macd_signal', macd_ind_signal)
            bp = params.get('bb_period', bb_ind_period)
            bs = params.get('bb_std', bb_ind_std)
            # Warm-up: prepend training data so indicators have history
            warmup_lookback = max(ms * 2, bp * 2, 250)
            warm_start = max(0, t_end - warmup_lookback)
            warmup_data = data.iloc[warm_start:t_end].copy()
            if not warmup_data.empty:
                warmup_clean = warmup_data[[c for c in warmup_data.columns if c in base_cols]]
                test_clean = pd.concat([warmup_clean, test_clean])
            if not hasattr(self, '_ind_cache'):
                self._ind_cache = {}
            window_id = (data.index[0], data.index[-1], len(data))
            ind_key = ('wf', mf, ms, msig, bp, bs, tuple(indicators),
                       max_return_cap, warmup_lookback, t_end, window_id)
            if ind_key not in self._ind_cache:
                base_cols = ['Open', 'High', 'Low', 'Close', 'Adj Close', 'Volume', 'Returns',
                             'Log_Returns', 'Dollar_Volume', 'ADV_dollar']
                base = test_data[[c for c in test_data.columns if c in base_cols]].copy()
                warm_start = max(0, t_end - warmup_lookback)
                warmup = data.iloc[warm_start:t_end].copy()
                if not warmup.empty:
                    warmup = warmup[[c for c in warmup.columns if c in base_cols]]
                    base = pd.concat([warmup, base])
                if max_return_cap > 0 and 'Returns' in base.columns:
                    base['Returns'] = base['Returns'].clip(-max_return_cap, max_return_cap)
                self._ind_cache[ind_key] = DataManager.add_indicators(
                    base, indicators,
                    macd_fast=mf, macd_slow=ms, macd_signal=msig,
                    bb_period=bp, bb_std=bs, verbose=False)
            test_clean = self._ind_cache[ind_key].copy()
            test_clean = test_clean.loc[test_data.index]
            if strategy == 'RSI Strategy' and 'RSI' in test_clean.columns:
                test_clean = test_clean.drop(columns=['RSI'])

            res = StrategyEngine.run_strategy(strategy, test_clean, capital, **params)
            if not res:
                start += test_days
                continue

            sr = res['returns'].copy()
            if hasattr(sr.index, 'tz') and sr.index.tz is not None:
                sr.index = sr.index.tz_localize(None)
            bench_test = None
            if benchmark_returns is not None and not benchmark_returns.empty:
                if isinstance(benchmark_returns, pd.DataFrame) and 'Returns' in benchmark_returns.columns:
                    br = benchmark_returns['Returns'].copy()
                elif isinstance(benchmark_returns, pd.Series):
                    br = benchmark_returns.copy()
                else:
                    br = None
                if br is not None:
                    if hasattr(br.index, 'tz') and br.index.tz is not None:
                        br.index = br.index.tz_localize(None)
                    # Reindex WITHOUT zero-filling: fabricated zero benchmark
                    # returns would corrupt alpha/beta and relative metrics.
                    bench_test = br.reindex(sr.index)

            mets = AnalyticsEngine.calculate_metrics(sr, res['equity_curve'], bench_test,
                                                     risk_free_rate=rf_rate)
            oos_metrics.append(mets)
            start += test_days

        if not oos_metrics:
            return {}

        avg = {}
        for m in oos_metrics:
            for k, v in m.items():
                if isinstance(v, (int, float, np.integer, np.floating)) and k != 'profit_factor':
                    avg.setdefault(k, []).append(v)
        avg = {k: float(np.mean(v)) for k, v in avg.items()}
        gp = sum(m.get('gross_profit', 0) for m in oos_metrics)
        gl = sum(m.get('gross_loss', 0) for m in oos_metrics)
        avg['profit_factor'] = (gp / gl) if gl > 0 else (float('inf') if gp > 0 else 0.0)

        return {
            'metrics': avg,
            'formatted_metrics': AnalyticsEngine.format_metrics(avg),
            'n_windows': len(oos_metrics),
        }

    def optimize_multipliers(self, raw_returns, regimes, mult_grid, capital,
                             rf_rate, leverage_cost, opt_metric,
                             ) -> Tuple[List[float], float, float]:
        """
        Brute‑force multiplier optimisation on a 70/30 train/test split.
        Returns (best_combo, train_value, test_value).
        """
        self._ind_cache = {}  # Clear cache at start
        regimes = regimes.copy()
        raw_rets = raw_returns.copy()
        # A regime dated t is known at t's close and scales the next return.
        # Fill the first shifted value explicitly: reindex fill_value does not
        # replace NaN introduced by shift(), which otherwise becomes a phantom
        # extra "state" in the multiplier grid.
        regimes = regimes.shift(1).fillna('Unknown')
        # timezone stripping and alignment
        if hasattr(raw_rets.index, 'tz') and raw_rets.index.tz is not None:
            raw_rets.index = raw_rets.index.tz_localize(None)
        if hasattr(regimes.index, 'tz') and regimes.index.tz is not None:
            regimes.index = regimes.index.tz_localize(None)
        raw_rets.index = pd.to_datetime(raw_rets.index).normalize()
        regimes.index = pd.to_datetime(regimes.index).normalize()
        raw_rets = raw_rets[~raw_rets.index.duplicated(keep='last')]
        regimes = regimes[~regimes.index.duplicated(keep='last')]

        common_idx = raw_rets.index.intersection(regimes.index)
        if len(common_idx) == 0:
            return None, None, None
        raw_rets = raw_rets.loc[common_idx]
        regimes = regimes.loc[common_idx]

        reg_aligned = regimes.reindex(raw_rets.index, fill_value='Unknown')
        unique_regimes = sorted(
            [r for r in reg_aligned.unique() if pd.notna(r) and r != 'Unknown'],
            key=lambda s: (0, int(str(s).split()[-1])) if str(s).startswith('State ') else (1, str(s)),
        )
        if not unique_regimes:
            return None, None, None

        try:
            mult_values = [float(x.strip()) for x in mult_grid.split(',')]
        except Exception:
            mult_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

        purge_days = 10
        embargo_days = 5
        cutoff = max(int(len(raw_rets) * 0.70), 63 + purge_days + embargo_days)
        train_rets = raw_rets.iloc[:cutoff - purge_days - embargo_days]
        train_regs = reg_aligned.iloc[:cutoff - purge_days - embargo_days]
        test_rets = raw_rets.iloc[cutoff:]
        test_regs = reg_aligned.iloc[cutoff:]

        best_val = -np.inf
        best_combo = None
        rf_d = rf_rate / TRADING_DAYS

        def _score(rets, regs, combo):
            ms = pd.Series(1.0, index=rets.index)
            for state, mult in zip(unique_regimes, combo):
                ms[regs == state] = mult
            sc = rets * ms
            if leverage_cost > 0:
                sc = sc - (leverage_cost / TRADING_DAYS) * (ms - 1).clip(lower=0)
            exc = sc - rf_d
            vol = sc.std() * np.sqrt(TRADING_DAYS)
            ann = exc.mean() * TRADING_DAYS
            if opt_metric == 'Sharpe Ratio':
                return ann / vol if vol else 0.0
            elif opt_metric == 'Sortino Ratio':
                downside = np.sqrt(np.mean(np.minimum(exc, 0.0) ** 2)) * np.sqrt(TRADING_DAYS)
                return ann / downside if downside else 0.0
            elif opt_metric == 'Calmar Ratio':
                cp = (1 + sc).cumprod()
                dd = ((cp - cp.cummax()) / cp.cummax()).min()
                cg = cp.iloc[-1] ** (TRADING_DAYS / len(sc)) - 1
                return cg / abs(dd) if dd != 0 else (np.inf if cg > 0 else 0.0)
            elif opt_metric == 'CAGR':
                return (1 + sc).prod() ** (TRADING_DAYS / len(sc)) - 1
            return 0.0

        for combo in itertools.product(*([mult_values] * len(unique_regimes))):
            val = _score(train_rets, train_regs, combo)
            if val > best_val:
                best_val, best_combo = val, combo

        if best_combo is None:
            return None, None, None
        test_val = _score(test_rets, test_regs, best_combo)
        return list(best_combo), best_val, test_val