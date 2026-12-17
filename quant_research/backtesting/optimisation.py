"""Pure business logic for parameter and multiplier optimisation."""
import itertools
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from ..data.manager import DataManager
from ..strategies.engine import StrategyEngine
from ..analytics.engine import AnalyticsEngine
from ..config.constants import TRADING_DAYS
from .. import config
import logging

logger = logging.getLogger(__name__)

class OptimisationRunner:
    """
    Handles grid search, walk‑forward optimisation, and multiplier tuning.
    No UI dependencies – receives all parameters explicitly.
    """

    def grid_search_ticker(self, data, strategy, param_ranges, indicators,
                           macd_ind_fast, macd_ind_slow, macd_ind_signal,
                           bb_ind_period, bb_ind_std, max_return_cap,
                           capital, commission, slippage, rf_rate,
                           benchmark_returns, opt_metric,
                           ) -> Tuple[Optional[Dict], List[Dict]]:
        """
        Runs a grid search over parameter ranges for a single ticker.
        Returns (best_params_dict, all_results_list).
        """
        if strategy == 'Buy & Hold':
            return None, []

        p1_values = list(range(param_ranges['p1_min'], param_ranges['p1_max'] + 1, param_ranges['p1_step']))
        p2_values = list(range(param_ranges['p2_min'], param_ranges['p2_max'] + 1, param_ranges['p2_step']))
        if not p1_values or not p2_values:
            return None, []

        three_param_strategies = ['RSI Strategy', 'MACD Crossover']
        if strategy in three_param_strategies:
            p3_values = list(range(param_ranges['p3_min'], param_ranges['p3_max'] + 1, param_ranges['p3_step']))
            if not p3_values:
                return None, []
        else:
            p3_values = [None]

        results = []
        for p1, p2, p3 in itertools.product(p1_values, p2_values, p3_values):
            params = {'cost_pct': commission + slippage, 'risk_free_rate': rf_rate}
            # Build strategy-specific parameters
            if strategy == 'Moving Average Crossover':
                if p1 >= p2:
                    continue
                params.update({'short_ma': p1, 'long_ma': p2})
            elif strategy == 'RSI Strategy':
                overbought = p3 if p3 is not None else 70
                if p2 >= overbought:
                    continue
                params.update({'rsi_period': p1, 'oversold': p2, 'overbought': overbought})
            elif strategy == 'MACD Crossover':
                fast = min(p1, p2)
                slow = max(p1, p2)
                if fast == slow:
                    continue
                signal = p3 if p3 is not None else 9
                params.update({'macd_fast': fast, 'macd_slow': slow, 'macd_signal': signal})
                p1, p2 = fast, slow
            elif strategy == 'Mean Reversion (BB)':
                params.update({'bb_period': p1, 'bb_std': p2})
            elif strategy == 'Momentum':
                params.update({'lookback': p1, 'threshold': p2 / 100.0})
            else:
                continue

            # Prepare clean data with indicators
            preserve_columns = ['Open', 'High', 'Low', 'Close', 'Adj Close',
                                'Volume', 'Returns', 'Log_Returns', 'Dollar_Volume', 'ADV_dollar',
                                'composite_signal']
            data_clean = data[[col for col in data.columns if col in preserve_columns]].copy()
            if max_return_cap > 0 and 'Returns' in data_clean.columns:
                data_clean['Returns'] = data_clean['Returns'].clip(-max_return_cap, max_return_cap)

            # Determine indicator parameters
            if strategy == 'MACD Crossover':
                mf, ms, msig = p1, p2, (p3 if p3 is not None else macd_ind_signal)
                bp, bs = bb_ind_period, bb_ind_std
            elif strategy == 'Mean Reversion (BB)':
                mf, ms, msig = macd_ind_fast, macd_ind_slow, macd_ind_signal
                bp, bs = p1, p2
            else:
                mf, ms, msig = macd_ind_fast, macd_ind_slow, macd_ind_signal
                bp, bs = bb_ind_period, bb_ind_std

            if not hasattr(self, '_ind_cache'):
                self._ind_cache = {}
            # Window identity must be part of the key: without it the first
            # window's indicator frame is reused for every later window.
            window_id = (data.index[0], data.index[-1], len(data))
            ind_key = (mf, ms, msig, bp, bs, tuple(indicators), max_return_cap,
                       window_id)
            # Evict oldest entries if cache grows too large
            if len(self._ind_cache) > 100:
                keys_to_remove = list(self._ind_cache.keys())[:50]
                for k in keys_to_remove:
                    del self._ind_cache[k]
            if ind_key not in self._ind_cache:
                base = data[[col for col in data.columns if col in preserve_columns]].copy()
                if max_return_cap > 0 and 'Returns' in base.columns:
                    base['Returns'] = base['Returns'].clip(-max_return_cap, max_return_cap)
                self._ind_cache[ind_key] = DataManager.add_indicators(
                    base, indicators,
                    macd_fast=mf, macd_slow=ms, macd_signal=msig,
                    bb_period=bp, bb_std=bs, verbose=False)
            data_clean = self._ind_cache[ind_key].copy()
            if strategy == 'RSI Strategy' and 'RSI' in data_clean.columns:
                data_clean = data_clean.drop(columns=['RSI'])

            res = StrategyEngine.run_strategy(strategy, data_clean, capital, **params)
            if not res:
                continue

            bench = benchmark_returns
            mets = AnalyticsEngine.calculate_metrics(
                res['returns'], res['equity_curve'], bench,
                signals=res.get('signals'),
                risk_free_rate=rf_rate, cost_pct=params.get('cost_pct', 0.0))

            key_map = {
                'Sharpe Ratio': 'sharpe_ratio', 'CAGR': 'cagr', 'Calmar Ratio': 'calmar_ratio',
                'Sortino Ratio': 'sortino_ratio', 'Win Rate': 'win_rate',
            }
            metric_key = key_map[opt_metric]
            metric_value = mets.get(metric_key)
            if metric_value is None or not np.isfinite(metric_value):
                continue

            # turnover penalty
            ann_to = mets.get('annual_turnover', 0)
            cost = params.get('cost_pct', 0)
            turnover_penalty = 0.0
            if ann_to > 0 and cost > 0:
                ann_vol = mets.get('annual_volatility', 0.15)
                if ann_vol > 0:
                    turnover_penalty = (ann_to * cost) / ann_vol
            cost_adjusted_metric = metric_value - turnover_penalty

            entry = {'param1': p1, 'param2': p2, 'metric': cost_adjusted_metric, 'raw_metric': metric_value, 'metrics': mets}
            if strategy in three_param_strategies:
                entry['param3'] = p3
            results.append(entry)

        if not results:
            return None, []
        best = max(results, key=lambda x: x['metric'])
        return best, results

    def grid_search_universe(self, data_dict, strategy, param_ranges, indicators,
                             macd_ind_fast, macd_ind_slow, macd_ind_signal,
                             bb_ind_period, bb_ind_std, max_return_cap,
                             capital, commission, slippage, rf_rate, leverage_cost,
                             top_pct, weighting, stability_filter, min_weight_change,
                             ls_max_weight, optimize_weights, cov_window,
                             use_market_impact, market_impact_coef, max_adv_fraction,
                             benchmark_returns, opt_metric,
                              ) -> Tuple[Dict, List[Dict]]:
        """Grid search across all tickers simultaneously (universe optimisation)."""
        if strategy == 'Buy & Hold' or not data_dict:
            return {}, []

        p1_vals = list(range(param_ranges['p1_min'], param_ranges['p1_max']+1, param_ranges['p1_step']))
        p2_vals = list(range(param_ranges['p2_min'], param_ranges['p2_max']+1, param_ranges['p2_step']))
        if not p1_vals or not p2_vals:
            return {}, []

        three_param_strategies = ['RSI Strategy', 'MACD Crossover']
        if strategy in three_param_strategies:
            p3_vals = list(range(param_ranges['p3_min'], param_ranges['p3_max']+1, param_ranges['p3_step']))
            if not p3_vals:
                return {}, []
        else:
            p3_vals = [None]

        tickers = list(data_dict.keys())
        if benchmark_returns is not None and not benchmark_returns.empty:
            if isinstance(benchmark_returns, pd.DataFrame) and 'Returns' in benchmark_returns.columns:
                bench_returns_series = benchmark_returns['Returns']
            elif isinstance(benchmark_returns, pd.Series):
                bench_returns_series = benchmark_returns
            else:
                bench_returns_series = None
        else:
            bench_returns_series = None

        key_map = {
            'Sharpe Ratio': 'sharpe_ratio', 'CAGR': 'cagr', 'Calmar Ratio': 'calmar_ratio',
            'Sortino Ratio': 'sortino_ratio', 'Win Rate': 'win_rate',
        }
        metric_key = key_map[opt_metric]

        results = []
        for p1, p2, p3 in itertools.product(p1_vals, p2_vals, p3_vals):
            params = {
                'cost_pct': commission + slippage, 'risk_free_rate': rf_rate,
                'leverage_cost': leverage_cost, 'top_pct': top_pct, 'weighting': weighting,
                'stability_filter': stability_filter, 'min_weight_change': min_weight_change,
                'ls_max_weight': ls_max_weight, 'optimize_weights': optimize_weights,
                'cov_window': cov_window, 'use_market_impact': use_market_impact,
                'market_impact_coef': market_impact_coef, 'max_adv_fraction': max_adv_fraction,
            }
            # strategy-specific
            if strategy == 'Moving Average Crossover':
                params.update({'short_ma': p1, 'long_ma': p2})
            elif strategy == 'RSI Strategy':
                overbought = p3 if p3 is not None else 70
                params.update({'rsi_period': p1, 'oversold': p2, 'overbought': overbought})
            elif strategy == 'MACD Crossover':
                fast = min(p1, p2); slow = max(p1, p2)
                if fast == slow: continue
                sig = p3 if p3 is not None else 9
                params.update({'macd_fast': fast, 'macd_slow': slow, 'macd_signal': sig})
                p1, p2 = fast, slow
            elif strategy == 'Mean Reversion (BB)':
                params.update({'bb_period': p1, 'bb_std': p2})
            elif strategy == 'Momentum':
                params.update({'lookback': p1, 'threshold': p2 / 100.0})
            else:
                continue

            all_rets = []
            common_idx = None
            for ticker in tickers:
                df_raw = data_dict[ticker].copy()
                # drop indicator columns
                ind_cols = [c for c in df_raw.columns if any(x in c for x in ['RSI','MACD','BB','ATR','SMA','EMA','VWAP','OBV'])]
                df_clean = df_raw.drop(columns=ind_cols, errors='ignore')
                if max_return_cap > 0 and 'Returns' in df_clean.columns:
                    df_clean['Returns'] = df_clean['Returns'].clip(-max_return_cap, max_return_cap)

                # indicator params
                if strategy == 'MACD Crossover':
                    mf, ms, msig = p1, p2, (p3 if p3 is not None else macd_ind_signal)
                    bp, bs = bb_ind_period, bb_ind_std
                elif strategy == 'Mean Reversion (BB)':
                    mf, ms, msig = macd_ind_fast, macd_ind_slow, macd_ind_signal
                    bp, bs = p1, p2
                else:
                    mf, ms, msig = macd_ind_fast, macd_ind_slow, macd_ind_signal
                    bp, bs = bb_ind_period, bb_ind_std

                if not hasattr(self, '_ind_cache'):
                    self._ind_cache = {}
                window_id = (data_dict[ticker].index[0],
                             data_dict[ticker].index[-1],
                             len(data_dict[ticker]))
                ind_key = (ticker, mf, ms, msig, bp, bs, tuple(indicators),
                           max_return_cap, window_id)
                if ind_key not in self._ind_cache:
                    raw = data_dict[ticker].copy()
                    drop_cols = [c for c in raw.columns if any(x in c for x in ['RSI','MACD','BB','ATR','SMA','EMA','VWAP','OBV'])]
                    base = raw.drop(columns=drop_cols, errors='ignore')
                    if max_return_cap > 0 and 'Returns' in base.columns:
                        base['Returns'] = base['Returns'].clip(-max_return_cap, max_return_cap)
                    self._ind_cache[ind_key] = DataManager.add_indicators(
                        base, indicators,
                        macd_fast=mf, macd_slow=ms, macd_signal=msig,
                        bb_period=bp, bb_std=bs, verbose=False)
                df_clean = self._ind_cache[ind_key].copy()
                if strategy == 'RSI Strategy' and 'RSI' in df_clean.columns:
                    df_clean = df_clean.drop(columns=['RSI'])

                res = StrategyEngine.run_strategy(strategy, df_clean, capital, **params)
                if res and 'returns' in res:
                    ret = res['returns'].copy()
                    if hasattr(ret.index, 'tz') and ret.index.tz is not None:
                        ret.index = ret.index.tz_localize(None)
                    if common_idx is None:
                        common_idx = ret.index
                    else:
                        common_idx = common_idx.intersection(ret.index)
                    all_rets.append(ret)
            min_tickers = max(1, int(len(tickers) * 0.5))
            if len(all_rets) < min_tickers:
                continue

            aligned = [r.reindex(common_idx, fill_value=0.0) for r in all_rets]
            port_ret = sum(aligned) / len(aligned)
            eq = capital * (1 + port_ret).cumprod()
            mets = AnalyticsEngine.calculate_metrics(port_ret, eq, bench_returns_series, risk_free_rate=rf_rate)
            metric_value = mets.get(metric_key)
            if metric_value is None or not np.isfinite(metric_value):
                continue

            ann_to = mets.get('annual_turnover', 0)
            cost_pct = commission + slippage
            turnover_penalty = 0.0
            if ann_to > 0 and cost_pct > 0:
                ann_vol = mets.get('annual_volatility', 0.15)
                if ann_vol > 0:
                    turnover_penalty = (ann_to * cost_pct) / ann_vol
            metric_value -= turnover_penalty
            entry = {'param1': p1, 'param2': p2, 'metric': metric_value, 'metrics': mets}
            if strategy in three_param_strategies:
                entry['param3'] = p3
            results.append(entry)

        if not results:
            return {}, []
        best = max(results, key=lambda x: x['metric'])
        return best, results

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
        unique_regimes = [r for r in reg_aligned.unique() if r != 'Unknown']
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
            exc = sc - rf_d
            vol = sc.std() * np.sqrt(TRADING_DAYS)
            ann = exc.mean() * TRADING_DAYS
            if opt_metric == 'Sharpe Ratio':
                return ann / vol if vol else 0.0
            elif opt_metric == 'Sortino Ratio':
                dv = exc[exc < 0].std() * np.sqrt(TRADING_DAYS)
                return ann / dv if dv else 0.0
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