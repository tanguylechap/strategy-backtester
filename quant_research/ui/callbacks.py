"""ui/callbacks.py — Side-effects: fetch, run, export, cache. — split from ui/notebook.py (Phase 2)."""
import logging
import os
import traceback
import itertools
from datetime import datetime
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

import ipywidgets as widgets
try:
    from IPython.display import display, HTML, clear_output
except ImportError:
    display = print
    HTML = str
    clear_output = lambda: None
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..data.manager import DataManager
from ..analytics.engine import AnalyticsEngine, RiskAnalytics
from .. import config
from ..utils import strip_timezone



class CallbacksMixin:
    """Side-effects: fetch, run, export, cache."""

    # =====================================================================
    #  DATA FETCHING
    # =====================================================================
    def fetch_data(self, _btn):
        with self.output:
            clear_output()
            if hasattr(self, 'data_dict') and self.data_dict:
                print(f"🧹 Clearing {len(self.data_dict)} old tickers from memory...")
                for key in list(self.data_dict.keys()):
                    if key in self.data_dict:
                        del self.data_dict[key]
                self.data_dict.clear()
                self.data_dict = {}
            self.results = None
            self.metrics = None
            self.results_dict = None
            self.raw_returns = None
            self.monte_carlo_results = None
            self.optimization_results = None
            self.benchmark_regimes = None
            self.regimes = None
            self.regimes_dict = {}
            self.last_orchestrator_regimes = None
            self.last_orchestrator_raw_returns = None
            self.data = None
            if hasattr(self, 'benchmark_data'):
                self.benchmark_data = pd.DataFrame()
            if hasattr(self, 'vix_data'):
                self.vix_data = None
            if hasattr(self, 'factor_data'):
                self.factor_data = pd.DataFrame()
            if hasattr(self, 'cross_asset_data'):
                self.cross_asset_data = {}
            if hasattr(self, 'composite_signal'):
                self.composite_signal = None
            import gc
            gc.collect()
            print("   ✓ Memory cleared")

            self.progress.value = 10
            self.status_label.value = '⏳ Fetching data…'
            start_str = self._date_to_str(self.start_date.value)
            end_str = self._date_to_str(self.end_date.value)

            if start_str is None or end_str is None:
                print("❌ Please set start and end dates.")
                self.progress.value = 0
                self.status_label.value = '❌ Invalid dates'
                return

            start_dt = pd.to_datetime(start_str)
            end_dt = pd.to_datetime(end_str)
            if start_dt >= end_dt:
                print("❌ Start date must be before end date.")
                self.progress.value = 0
                self.status_label.value = '❌ Invalid dates'
                return
            if (end_dt - start_dt).days < 252:
                print(f"⚠️ Date range is only {(end_dt - start_dt).days} days. "
                      f"Most strategies need at least 252 days (1 year). "
                      f"ML strategies need 2–4 years minimum.")

            tickers = self._get_ticker_list()
            if not tickers:
                print("❌ No valid tickers entered.")
                self.progress.value = 0
                return
            print(f"📋 Parsed tickers: {', '.join(tickers)}")

            max_t = self.max_tickers.value
            if len(tickers) > max_t:
                print(f"⚠️ Limiting to {max_t} tickers (out of {len(tickers)}).")
                tickers = tickers[:max_t]

            print(f"📥 Fetching {len(tickers)} ticker(s): {', '.join(tickers)}")
            print(f"📅 Range: {start_str} → {end_str}")

            data_dict = {}
            failed = []

            _indicators = list(self.indicators_select.value)
            _macd_fast = self.macd_ind_fast.value
            _macd_slow = self.macd_ind_slow.value
            _macd_signal = self.macd_ind_signal.value
            _bb_period = self.bb_ind_period.value
            _bb_std = self.bb_ind_std.value
            _max_ret_cap = self.max_return_cap.value / 100.0

            raw_data_dict = {}

            def _fetch_and_compute(t):
                df = DataManager.fetch_stock_data(t, start_str, end_str, True, False, max_return_cap=_max_ret_cap)
                if df is not None and not df.empty:
                    raw_data_dict[t] = df.copy()
                    df = DataManager.add_indicators(df, _indicators, macd_fast=_macd_fast, macd_slow=_macd_slow,
                                                    macd_signal=_macd_signal, bb_period=_bb_period, bb_std=_bb_std, verbose=False)
                return df

            with ThreadPoolExecutor(max_workers=min(8, len(tickers))) as executor:
                futures = {executor.submit(_fetch_and_compute, t): t for t in tickers}
                done = 0
                for future in as_completed(futures):
                    ticker = futures[future]
                    try:
                        df = future.result()
                        if df is not None and not df.empty:
                            data_dict[ticker] = df
                        else:
                            print(f"⚠️ No data for {ticker}.")
                            failed.append(ticker)
                    except Exception as e:
                        print(f"❌ Error fetching {ticker}: {e}")
                        failed.append(ticker)
                    done += 1
                    self.progress.value = 10 + int(70 * done / len(tickers))
                    self.status_label.value = f'⏳ Fetching {ticker} ({done}/{len(tickers)})…'

            print("✓ Ticker fetching completed.")
            self.progress.value = 80

            if not data_dict:
                print("❌ No data fetched.")
                self.progress.value = 0
                self.status_label.value = '❌ Fetch failed'
                return

            self.data_dict = data_dict
            self.raw_data_dict = raw_data_dict
            if len(data_dict) == 1:
                self.data = data_dict[next(iter(data_dict))]
            else:
                self.data = None

            ticker_list = list(self.data_dict.keys())
            self.opt_ticker_dropdown.options = ticker_list
            self.opt_ticker_dropdown.value = ticker_list[0] if ticker_list else None

            bmark = self.benchmark_ticker_input.value.upper().strip()
            try:
                self.benchmark_data = DataManager.fetch_benchmark_data(bmark, start_str, end_str, verbose=False,
                                                                        max_return_cap=self.max_return_cap.value / 100.0)
            except Exception as e:
                self.benchmark_data = pd.DataFrame()
                print(f"⚠️ Benchmark fetch failed: {e}")
            if self.benchmark_data.empty:
                print(f"⚠️ Benchmark ({bmark}) not available.")
            self._hmm_cache_key = None
            self.regimes = None
            print("✓ Benchmark fetched.")

            try:
                self.factor_data = DataManager.fetch_french_factors(start_str, end_str)
            except Exception as e:
                self.factor_data = pd.DataFrame()
                print(f"⚠️ French factors fetch failed: {e}")
            print("✓ French factors fetched.")

            try:
                self.vix_data = DataManager.fetch_vix_data(start_str, end_str, verbose=False,
                                                           max_return_cap=self.max_return_cap.value / 100.0)
                if self.vix_data is None or self.vix_data.empty:
                    self.vix_data = None
                    print("ℹ️ VIX data not available – tail dependence will be skipped.")
            except Exception as e:
                self.vix_data = None
                print(f"ℹ️ VIX fetch failed: {e}")
            print("✓ VIX fetched.")

            self.cross_asset_data = {}
            if hasattr(self, 'use_cross_assets') and self.use_cross_assets.value:
                print("📡 Fetching cross‑asset features...")
                try:
                    vix_data = self.vix_data if self.vix_data is not None and not self.vix_data.empty else DataManager.fetch_index_data('^VIX', start_str, end_str, verbose=False, max_return_cap=self.max_return_cap.value / 100.0)
                    if vix_data is not None and not vix_data.empty:
                        self.cross_asset_data['vix'] = vix_data['Returns'].rename('VIX_ret')
                        self.vix_data = vix_data
                        print(f"   ✓ VIX: {len(vix_data)} days")
                except Exception as e:
                    print(f"   ⚠️ VIX: {e}")
                try:
                    tnx_data = DataManager.fetch_index_data('^TNX', start_str, end_str, verbose=False, max_return_cap=self.max_return_cap.value / 100.0)
                    if tnx_data is not None and not tnx_data.empty:
                        self.cross_asset_data['tnx'] = tnx_data['Adj Close'].rename('TNX')
                        self.cross_asset_data['tnx_change'] = tnx_data['Returns'].rename('TNX_chg')
                        print(f"   ✓ TNX: {len(tnx_data)} days")
                except Exception as e:
                    print(f"   ⚠️ TNX: {e}")
                try:
                    gld_data = DataManager.fetch_stock_data('GLD', start_str, end_str, verbose=False, max_return_cap=self.max_return_cap.value / 100.0)
                    if gld_data is not None and not gld_data.empty:
                        self.cross_asset_data['gld_ret'] = gld_data['Returns'].rename('GLD_ret')
                        self.cross_asset_data['gld_vol'] = gld_data['Returns'].rolling(20, min_periods=5).std().rename('GLD_vol')
                        print(f"   ✓ GLD: {len(gld_data)} days")
                except Exception as e:
                    print(f"   ⚠️ GLD: {e}")
                try:
                    dx_data = DataManager.fetch_index_data('DX-Y.NYB', start_str, end_str, verbose=False, max_return_cap=self.max_return_cap.value / 100.0)
                    if dx_data is not None and not dx_data.empty:
                        self.cross_asset_data['dx_ret'] = dx_data['Returns'].rename('DX_ret')
                        print(f"   ✓ DX-Y.NYB: {len(dx_data)} days")
                except Exception as e:
                    print(f"   ⚠️ DX-Y.NYB: {e}")
                print(f"✅ Cross‑asset data loaded: {list(self.cross_asset_data.keys())}")
            print("✓ Cross‑asset fetch done.")

            signal_path = '../data/processed/composite_signal.parquet'
            if os.path.exists(signal_path):
                try:
                    self.composite_signal = pd.read_parquet(signal_path)
                    print(f"✅ Composite signal loaded  shape={self.composite_signal.shape}")
                except Exception as e:
                    self.composite_signal = None
                    print(f"⚠️ Could not load composite signal: {e}")
            else:
                self.composite_signal = None
                print("ℹ️ No composite signal file found (optional).")

            self.progress.value = 100
            first = next(iter(data_dict))
            first_df = data_dict[first]
            print(f"\n✅ {len(data_dict)} ticker(s) loaded.  First: {first}  ({len(first_df)} days)")
            if len(data_dict) > 1:
                common_start = max(df.index[0] for df in data_dict.values())
                common_end = min(df.index[-1] for df in data_dict.values())
                print(f"   📅 Common date range: {common_start.date()} → {common_end.date()}  ({len(pd.date_range(common_start, common_end))} days)")
                if common_start > pd.Timestamp(self.start_date.value):
                    print(f"   ⚠️  Effective backtest start is {common_start.date()} (later than requested)")
            else:
                print(f"   Range: {self.data.index[0].date()} → {self.data.index[-1].date()}")
            if not self.benchmark_data.empty:
                print(f"   Benchmark ({bmark}): {len(self.benchmark_data)} days")
            if failed:
                print(f"⚠️ Failed: {', '.join(failed)}")
            self.status_label.value = f'✅ {len(data_dict)} ticker(s) ready'
            print("✅ Data fetch complete.")

    # =====================================================================
    #  REGIME COMPUTATION
    # =====================================================================
    def _compute_regimes(self, tickers: List[str]) -> Tuple[Dict, str]:
        regimes_dict = {}
        method = getattr(self, 'regime_method', None)
        method = method.value if method is not None else 'volatility'
        if not (hasattr(self, 'regime_checkbox') and self.regime_checkbox.value):
            return regimes_dict, method
        if self.benchmark_data is None or self.benchmark_data.empty:
            print("ℹ️ No benchmark data – regime analysis disabled.")
            return regimes_dict, method
        bench_ret = self.benchmark_data.get('Returns').dropna() if self.benchmark_data is not None and 'Returns' in self.benchmark_data.columns else None
        print(f"\n📈 Computing regimes  method={method.upper()}")
        if method == 'hmm':
            min_req = self.hmm_train.value + self.hmm_test.value
            if len(bench_ret) < min_req:
                print(f"⚠️ Not enough benchmark data for HMM ({len(bench_ret)} < {min_req}). Falling back to volatility.")
                method = 'volatility'
                regimes = AnalyticsEngine.classify_regimes(bench_ret, method='volatility')
            else:
                _sort_by = getattr(self.hmm_sort_by, 'value', 'volatility')
                if _sort_by == 'mean_return':
                    multiplier_attrs = [a for a in dir(self) if a.startswith('regime_mult_') and hasattr(getattr(self, a), 'value')]
                    non_uniform = any(abs(getattr(self, a).value - 1.0) > 1e-6 for a in multiplier_attrs)
                    if non_uniform:
                        print("⚠️  WARNING: HMM state order = 'mean_return' but regime multipliers are non-uniform.\n"
                              "   Switch 'State order' to 'volatility' to fix this.")
                bench_ticker = self.benchmark_ticker_input.value.strip().upper()
                data_hash = (bench_ret.index[0].strftime('%Y%m%d'), bench_ret.index[-1].strftime('%Y%m%d'), len(bench_ret))
                cache_key = (self.hmm_states.value, self.hmm_train.value, self.hmm_test.value, self.hmm_smooth.value,
                             _sort_by, bench_ticker, data_hash)
                if hasattr(self, '_hmm_cache_key') and self._hmm_cache_key == cache_key and hasattr(self, 'regimes') and self.regimes is not None:
                    print("   ✅ Using cached HMM regimes.")
                    regimes = self.regimes
                else:
                    regimes = AnalyticsEngine.hmm_regimes_walkforward(bench_ret, n_states=self.hmm_states.value,
                                                                      train_window=self.hmm_train.value,
                                                                      test_window=self.hmm_test.value,
                                                                      smooth_window=self.hmm_smooth.value,
                                                                      sort_by=_sort_by)
                    self._hmm_cache_key = cache_key
                if regimes is None or regimes.empty or (regimes == 'Unknown').all():
                    print("⚠️ HMM returned all Unknown – falling back to volatility.")
                    regimes = AnalyticsEngine.classify_regimes(bench_ret, method='volatility')
                    method = 'volatility'
                else:
                    n_valid = (regimes != 'Unknown').sum()
                    print(f"   ✅ {n_valid} labelled dates  states={list(regimes.unique())}")
                    print(f"   State ordering: {_sort_by}")
                self.regimes = regimes
        else:
            regimes = AnalyticsEngine.classify_regimes(bench_ret, method=method, lookback=20)
            print(f"   ✅ {len(regimes)} entries  unique={list(regimes.unique())}")
        self.benchmark_regimes = regimes
        for ticker in tickers:
            regimes_dict[ticker] = regimes
        return regimes_dict, method

    # =====================================================================
    #  INDICATOR REAPPLICATION
    # =====================================================================
    def _reapply_indicators(self, verbose: bool = True) -> None:
        """Reapply the current indicator-selection and params to all tickers."""
        if not self.raw_data_dict:
            return
        _indicators = list(self.indicators_select.value)
        _macd_fast = self.macd_ind_fast.value
        _macd_slow = self.macd_ind_slow.value
        _macd_signal = self.macd_ind_signal.value
        _bb_period = self.bb_ind_period.value
        _bb_std = self.bb_ind_std.value
        if not config.TA_AVAILABLE and verbose:
            print("⚠️ pandas_ta not installed — technical indicators will not be added.")
            print("   Ranking Alpha / ML Alpha will use fallback features (returns, vol, momentum).")
            print("   Install pandas_ta for richer feature set: pip install pandas_ta")
        for ticker in list(self.data_dict.keys()):
            raw = self.raw_data_dict.get(ticker)
            if raw is not None and not raw.empty:
                self.data_dict[ticker] = DataManager.add_indicators(
                    raw.copy(), _indicators,
                    macd_fast=_macd_fast, macd_slow=_macd_slow,
                    macd_signal=_macd_signal, bb_period=_bb_period,
                    bb_std=_bb_std, verbose=config.TA_AVAILABLE and verbose)

    # =====================================================================
    #  RUN BACKTEST (thin delegator)
    # =====================================================================
    def run_backtest(self, _btn):
        with self.output:
            if not self._optimizing:
                clear_output()
            tickers = list(self.data_dict.keys()) if self.data_dict else []
            if not tickers:
                print("❌ No data available. Fetch data first.")
                return
            capital = self.capital_input.value
            if capital <= 0:
                print("❌ Capital must be greater than zero.")
                return

            self._reapply_indicators(verbose=False)

            strategy = self.strategy_select.value
            params = self._prepare_strategy_params()
            regimes_dict, method = self._compute_regimes(tickers)
            self.regimes_dict = regimes_dict
            regime_multipliers = self._get_regime_multipliers()

            try:
                runner = self._plugin_backtest_runner if self._plugin_registry else self.backtest_runner
                result = runner.run(
                    strategy=strategy,
                    tickers=tickers,
                    data_dict=self.data_dict,
                    capital=capital,
                    params=params,
                    regimes_dict=regimes_dict,
                    benchmark_data=self.benchmark_data,
                    factor_data=self.factor_data,
                    composite_signal=self.composite_signal,
                    cross_asset_data=self.cross_asset_data,
                    ml_model_type=self.ml_model_type.value,
                    ml_n_estimators=self.ml_n_estimators.value,
                    ml_max_depth=self.ml_max_depth.value,
                    ml_train_window=self.ml_train_window.value,
                    ml_test_window=self.ml_test_window.value,
                    ml_purge_window=self.ml_purge_window.value,
                    ml_embargo_window=self.ml_embargo_window.value,
                    ml_regime_checkbox=self.ml_regime_checkbox.value,
                    ml_n_regimes=self.ml_n_regimes.value,
                    ml_vol_scale=self.ml_vol_scale.value,
                    ml_vol_window=self.ml_vol_window.value,
                    ml_signal_type=self.ml_signal_type.value,
                    ml_threshold=self.ml_threshold.value,
                    ml_tune_checkbox=self.ml_tune_checkbox.value,
                    ml_tune_n_estimators=self.ml_tune_n_estimators.value,
                    ml_tune_max_depth=self.ml_tune_max_depth.value,
                    ml_retune_every=self.ml_retune_every.value,
                    ml_signal_smoothing=self.ml_signal_smoothing.value,
                    ml_target_vol=self.ml_target_vol.value,
                    use_ensemble=self.use_ensemble.value,
                    ensemble_weighting=self.ensemble_weighting.value,
                    ensemble_validation_pct=self.ensemble_validation_pct.value,
                    ensemble_stability_floor=self.ensemble_stability_floor.value,
                    ensemble_regime_adapt=self.ensemble_regime_adapt.value,
                    ensemble_max_correlation=self.ensemble_max_correlation.value,
                    ensemble_diversity_force=self.ensemble_diversity_force.value,
                    use_cross_sectional=self.use_cross_sectional.value,
                    use_state_machine=self.use_state_machine.value,
                    state_min_hold=self.state_min_hold.value,
                    state_entry_threshold=self.state_entry_threshold.value,
                    state_exit_threshold=self.state_exit_threshold.value,
                    use_expanding_window=self.use_expanding_window.value,
                    target_type=self.target_type.value,
                    ranking_loss_type=self.ranking_loss_type.value,
                    ranking_score_threshold=self.ranking_score_threshold.value,
                    sector_neutral=self.sector_neutral.value,
                    rebalance_freq=self.rebalance_freq.value,
                    ls_rebalance_freq=self.ls_rebalance_freq.value,
                    use_orchestrator=self.use_orchestrator.value,
                    orchestrator_strategies=list(self.orchestrator_strategies.value),
                    orchestrator_lookback=self.orchestrator_lookback.value,
                    orchestrator_max_weight=self.orchestrator_max_weight.value,
                    orchestrator_rebalance_freq=self.orchestrator_rebalance_freq.value,
                    orchestrator_window_type=self.orchestrator_window_type.value,
                    mc_checkbox=self.mc_checkbox.value,
                    risk_free_rate=params['risk_free_rate'],
                    leverage_cost=params.get('leverage_cost', 0.0),
                    max_drawdown_kill=self.max_drawdown_kill.value,
                    regime_multipliers=regime_multipliers if regime_multipliers else None,
                )
            except Exception as e:
                print(f"❌ Backtest failed: {e}")
                traceback.print_exc()
                return

            # Populate UI state
            self.results_dict = result.get('results_dict', {})
            if self.results_dict:
                keys = list(self.results_dict.keys())
                first = keys[0]
                self.results = self.results_dict[first].get('results', {})
                self.metrics = self.results_dict[first].get('metrics', {})
                self.current_ticker = first
            self.raw_returns = result.get('raw_returns')
            self.monte_carlo_results = result.get('monte_carlo_results')
            self.last_ml_gen = result.get('last_ml_gen')
            self.last_orchestrator_regimes = result.get('last_orchestrator_regimes')
            self.last_orchestrator_raw_returns = result.get('last_orchestrator_raw_returns')

            # Monte Carlo
            if self.mc_checkbox.value and self.raw_returns is not None:
                print("\n🎲 Running Monte Carlo (1 000 paths)…")
                self.monte_carlo_results = AnalyticsEngine.monte_carlo_simulation(
                    self.raw_returns, n_sims=1000, initial_capital=capital,
                    rf_rate=params['risk_free_rate'], random_seed=42)
                print("✅ Monte Carlo done.")

            self.progress.value = 90
            self.display_results()
            self.progress.value = 100
            self.status_label.value = '✅ Backtest complete'
            tickers_str = ', '.join(list(self.results_dict.keys())[:5])
            if len(self.results_dict) > 5:
                tickers_str += f' +{len(self.results_dict) - 5} more'
            shaves = [d['metrics'].get('sharpe_ratio') for d in self.results_dict.values()]
            shaves = [s for s in shaves if s is not None and np.isfinite(s)]
            avg_sharpe = np.mean(shaves) if shaves else 0.0
            self.last_run_label.value = (f'<span style="color:#9ca3af;font-size:0.85em;">'
                                         f'Last run: <b>{self.strategy_select.value}</b> | '
                                         f'Tickers: {tickers_str} | '
                                         f'Avg Sharpe: <b>{avg_sharpe:.2f}</b>'
                                         f'</span>')
            print("✅ Backtest completed.")

    # =====================================================================
    #  OPTIMISATION WRAPPERS
    # =====================================================================
    def run_optimization(self, _btn):
        with self.output:
            clear_output()
            if (self.data is None or self.data.empty) and not self.data_dict:
                print("❌ Please fetch data first.")
                return
            if not self.opt_checkbox.value:
                print("⚠️ Enable the optimisation checkbox first.")
                return
            unsupported = ['Buy & Hold', 'Long-Short Portfolio', 'Composite Alpha', 'ML Alpha', 'Ranking Alpha']
            if self.strategy_select.value in unsupported:
                print(f"❌ Parameter optimisation is not available for '{self.strategy_select.value}'.")
                return

            multi_mode = self.mode_toggle.value == 'Multi' and self.data_dict and len(self.data_dict) > 1
            universe_mode = multi_mode and self.opt_universe_checkbox.value

            param_ranges = {
                'p1_min': self.param1_min.value, 'p1_max': self.param1_max.value, 'p1_step': self.param1_step.value,
                'p2_min': self.param2_min.value, 'p2_max': self.param2_max.value, 'p2_step': self.param2_step.value,
                'p3_min': self.param3_min.value, 'p3_max': self.param3_max.value, 'p3_step': self.param3_step.value,
            }
            indicators = list(self.indicators_select.value)

            if universe_mode:
                print(f"🔍 Optimisation sur l'univers complet ({len(self.data_dict)} actions)")
                print(f"   Stratégie : {self.strategy_select.value}")
                print(f"   Métrique portefeuille : {self.opt_metric.value}")
                data_dict_copy = {k: v.copy() for k, v in self.data_dict.items()}
                all_results, best = self.optimisation_runner.grid_search_universe(
                    data_dict_copy, self.strategy_select.value, param_ranges, indicators,
                    self.macd_ind_fast.value, self.macd_ind_slow.value, self.macd_ind_signal.value,
                    self.bb_ind_period.value, self.bb_ind_std.value,
                    self.max_return_cap.value / 100.0,
                    self.capital_input.value,
                    self.commission_input.value, self.slippage_input.value,
                    self.rf_rate_input.value / 100.0,
                    self.leverage_cost_input.value / 100.0,
                    self.top_pct.value, self.weighting.value, self.stability_filter.value,
                    self.min_weight_change.value, self.ls_max_weight.value,
                    self.optimize_weights.value, self.cov_window.value,
                    self.use_market_impact.value, self.market_impact_coef.value,
                    self.max_adv_fraction.value,
                    self.benchmark_data if self.benchmark_data is not None and not self.benchmark_data.empty else None,
                    self.opt_metric.value,
                )
                if not all_results:
                    print("❌ Aucune combinaison valide trouvée.")
                    return
                print(f"✅ {len(all_results)} combinaisons testées.")
            else:
                if self.mode_toggle.value == 'Multi':
                    ticker = self.opt_ticker_dropdown.value
                    if ticker is None or not self.data_dict or ticker not in self.data_dict:
                        print("❌ No valid ticker selected for optimisation.")
                        return
                    data = self.data_dict[ticker]
                    print(f"🔍 Optimising single ticker: {ticker}")
                else:
                    data = self.data
                    print(f"🔍 Grid search  strategy={self.strategy_select.value}  metric={self.opt_metric.value}")

                bench = self.benchmark_data.get('Returns') if self.benchmark_data is not None else None
                best, all_results = self.optimisation_runner.grid_search_ticker(
                    data, self.strategy_select.value, param_ranges, indicators,
                    self.macd_ind_fast.value, self.macd_ind_slow.value, self.macd_ind_signal.value,
                    self.bb_ind_period.value, self.bb_ind_std.value,
                    self.max_return_cap.value / 100.0,
                    self.capital_input.value,
                    self.commission_input.value, self.slippage_input.value,
                    self.rf_rate_input.value / 100.0,
                    bench, self.opt_metric.value,
                )
                if not all_results:
                    print("❌ Optimisation returned no valid combinations.")
                    return
                print(f"✅ {len(all_results)} combinations tested.")

            self.optimization_results = {
                'all': all_results,
                'best': best,
                'metric': self.opt_metric.value,
                'strategy': self.strategy_select.value,
                'universe_mode': universe_mode,
            }

            if self.wf_checkbox.value:
                self.run_walk_forward(None, None, self.capital_input.value, None)
            else:
                self.display_optimization_results()

    def run_walk_forward(self, _best=None, _base=None, capital=None, _bench=None):
        with self.output:
            data = None
            if self.mode_toggle.value == 'Multi' and self.data_dict and self.opt_ticker_dropdown.value in self.data_dict:
                data = self.data_dict[self.opt_ticker_dropdown.value].copy()
                print(f"ℹ️ Walk-forward using selected ticker: {self.opt_ticker_dropdown.value}")
            elif self.data is not None and not self.data.empty:
                data = self.data.copy()
            else:
                print("❌ No data available for walk‑forward. Fetch data first.")
                return
            capital = self.capital_input.value
            param_ranges = {
                'p1_min': self.param1_min.value, 'p1_max': self.param1_max.value, 'p1_step': self.param1_step.value,
                'p2_min': self.param2_min.value, 'p2_max': self.param2_max.value, 'p2_step': self.param2_step.value,
                'p3_min': self.param3_min.value, 'p3_max': self.param3_max.value, 'p3_step': self.param3_step.value,
            }
            indicators = list(self.indicators_select.value)
            bench = self.benchmark_data if self.benchmark_data is not None and not self.benchmark_data.empty else None
            wf_result = self.optimisation_runner.run_walk_forward(
                data, self.strategy_select.value, param_ranges, indicators,
                self.macd_ind_fast.value, self.macd_ind_slow.value, self.macd_ind_signal.value,
                self.bb_ind_period.value, self.bb_ind_std.value,
                self.max_return_cap.value / 100.0,
                capital,
                self.commission_input.value, self.slippage_input.value,
                self.rf_rate_input.value / 100.0,
                bench, self.opt_metric.value,
                self.wf_train.value, self.wf_test.value,
                self.regime_checkbox.value, self.benchmark_regimes,
            )
            if 'optimization_results' not in self.__dict__ or not self.optimization_results:
                self.optimization_results = {}
            self.optimization_results['walk_forward'] = wf_result
            self.display_optimization_results()

    def optimize_multipliers(self, _btn):
        with self.output:
            clear_output()
            self._optimizing = True
            try:
                raw_rets = getattr(self, 'raw_returns', None)
                regimes = None
                if hasattr(self, 'benchmark_regimes') and self.benchmark_regimes is not None:
                    regimes = self.benchmark_regimes
                elif hasattr(self, 'regimes') and self.regimes is not None:
                    regimes = self.regimes
                elif hasattr(self, 'regimes_dict') and self.regimes_dict:
                    first_key = next(iter(self.regimes_dict))
                    regimes = self.regimes_dict[first_key]

                if regimes is None and hasattr(self, 'last_orchestrator_regimes') and self.last_orchestrator_regimes is not None:
                    regimes = self.last_orchestrator_regimes
                if raw_rets is None and hasattr(self, 'last_orchestrator_raw_returns') and self.last_orchestrator_raw_returns is not None:
                    raw_rets = self.last_orchestrator_raw_returns

                if regimes is None:
                    print("❌ No regime data available. Run a backtest with regime analysis enabled first.")
                    return
                if raw_rets is None or raw_rets.empty:
                    print("❌ No raw returns available. Run a backtest first.")
                    return

                regimes = regimes.copy()
                raw_rets = raw_rets.copy()

                raw_rets = strip_timezone(raw_rets)
                regimes = strip_timezone(regimes)

                raw_rets.index = pd.to_datetime(raw_rets.index).normalize()
                regimes.index  = pd.to_datetime(regimes.index).normalize()

                raw_rets = raw_rets[~raw_rets.index.duplicated(keep='last')]
                regimes  = regimes[~regimes.index.duplicated(keep='last')]

                common_idx = raw_rets.index.intersection(regimes.index)
                if len(common_idx) == 0:
                    print("❌ No overlapping dates between raw returns and regimes.")
                    print(f"   raw_rets : {raw_rets.index[0].date()} → {raw_rets.index[-1].date()}  ({len(raw_rets)} rows)")
                    print(f"   regimes  : {regimes.index[0].date()} → {regimes.index[-1].date()}  ({len(regimes)} rows)")
                    print("   Tip: make sure regime analysis was run over the same date range as the backtest.")
                    return
                raw_rets = raw_rets.loc[common_idx]
                regimes  = regimes.loc[common_idx]

                reg_aligned = regimes.reindex(raw_rets.index, fill_value='Unknown')
                unique_regimes = [r for r in reg_aligned.unique() if r != 'Unknown']
                if not unique_regimes:
                    print("❌ No valid regimes after alignment.")
                    return

                try:
                    mult_values = [float(x.strip())
                                   for x in self.mult_grid_input.value.split(',')]
                    if not mult_values: raise ValueError
                except Exception:
                    print("⚠️ Invalid multiplier grid. Using default.")
                    mult_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

                capital  = self.capital_input.value
                rf_rate  = self.rf_rate_input.value / 100.0
                lc       = self.leverage_cost_input.value / 100.0
                total    = len(mult_values) ** len(unique_regimes)

                cutoff       = max(int(len(raw_rets) * 0.70), 63)
                train_rets   = raw_rets.iloc[:cutoff]
                train_regs   = reg_aligned.iloc[:cutoff]
                test_rets    = raw_rets.iloc[cutoff:]
                test_regs    = reg_aligned.iloc[cutoff:]

                if len(test_rets) < 21:
                    print("⚠️ Not enough data for a 70/30 split (need ≥ 90 days total). "
                          "Running in-sample only — treat results as indicative only.")
                    train_rets  = raw_rets
                    train_regs  = reg_aligned
                    test_rets   = raw_rets
                    test_regs   = reg_aligned
                else:
                    print(f"📅 Train window: {train_rets.index[0].date()} → "
                          f"{train_rets.index[-1].date()}  ({len(train_rets)} days)")
                    print(f"📅 Test  window: {test_rets.index[0].date()}  → "
                          f"{test_rets.index[-1].date()}  ({len(test_rets)} days)")

                print(f"🔍 Testing {total:,} combinations on TRAINING window…")
                pb = widgets.IntProgress(value=0, max=total, description='Optimising:',
                                         bar_style='info', layout=widgets.Layout(width='400px'))
                display(pb)

                best_val, best_combo = -np.inf, None
                metric = self.opt_metric_mult.value
                rf_d   = rf_rate / 252

                def _score(rets, regs, combo):
                    ms = pd.Series(1.0, index=rets.index)
                    for state, mult in zip(unique_regimes, combo):
                        ms[regs == state] = mult
                    sc  = rets * ms
                    if lc > 0:
                        sc -= lc * (ms - 1).clip(lower=0)
                    exc = sc - rf_d
                    vol = sc.std() * np.sqrt(252)
                    ann = exc.mean() * 252
                    if metric == 'Sharpe Ratio':
                        return ann / vol if vol else 0.0
                    elif metric == 'Sortino Ratio':
                        dv = exc[exc < 0].std() * np.sqrt(252)
                        return ann / dv if dv else 0.0
                    elif metric == 'Calmar Ratio':
                        cp = (1 + sc).cumprod()
                        dd = ((cp - cp.cummax()) / cp.cummax()).min()
                        cg = cp.iloc[-1] ** (252 / len(sc)) - 1
                        return cg / abs(dd) if dd else 0.0
                    elif metric == 'CAGR':
                        return (1 + sc).prod() ** (252 / len(sc)) - 1
                    return 0.0

                try:
                    for idx, combo in enumerate(
                            itertools.product(*([mult_values] * len(unique_regimes)))):
                        pb.value = idx + 1
                        val = _score(train_rets, train_regs, combo)
                        if val > best_val:
                            best_val, best_combo = val, combo
                finally:
                    pb.layout.display = 'none'

                if best_combo is None:
                    print("❌ Optimisation failed.")
                    return

                test_val = _score(test_rets, test_regs, best_combo)

                print(f"\n📊 Best multipliers found on training window:")
                for state, mult in zip(unique_regimes, best_combo):
                    print(f"   {state}: {mult:.2f}")
                print(f"\n  Training {metric}: {best_val:.4f}  (optimised — ignore this)")
                print(f"  Test     {metric}: {test_val:.4f}  ← use this number")
                if test_val < best_val * 0.5:
                    print("  ⚠️  Large train/test gap detected. "
                          "Multipliers may be overfit — consider a coarser grid.")

                if not hasattr(self, 'optimization_results') or not self.optimization_results:
                    self.optimization_results = {}
                self.optimization_results['mult_optimization'] = {
                    'best_combo': best_combo, 'best_value': best_val,
                    'metric': metric, 'states': unique_regimes,
                }

                print("\n📊 Best Multipliers:")
                df = pd.DataFrame(
                    [[s, f'{m:.2f}'] for s, m in zip(unique_regimes, best_combo)],
                    columns=['Regime', 'Multiplier'])
                df.loc[len(df)] = [metric, f'{best_val:.4f}']
                print(df.to_string(index=False))

                current = tuple(
                    getattr(self, f'regime_mult_{s.replace(" ","_")}').value
                    if hasattr(self, f'regime_mult_{s.replace(" ","_")}') else 1.0
                    for s in unique_regimes)

                if np.allclose(best_combo, current, atol=1e-5):
                    print("✅ Current multipliers are already optimal.")
                    return

                if hasattr(self, 'last_orchestrator_raw_returns') and self.last_orchestrator_raw_returns is not None:
                    if self.current_ticker not in ('COMPOSITE', 'PORTFOLIO'):
                        print("⚠️ Multiplier optimisation is designed for portfolio/composite results. Skipping application.")
                        return
                    print("\n🔄 Applying multipliers to last backtest results...")
                    raw = self.last_orchestrator_raw_returns.copy()
                    if regimes is not None:
                        reg = regimes
                    else:
                        reg = self.last_orchestrator_regimes.copy() if self.last_orchestrator_regimes is not None else None
                    
                    if reg is None:
                        print("⚠️ No stored regimes – cannot apply multipliers.")
                    else:
                        common = raw.index.intersection(reg.index)
                        if len(common) == 0:
                            print("⚠️ No overlapping dates – cannot apply multipliers.")
                        else:
                            raw = raw.loc[common]
                            reg = reg.loc[common]
                            
                            mult_series = pd.Series(1.0, index=raw.index)
                            for state, mult in zip(unique_regimes, best_combo):
                                mult_series[reg == state] = mult
                            
                            if lc > 0:
                                mult_series = mult_series - lc * (mult_series - 1).clip(lower=0)
                            
                            scaled_returns = raw * mult_series
                            
                            eq_curve = capital * (1 + scaled_returns).cumprod()
                            bench_ret = self.benchmark_data.get('Returns') if self.benchmark_data is not None else None
                            new_metrics = AnalyticsEngine.calculate_metrics(
                                scaled_returns, eq_curve, bench_ret,
                                risk_free_rate=rf_rate
                            )
                            
                            if self.results_dict is not None and 'COMPOSITE' in self.results_dict:
                                self.results_dict['COMPOSITE']['results']['returns'] = scaled_returns
                                self.results_dict['COMPOSITE']['results']['equity_curve'] = eq_curve
                                self.results_dict['COMPOSITE']['metrics'] = new_metrics
                            
                            self.results = {'returns': scaled_returns, 'equity_curve': eq_curve}
                            self.metrics = new_metrics
                            self.raw_returns = scaled_returns
                            
                            print("✅ Multipliers applied successfully.")
                            self.display_results()
                            return

                print("\n🔄 Updating widget values and re-running backtest…")
                for state, mult in zip(unique_regimes, best_combo):
                    attr = f'regime_mult_{state.replace(" ", "_")}'
                    if hasattr(self, attr):
                        getattr(self, attr).value = mult

                clear_output(wait=True)
                self.run_backtest(None)

            finally:
                self._optimizing = False

    # =====================================================================
    #  ROBUSTNESS CHECK
    # =====================================================================
    def robustness_check(self, _btn):
        with self.output:
            clear_output()
            if not self.data_dict or self.benchmark_data is None or self.benchmark_data.empty:
                print("❌ Fetch data first."); return
            if self.results is None or not isinstance(self.results, dict):
                print("❌ Run a backtest first."); return
            method = self.regime_method.value
            strat_rets = self.raw_returns if self.raw_returns is not None else self.results.get('returns')
            if method == 'hmm':
                self._robustness_hmm(strat_rets)
            else:
                self._robustness_volatility_trend(strat_rets, method)

    def _robustness_hmm(self, strat_returns):
        print("🔬 HMM robustness: 10 random seeds…")
        bench = self.benchmark_data.get('Returns').dropna() if self.benchmark_data is not None and 'Returns' in self.benchmark_data.columns else None
        if bench is None:
            print("⚠️ No benchmark Returns column – skipping HMM robustness.")
            return
        rows = []
        for seed in range(10):
            regs = AnalyticsEngine.hmm_regimes_walkforward(bench, n_states=self.hmm_states.value,
                                                           train_window=self.hmm_train.value,
                                                           test_window=self.hmm_test.value,
                                                           random_seed=seed)
            sr = strip_timezone(strat_returns)
            regs = strip_timezone(regs)
            ra = regs.reindex(sr.index, fill_value='Unknown')
            for state in [s for s in ra.unique() if s != 'Unknown']:
                rr = sr[ra == state]
                if len(rr) < 10: continue
                m = AnalyticsEngine._quick_metrics(rr, self.rf_rate_input.value / 100)
                rows.append({'seed': seed, 'state': state, **m})
        if not rows:
            print("❌ No valid state data."); return
        df = pd.DataFrame(rows)
        print("\n📊 Sharpe by state across 10 seeds:")
        print(df.groupby('state')['Sharpe'].describe().round(3))

    def _robustness_volatility_trend(self, strat_returns, method):
        print(f"🔬 {method.title()} robustness: varying lookback windows…")
        bench = self.benchmark_data.get('Returns').dropna() if self.benchmark_data is not None and 'Returns' in self.benchmark_data.columns else None
        if bench is None:
            print("⚠️ No benchmark Returns column – skipping volatility robustness.")
            return
        rows  = []
        for lb in [10, 20, 30, 50, 100]:
            regs = AnalyticsEngine.classify_regimes(bench, method=method, lookback=lb)
            sr   = strip_timezone(strat_returns)
            regs = strip_timezone(regs)
            ci  = sr.index.intersection(regs.index)
            sra = sr.loc[ci];  ra = regs.loc[ci].fillna('Unknown')
            for state in [s for s in ra.unique() if s != 'Unknown']:
                rr = sra[ra == state]
                if len(rr) < 10: continue
                m = AnalyticsEngine._quick_metrics(rr, self.rf_rate_input.value / 100)
                rows.append({'lookback': lb, 'state': state, **m})
        if not rows:
            print("❌ No valid data."); return
        df = pd.DataFrame(rows)
        pivot = df.pivot_table(index='lookback', columns='state',
                               values='Sharpe', aggfunc='first').round(3)
        print("\n📊 Sharpe by lookback window:")
        print(pivot.to_string())

    def _on_ticker_view_change(self, change):
        new_val = change.get('new')
        if new_val is None:
            return
        if self.results_dict is None or new_val not in self.results_dict:
            self.current_ticker = new_val
            return
        self.current_ticker = new_val
        with self.output:
            clear_output(wait=True)
            self.display_results()

    def _compare_strategies(self, _btn):
        with self.compare_output:
            clear_output()
            if not self.results_dict:
                print("❌ Run a backtest first."); return
            df = self._build_summary_df()
            print(f"\n📊 Strategy: {self.strategy_select.value}"); print("="*80); print(df.to_string(index=False))
            sharpes = {t: d['metrics'].get('sharpe_ratio', 0) for t, d in self.results_dict.items()}
            if len(sharpes) > 1:
                fig, ax = plt.subplots(figsize=(max(8, len(sharpes)*0.6), 5))
                colors = ['#0d9488' if v >= 0 else '#ef4444' for v in sharpes.values()]
                ax.bar(sharpes.keys(), sharpes.values(), color=colors)
                ax.axhline(0, color='gray', linestyle='--', alpha=0.5); ax.axhline(1, color='green', linestyle=':', alpha=0.4, label='Sharpe = 1')
                ax.set_title('Sharpe Ratio by Ticker', fontsize=14, fontweight='bold'); ax.set_ylabel('Sharpe Ratio')
                ax.legend(); ax.grid(True, alpha=0.3, axis='y'); plt.xticks(rotation=45, ha='right')
                plt.tight_layout(); from IPython.display import display as _d; _d(fig); plt.close(fig)

    def run_risk_attribution(self, _btn):
        with self.output:
            if self.results is None or not isinstance(self.results, dict):
                print("❌ Run a backtest first."); return
            if self.factor_data is None or self.factor_data.empty:
                print("❌ Factor data not available."); return
            print("\n" + "="*70); print("  📊  RISK ATTRIBUTION"); print("="*70)
            strat_returns = self.results['returns']
            required = ['Mkt_RF', 'SMB', 'HML']
            missing = [c for c in required if c not in self.factor_data.columns]
            if missing:
                print(f"❌ Missing factor columns: {missing}"); return
            factors = self.factor_data[required]
            print("\n1. Computing rolling factor exposures...")
            roll_betas = RiskAnalytics.rolling_factor_exposures(strat_returns, factors, window=252)
            if not roll_betas.empty:
                self._plot_rolling_betas(roll_betas)
            print("\n2. Factor attribution...")
            attr = RiskAnalytics.factor_attribution(strat_returns, factors)
            if attr:
                self._display_factor_attribution(attr)
            print("\n3. Drawdown attribution...")
            dd_attr = RiskAnalytics.drawdown_attribution(strat_returns, factors, threshold=-0.05)
            if not dd_attr.empty:
                print("\n📉 Drawdown periods and factor exposures:")
                print(dd_attr.to_string(index=False))
            print("\n4. Computing tail dependence...")
            if hasattr(self, 'vix_data') and self.vix_data is not None and not self.vix_data.empty:
                tail = RiskAnalytics.tail_dependence(strat_returns, vix_returns=self.vix_data['Returns'].dropna())
                if tail:
                    print("\n📊 Tail Dependence Metrics:")
                    for k, v in tail.items():
                        if not np.isnan(v):
                            print(f"  {k}: {v:.4f}")
            else:
                print("   VIX data not available – skipping tail dependence.")

    # =====================================================================
    #  UTILITY METHODS
    # =====================================================================
    def _export_metrics(self, _btn):
        if not self.results_dict:
            with self.output:
                print("❌ No results to export. Run a backtest first.")
            return
        rows = []
        for ticker, d in self.results_dict.items():
            row = {'Ticker': ticker}
            for k, v in d['metrics'].items():
                if isinstance(v, (int, float, np.integer, np.floating)):
                    if np.isfinite(v):
                        row[k] = round(float(v), 6)
                    elif np.isinf(v):
                        row[k] = 1e6 if v > 0 else -1e6
                    else:
                        row[k] = None
            rows.append(row)
        df = pd.DataFrame(rows)
        fname = f"backtest_metrics_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        df.to_csv(fname, index=False)
        with self.output:
            print(f"✅ Metrics exported to: {fname}  ({len(df)} rows × {len(df.columns)} cols)")

    def _export_optimisation_results(self, _btn):
        with self.output:
            if self.optimization_results is None or 'all' not in self.optimization_results:
                print("❌ No optimisation results to export. Run an optimisation first.")
                return
            all_results = self.optimization_results['all']
            df = pd.DataFrame(all_results)
            if 'metrics' in df.columns:
                df = df.drop(columns=['metrics'])
            fname = f"optimisation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            df.to_csv(fname, index=False)
            print(f"✅ Optimisation results exported to: {fname}  ({len(df)} combinations)")

    def _clear_cache(self, _btn):
        cache_dir = DataManager.CACHE_DIR
        if os.path.exists(cache_dir):
            # Remove .pkl (legacy) and .parquet files, preserve other files
            for fname in os.listdir(cache_dir):
                if fname.endswith(('.pkl', '.parquet')):
                    try:
                        os.remove(os.path.join(cache_dir, fname))
                    except Exception as e:
                        logger.warning("Failed to remove cache file %s: %s", fname, e)
        with self.output:
            print(f"✅ Cache cleared (cache files from {cache_dir}/).")

