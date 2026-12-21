"""ui/callbacks.py — Side-effects: fetch, run, export, cache. — split from ui/notebook.py (Phase 2)."""
import logging
import os
import threading
import time
import traceback
from datetime import datetime
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)

try:
    from IPython.display import display, HTML, clear_output
except ImportError:
    display = print
    HTML = str
    clear_output = lambda: None
import pandas as pd
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..data.manager import DataManager, default_manager
from ..analytics.engine import AnalyticsEngine, RiskAnalytics
from ..backtesting.plugin_optimiser import OptimizationCancelled
from .. import config
from ..config.constants import TRADING_DAYS
from ..utils import strip_timezone
from . import charts
from .components import esc, html_table, info_box


def _info_html(text: str, tone: str = "neutral") -> str:
    return info_box(text, tone).value


def _table_html(title: str, df: pd.DataFrame, *, numeric_from: int = 1) -> str:
    headers = [str(c) for c in df.columns]
    rows = [[esc(v) for v in row] for row in df.values.tolist()]
    return (
        f'<div class="qrx-card"><div class="qrx-card-title">{esc(title)}</div>'
        + html_table(headers, rows, numeric_cols=range(numeric_from, len(headers)))
        + '</div>'
    )


def html_escape(value: str) -> str:
    import html as _html
    return _html.escape(str(value))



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
            self.portfolio_returns = None
            self._per_ticker_multipliers = None
            self._last_per_ticker_research = None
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
            self.data = data_dict[next(iter(data_dict))]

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
    def _compute_per_ticker_regimes(self, tickers: List[str]) -> Tuple[Dict, str]:
        """Compute a separate causal HMM state timeline for each ticker."""
        print(f"\n📈 Computing per-ticker HMM regimes for {len(tickers)} tickers")
        regimes_dict = {}
        n_states = int(self.hmm_states.value)
        train_window = int(self.hmm_train.value)
        test_window = int(self.hmm_test.value)
        smooth_window = int(self.hmm_smooth.value)
        sort_by = getattr(self.hmm_sort_by, 'value', 'volatility')
        cache = getattr(self, '_per_ticker_hmm_cache', None)
        if cache is None:
            cache = {}
            self._per_ticker_hmm_cache = cache
        for ticker in tickers:
            try:
                frame = (self.data_dict or {}).get(ticker)
                if frame is None or 'Returns' not in frame.columns:
                    regimes_dict[ticker] = pd.Series(dtype=object, data='Unknown')
                    continue
                returns = frame['Returns'].dropna()
                if len(returns) < train_window + test_window:
                    regimes_dict[ticker] = pd.Series('Unknown', index=frame.index, dtype=object)
                    print(f"   {ticker}: insufficient history ({len(returns)} < {train_window + test_window}) → multiplier 1.0")
                    continue
                data_hash = (ticker, returns.index[0].strftime('%Y%m%d'), returns.index[-1].strftime('%Y%m%d'),
                             len(returns), n_states, train_window, test_window, smooth_window, sort_by)
                labels = cache.get(data_hash)
                if labels is None:
                    labels = AnalyticsEngine.hmm_regimes_walkforward(
                        returns, n_states=n_states, train_window=train_window,
                        test_window=test_window, smooth_window=smooth_window, sort_by=sort_by,
                    )
                    cache[data_hash] = labels
                full = pd.Series('Unknown', index=frame.index, dtype=object)
                full.loc[labels.index.intersection(full.index)] = labels
                regimes_dict[ticker] = full
                n_valid = int((full != 'Unknown').sum())
                print(f"   {ticker}: {n_valid} labelled dates ({len(full) - n_valid} unknown)")
            except Exception as exc:
                print(f"   {ticker}: HMM failed ({exc}) → multiplier 1.0")
                regimes_dict[ticker] = pd.Series('Unknown', index=getattr(self.data_dict.get(ticker), 'index', []), dtype=object)
        self._effective_regime_method = 'hmm'
        print("   Per-ticker HMM complete. Multiplier scope will be optimised on the portfolio.")
        return regimes_dict, 'hmm'

    def _compute_regimes(self, tickers: List[str]) -> Tuple[Dict, str]:
        regimes_dict = {}
        method = getattr(self, 'regime_method', None)
        method = method.value if method is not None else 'volatility'
        if not (hasattr(self, 'regime_checkbox') and self.regime_checkbox.value):
            self._effective_regime_method = method
            return regimes_dict, method
        source = getattr(getattr(self, 'regime_source', None), 'value', 'benchmark')
        _orch = getattr(self, 'use_orchestrator', None)
        if (method == 'hmm' and source == 'per_ticker' and len(tickers) > 1
                and not (_orch is not None and _orch.value)):
            return self._compute_per_ticker_regimes(tickers)
        if self.benchmark_data is None or self.benchmark_data.empty:
            self._effective_regime_method = method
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
        self._effective_regime_method = method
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
            self._effective_regime_method = method
            regime_multipliers = self._get_regime_multipliers()

            try:
                result = self.backtest_runner.run(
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
                    vix_data=getattr(self, 'vix_data', None),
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
                    regime_multipliers_by_ticker=self._active_per_ticker_multipliers(),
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
            self.portfolio_returns = result.get('portfolio_returns', self.raw_returns)
            self.monte_carlo_results = result.get('monte_carlo_results')
            self.last_ml_gen = result.get('last_ml_gen')
            self.last_orchestrator_regimes = result.get('last_orchestrator_regimes')
            self.last_orchestrator_raw_returns = result.get('last_orchestrator_raw_returns')
            self.portfolio_metrics = {}
            _portfolio_ret = self.portfolio_returns if self.portfolio_returns is not None else self.raw_returns
            if _portfolio_ret is not None and not _portfolio_ret.empty:
                _bench_ret = self.benchmark_data.get('Returns') if self.benchmark_data is not None else None
                self.portfolio_metrics = AnalyticsEngine.calculate_metrics(
                    _portfolio_ret,
                    capital * (1 + _portfolio_ret).cumprod(),
                    benchmark_returns=_bench_ret,
                    risk_free_rate=params.get('risk_free_rate', 0.0),
                    cost_pct=params.get('cost_pct', 0.0),
                )

            # Monte Carlo
            if self.mc_checkbox.value and _portfolio_ret is not None:
                print("\n🎲 Running Monte Carlo (1 000 paths)…")
                self.monte_carlo_results = AnalyticsEngine.monte_carlo_simulation(
                    _portfolio_ret, n_sims=1000, initial_capital=capital,
                    rf_rate=params['risk_free_rate'], random_seed=42)
                print("✅ Monte Carlo done.")

            self.progress.value = 90
            self.display_results()
            self.progress.value = 100
            self.status_label.value = '✅ Backtest complete'
            tickers_str = ', '.join(list(self.results_dict.keys())[:5])
            if len(self.results_dict) > 5:
                tickers_str += f' +{len(self.results_dict) - 5} more'
            portfolio_sharpe = self.portfolio_metrics.get('sharpe_ratio')
            if portfolio_sharpe is None or not np.isfinite(portfolio_sharpe):
                portfolio_sharpe = 0.0
            self.last_run_label.value = (f'<span style="color:var(--qrx-muted);font-size:0.85em;">'
                                         f'Last run: <b>{self.strategy_select.value}</b> | '
                                         f'Tickers: {tickers_str} | '
                                         f'Portfolio Sharpe: <b>{portfolio_sharpe:.2f}</b>'
                                         f'</span>')
            print("✅ Backtest completed.")

    # =====================================================================
    #  OPTIMISATION WRAPPERS
    # =====================================================================
    def _build_parameter_score_overlay(self):
        """Return a callable that applies the active HMM overlay to candidate returns."""
        if not getattr(self, 'opt_apply_regime', None) or not self.opt_apply_regime.value:
            return None
        if not (getattr(self, 'regime_checkbox').value and getattr(self, 'regime_method').value == 'hmm'):
            print("⚠️ HMM overlay scoring requested, but HMM regime analysis is not enabled.")
            return None
        source = getattr(getattr(self, 'regime_source', None), 'value', 'benchmark')
        regs = {}
        if source == 'per_ticker':
            for ticker in (getattr(self, 'data_dict', None) or {}):
                reg = (getattr(self, 'regimes_dict', None) or {}).get(ticker)
                if reg is not None and len(reg) > 0:
                    regs[ticker] = reg
            if not regs:
                print("⚠️ No per-ticker HMM regimes available. Run a backtest first.")
                return None
        else:
            shared_reg = getattr(self, 'benchmark_regimes', None)
            if shared_reg is None:
                shared_reg = getattr(self, 'regimes', None)
            if shared_reg is None and getattr(self, 'regimes_dict', None):
                shared_reg = next(iter(self.regimes_dict.values()))
            if shared_reg is None or len(shared_reg) == 0:
                print("⚠️ No benchmark HMM regimes available. Run a backtest first.")
                return None
            for ticker in (getattr(self, 'data_dict', None) or {}):
                regs[ticker] = shared_reg
        shared = self._get_regime_multipliers()
        pt_maps = self._active_per_ticker_multipliers() if source == 'per_ticker' else None

        def overlay(returns_by_ticker):
            tickers = [t for t, r in returns_by_ticker.items() if r is not None and len(r) > 0]
            if not tickers:
                raise ValueError("No returns supplied to regime overlay")
            normalized = {}
            for t in tickers:
                raw = pd.Series(returns_by_ticker[t]).copy()
                raw = strip_timezone(raw)
                raw.index = pd.to_datetime(raw.index).normalize()
                raw = raw[~raw.index.duplicated(keep='last')].sort_index()
                normalized[t] = raw
            common = None
            for raw in normalized.values():
                common = raw.index if common is None else common.intersection(raw.index)
            if common is None or len(common) == 0:
                raise ValueError("No common return dates for regime overlay")
            out = pd.Series(0.0, index=common)
            weight = 1.0 / len(tickers)
            for t in tickers:
                raw = normalized[t].reindex(common).fillna(0.0)
                reg = regs.get(t)
                if reg is None:
                    mult_series = pd.Series(1.0, index=common)
                else:
                    reg_series = strip_timezone(pd.Series(reg).copy())
                    reg_series.index = pd.to_datetime(reg_series.index).normalize()
                    reg_series = reg_series[~reg_series.index.duplicated(keep='last')].sort_index()
                    aligned = reg_series.reindex(common, fill_value='Unknown').shift(1).fillna('Unknown')
                    state_map = (pt_maps or {}).get(t) if pt_maps else None
                    if not state_map:
                        state_map = shared
                    mult_series = aligned.map(lambda s: float(state_map.get(s, 1.0))).astype(float).fillna(1.0)
                out = out + weight * raw * mult_series
            return out

        return overlay

    def run_optimization(self, _btn):
        if getattr(self, '_opt_running', False):
            with self.output:
                print("⏳ Optimisation is already running. Wait for it to finish or click Stop Optimisation.")
            return
        with self.output:
            clear_output()
            if (self.data is None or self.data.empty) and not self.data_dict:
                print("❌ Please fetch data first.")
                return
            if not self.opt_checkbox.value:
                print("⚠️ Enable the optimisation checkbox first.")
                return
            unsupported = ['Buy & Hold', 'Long-Short Portfolio', 'Composite Alpha', 'ML Alpha',
                           'Ranking Alpha', 'Hull Suite']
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

            score_overlay = self._build_parameter_score_overlay()
            if self.opt_apply_regime.value and score_overlay is None:
                print("❌ Cannot score candidates with HMM overlay: fix the warning above or disable the toggle.")
                return
            if score_overlay is not None:
                print("   Regime overlay: HMM overlay applied to candidate scoring")

            if universe_mode:
                print(f"🔍 Optimising entire universe ({len(self.data_dict)} tickers)")
                print(f"   Stratégie : {self.strategy_select.value}")
                print(f"   Métrique portefeuille : {self.opt_metric.value}")
                data_dict_copy = {k: v.copy() for k, v in self.data_dict.items()}
                self._launch_universe_optimization(data_dict_copy, param_ranges, indicators, score_overlay)
                return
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
                    if data is None and self.data_dict:
                        data = next(iter(self.data_dict.values()))
                    if data is None or getattr(data, 'empty', True):
                        print("❌ No data available. Fetch data first.")
                        return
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
                    score_overlay=score_overlay,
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

    def publish_to_live_fund(self, _btn=None) -> None:
        """Publish current strategy params + HMM overlay to live_strategies.yaml."""
        output = getattr(self, "publish_live_output", None)
        if output is None:
            return
        with output:
            clear_output()
            try:
                from ..strategies.registry import StrategyType
                from ..live.portfolio_config import (
                    SPEC_BY_NAME, load_live_config, save_live_config,
                )
                display_name = self.strategy_select.value
                strategy = StrategyType.from_display(display_name)
                internal = strategy.internal
                if internal not in SPEC_BY_NAME:
                    print(f"❌ {internal!r} is not a live equity strategy.")
                    return
                if not (getattr(self, "regime_checkbox").value
                        and getattr(self, "regime_method").value == "hmm"):
                    print("❌ Enable HMM regime analysis first, then publish.")
                    return
                config = load_live_config(defaults_if_missing=True)
                entry = config["strategies"][internal]
                spec = SPEC_BY_NAME[internal]
                prepared = self._prepare_strategy_params()
                plugin_values = {name: w.value for name, w in (self._plugin_widgets or {}).items()
                                 if hasattr(w, "value")}
                params = {}
                if spec.structured != "component_weights":
                    for p in spec.params:
                        if p.name in plugin_values:
                            params[p.name] = plugin_values[p.name]
                        elif p.name in prepared:
                            params[p.name] = prepared[p.name]
                entry["params"] = params
                n_states = int(self.hmm_states.value)
                multipliers = {}
                mult_opt = (getattr(self, "optimization_results", None) or {}).get("mult_optimization")
                if isinstance(mult_opt, dict):
                    for state, value in zip(mult_opt.get("states", []), mult_opt.get("best_combo", [])):
                        if str(state).startswith("State "):
                            multipliers[str(state)] = float(value)
                for i in range(n_states):
                    key = f"State {i}"
                    if key not in multipliers:
                        w = getattr(self, f"regime_mult_State_{i}", None)
                        multipliers[key] = float(w.value) if w is not None and hasattr(w, "value") else 1.0
                entry["regime_overlay"] = {
                    "enabled": True,
                    "method": "hmm",
                    "benchmark": (self.benchmark_ticker_input.value or "SPY").strip().upper(),
                    "n_states": n_states,
                    "train_window": int(self.hmm_train.value),
                    "test_window": int(self.hmm_test.value),
                    "smooth_window": int(self.hmm_smooth.value),
                    "sort_by": "volatility",
                    "multipliers": {f"State {i}": float(multipliers.get(f"State {i}", 1.0))
                                    for i in range(n_states)},
                }
                path = save_live_config(config)
                state_text = ", ".join(f"{k}={v:g}" for k, v in entry["regime_overlay"]["multipliers"].items())
                print(f"✅ Published {display_name} to {path}")
                print(f"   HMM overlay: SPY, {n_states} volatility-ordered states, {state_text}")
                print("   Open Live Paper Fund and click Reload from disk to see it.")
            except Exception as exc:
                print(f"❌ Publish failed: {exc}")

    def _set_opt_controls_running(self, running: bool) -> None:
        self._opt_running = running
        self.opt_button.disabled = running
        self.opt_cancel_btn.disabled = not running
        self.opt_cancel_btn.layout.display = '' if running else 'none'
        if not running:
            self._opt_thread = None
            self._opt_cancel_event = None

    def _launch_universe_optimization(self, data_dict_copy, param_ranges, indicators, score_overlay=None) -> None:
        self._opt_cancel_event = threading.Event()
        self._opt_start_time = time.time()
        self.opt_progress.value = 0
        self.opt_progress_label.value = '<span>Starting universe optimisation…</span>'
        self._set_opt_controls_running(True)
        self._opt_thread = threading.Thread(
            target=self._run_universe_optimization_worker,
            args=(data_dict_copy, param_ranges, indicators, score_overlay),
            daemon=True,
            name='quant-universe-optimisation',
        )
        self._opt_thread.start()

    def cancel_optimization(self, _btn=None) -> None:
        event = getattr(self, '_opt_cancel_event', None)
        if event is not None and not event.is_set():
            event.set()
            self.opt_cancel_btn.disabled = True
            self.opt_progress_label.value = '<span>Stopping after the current combination…</span>'

    def _on_opt_progress(self, done: int, total: int, info: dict) -> None:
        if not getattr(self, '_opt_running', False):
            return
        pct = int(round(100.0 * done / max(total, 1)))
        self.opt_progress.value = max(0, min(100, pct))
        elapsed = time.time() - getattr(self, '_opt_start_time', time.time())
        parts = [f"Combination {done}/{total}", f"elapsed {elapsed:.1f}s"]
        if info.get('best_score') is not None:
            score = info.get('best_score')
            try:
                parts.append(f"best {self.opt_metric.value}: {float(score):.3f}")
            except (TypeError, ValueError):
                parts.append(f"best {self.opt_metric.value}: {score}")
        best_params = info.get('best_params') or {}
        ignored = {'cost_pct', 'risk_free_rate', 'leverage_cost'}
        shown_params = {k: v for k, v in best_params.items() if k not in ignored}
        if shown_params:
            shown = ", ".join(f"{k}={v}" for k, v in list(shown_params.items())[:2])
            parts.append(shown)
        self.opt_progress_label.value = '<span>' + html_escape(' · '.join(parts)) + '</span>'

    def _run_universe_optimization_worker(self, data_dict_copy, param_ranges, indicators, score_overlay=None) -> None:
        all_results = []
        best = {}
        cancelled = False
        completed = 0
        error = None
        try:
            best, all_results = self.optimisation_runner.grid_search_universe(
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
                self.use_market_impact.value, self.market_impact_coef.value,
                self.max_adv_fraction.value,
                self.benchmark_data if self.benchmark_data is not None and not self.benchmark_data.empty else None,
                self.opt_metric.value,
                progress_callback=self._on_opt_progress,
                cancel_event=self._opt_cancel_event,
                score_overlay=score_overlay,
            )
        except OptimizationCancelled as exc:
            cancelled = True
            completed = exc.completed
            all_results = exc.partial_results
        except Exception as exc:
            error = exc
            logger.exception("Universe optimisation failed: %s", exc)

        try:
            if error is not None:
                with self.output:
                    print(f"❌ Optimisation failed: {error}")
                    traceback.print_exc()
            elif cancelled:
                with self.output:
                    print(f"⏹ Optimisation cancelled after {completed} combination(s).")
            elif not all_results:
                with self.output:
                    print("❌ No valid combinations found.")
            else:
                self.optimization_results = {
                    'all': all_results,
                    'best': best,
                    'metric': self.opt_metric.value,
                    'strategy': self.strategy_select.value,
                    'universe_mode': True,
                }
                self.opt_progress.value = 100
                with self.output:
                    clear_output(wait=True)
                    print(f"✅ {len(all_results)} combinations tested.")
                    if self.wf_checkbox.value:
                        self.run_walk_forward(None, None, self.capital_input.value, None)
                    else:
                        self.display_optimization_results()
        finally:
            self._set_opt_controls_running(False)

    def run_walk_forward(self, _best=None, _base=None, capital=None, _bench=None):
        with self.output:
            data = None
            if self.mode_toggle.value == 'Multi' and self.data_dict and self.opt_ticker_dropdown.value in self.data_dict:
                data = self.data_dict[self.opt_ticker_dropdown.value].copy()
                print(f"ℹ️ Walk-forward using selected ticker: {self.opt_ticker_dropdown.value}")
            elif self.data is not None and not self.data.empty:
                data = self.data.copy()
            elif self.data_dict:
                data = next(iter(self.data_dict.values())).copy()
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
            if not wf_result:
                print("❌ Walk-forward produced no windows; check train/test windows and available history.")
                return
            if 'optimization_results' not in self.__dict__ or not self.optimization_results:
                self.optimization_results = {}
            self.optimization_results['walk_forward'] = wf_result
            self.display_optimization_results()

    def _per_ticker_regime_inputs(self):
        """Return per-ticker raw returns, regime timelines, and weights when active."""
        source = getattr(getattr(self, "regime_source", None), "value", "benchmark")
        if not (getattr(self, "mode_toggle").value == "Multi"
                and getattr(self, "regime_checkbox").value
                and getattr(self, "regime_method").value == "hmm"
                and source == "per_ticker"
                and len(getattr(self, "data_dict", None) or {}) > 1):
            return None
        orch = getattr(self, "use_orchestrator", None)
        if orch is not None and orch.value:
            return None
        results = getattr(self, "results_dict", None) or {}
        regimes = getattr(self, "regimes_dict", None) or {}
        data_dict = getattr(self, "data_dict", None) or {}
        raw_by, reg_by = {}, {}
        for ticker, entry in results.items():
            if ticker not in data_dict or ticker not in regimes:
                continue
            res = entry.get("results") if isinstance(entry, dict) else None
            if not isinstance(res, dict):
                continue
            raw = res.get("raw_returns")
            if raw is None:
                raw = res.get("returns")
            reg = regimes.get(ticker)
            if raw is None or len(raw) == 0 or reg is None or len(reg) == 0:
                continue
            raw_by[ticker] = raw
            reg_by[ticker] = reg
        if len(raw_by) < 2:
            return None
        n = len(raw_by)
        weights = {t: 1.0 / n for t in raw_by}
        return raw_by, reg_by, weights

    def _active_per_ticker_multipliers(self):
        """Return per-ticker maps only when the current regime configuration is active."""
        if not hasattr(self, "regime_multiplier_scope"):
            return None
        if getattr(self, "regime_multiplier_scope").value != "per_ticker":
            return None
        source = getattr(getattr(self, "regime_source", None), "value", "benchmark")
        if not (getattr(self, "mode_toggle").value == "Multi"
                and getattr(self, "regime_checkbox").value
                and getattr(self, "regime_method").value == "hmm"
                and source == "per_ticker"):
            return None
        maps = getattr(self, "_per_ticker_multipliers", None)
        if not isinstance(maps, dict) or not maps:
            return None
        return maps

    def optimize_multipliers(self, _btn):
        with self.output:
            clear_output()
            self._optimizing = True
            try:
                capital = self.capital_input.value
                rf_rate = self.rf_rate_input.value / 100.0
                lc = self.leverage_cost_input.value / 100.0
                metric = self.opt_metric_mult.value
                per_ticker = self._per_ticker_regime_inputs()
                regimes = None
                unique_regimes = []

                per_ticker_maps_used = False
                if per_ticker is not None:
                    raw_by, reg_by, weights = per_ticker
                    scope = getattr(getattr(self, 'regime_multiplier_scope', None), 'value', 'shared')
                    if scope == 'per_ticker':
                        shrinkage = float(getattr(self, 'regime_shrinkage').value)
                        print(f"📊 Per-ticker HMM: {len(raw_by)} tickers, per-ticker maps (shrinkage={shrinkage:.2f})")
                        result = self.optimisation_runner.optimize_per_ticker_multipliers(
                            raw_by, reg_by, weights=weights,
                            mult_grid=self.mult_grid_input.value,
                            capital=capital, rf_rate=rf_rate,
                            leverage_cost=lc, opt_metric=metric,
                            shrinkage=shrinkage,
                        )
                        if not result:
                            print("❌ Per-ticker multiplier optimisation failed.")
                            return
                        unique_regimes = result['states']
                        best_combo = result['shared_combo']
                        best_val = result['train_value']
                        test_val = result['test_value']
                        self._per_ticker_multipliers = result['ticker_multipliers']
                        self._last_per_ticker_research = result
                        per_ticker_maps_used = True
                        print("   Shared map: " + ", ".join(f"{k}={v:g}" for k, v in result['shared_multipliers'].items()))
                    else:
                        print(f"📊 Per-ticker HMM: {len(raw_by)} tickers, optimising one shared multiplier map on the portfolio")
                        best_combo, best_val, test_val, unique_regimes = (
                            self.optimisation_runner.optimize_portfolio_multipliers(
                                raw_by, reg_by, weights=weights,
                                mult_grid=self.mult_grid_input.value,
                                capital=capital, rf_rate=rf_rate,
                                leverage_cost=lc, opt_metric=metric,
                            )
                        )
                        self._per_ticker_multipliers = None
                        self._last_per_ticker_research = None
                    if not unique_regimes:
                        print("❌ No valid per-ticker regimes after alignment.")
                        return
                else:
                    self._per_ticker_multipliers = None
                    self._last_per_ticker_research = None
                    raw_rets = getattr(self, 'raw_returns', None)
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
                    regimes.index = pd.to_datetime(regimes.index).normalize()
                    raw_rets = raw_rets[~raw_rets.index.duplicated(keep='last')]
                    regimes = regimes[~regimes.index.duplicated(keep='last')]

                    common_idx = raw_rets.index.intersection(regimes.index)
                    if len(common_idx) == 0:
                        print("❌ No overlapping dates between raw returns and regimes.")
                        print(f"   raw_rets : {raw_rets.index[0].date()} → {raw_rets.index[-1].date()}  ({len(raw_rets)} rows)")
                        print(f"   regimes  : {regimes.index[0].date()} → {regimes.index[-1].date()}  ({len(regimes)} rows)")
                        print("   Tip: make sure regime analysis was run over the same date range as the backtest.")
                        return
                    raw_rets = raw_rets.loc[common_idx]
                    regimes = regimes.loc[common_idx]
                    reg_aligned = regimes.reindex(raw_rets.index, fill_value='Unknown')
                    unique_regimes = sorted(
                        [r for r in reg_aligned.unique() if pd.notna(r) and r != 'Unknown'],
                        key=lambda s: (0, int(str(s).split()[-1])) if str(s).startswith('State ') else (1, str(s)),
                    )
                    if not unique_regimes:
                        print("❌ No valid regimes after alignment.")
                        return
                    best_combo, best_val, test_val = self.optimisation_runner.optimize_multipliers(
                        raw_rets, regimes, self.mult_grid_input.value,
                        capital, rf_rate, lc, metric,
                    )

                if best_combo is None:
                    print("❌ Optimisation failed.")
                    return

                print("\n📊 Best multipliers found on training window:")
                for state, mult in zip(unique_regimes, best_combo):
                    print(f"   {state}: {mult:.2f}")
                print(f"\n  Training {metric}: {best_val:.4f}  (optimised — ignore this)")
                print(f"  Test     {metric}: {test_val:.4f}  ← use this number")
                if test_val < best_val * 0.5:
                    print("  ⚠️  Large train/test gap detected. Multipliers may be overfit — consider a coarser grid.")

                if not hasattr(self, 'optimization_results') or not self.optimization_results:
                    self.optimization_results = {}
                self.optimization_results['mult_optimization'] = {
                    'best_combo': best_combo, 'best_value': best_val,
                    'metric': metric, 'states': unique_regimes,
                    'per_ticker': per_ticker is not None,
                    'per_ticker_maps_used': per_ticker_maps_used,
                    'ticker_multipliers': self._per_ticker_multipliers if per_ticker_maps_used else None,
                    'shrinkage': float(getattr(self, 'regime_shrinkage').value) if per_ticker_maps_used else None,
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

                if not per_ticker_maps_used and np.allclose(best_combo, current, atol=1e-5):
                    print("✅ Current multipliers are already optimal.")
                    return

                if (per_ticker is None and hasattr(self, 'last_orchestrator_raw_returns')
                        and self.last_orchestrator_raw_returns is not None):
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
                            reg = reg.loc[common].shift(1).fillna("Unknown")
                            mult_series = pd.Series(1.0, index=raw.index)
                            for state, mult in zip(unique_regimes, best_combo):
                                mult_series[reg == state] = mult
                            if lc > 0:
                                excess = (mult_series - 1.0).clip(lower=0.0)
                                mult_series = mult_series - (lc / TRADING_DAYS) * excess
                            scaled_returns = raw * mult_series
                            eq_curve = capital * (1 + scaled_returns).cumprod()
                            bench_ret = self.benchmark_data.get('Returns') if self.benchmark_data is not None else None
                            new_metrics = AnalyticsEngine.calculate_metrics(
                                scaled_returns, eq_curve, bench_ret, risk_free_rate=rf_rate)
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
        display(HTML(_info_html("HMM robustness: 10 random seeds…")))
        bench = self.benchmark_data.get('Returns').dropna() if self.benchmark_data is not None and 'Returns' in self.benchmark_data.columns else None
        if bench is None:
            display(HTML(_info_html("No benchmark Returns column – skipping HMM robustness.", "warning")))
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
            display(HTML(_info_html("No valid state data.", "warning"))); return
        df = pd.DataFrame(rows)
        summary = df.groupby('state')['Sharpe'].describe().round(3).reset_index()
        display(HTML(_table_html("Sharpe by state across 10 seeds", summary)))

    def _robustness_volatility_trend(self, strat_returns, method):
        display(HTML(_info_html(f"{method.title()} robustness: varying lookback windows…")))
        bench = self.benchmark_data.get('Returns').dropna() if self.benchmark_data is not None and 'Returns' in self.benchmark_data.columns else None
        if bench is None:
            display(HTML(_info_html("No benchmark Returns column – skipping volatility robustness.", "warning")))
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
            display(HTML(_info_html("No valid data.", "warning"))); return
        df = pd.DataFrame(rows)
        pivot = df.pivot_table(index='lookback', columns='state',
                               values='Sharpe', aggfunc='first').round(3).reset_index()
        display(HTML(_table_html("Sharpe by lookback window", pivot)))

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
            clear_output(wait=True)
            if not self.results_dict:
                display(HTML(_info_html("Run a backtest first.", "warning"))); return
            df = self._build_summary_df()
            headers = [str(c) for c in df.columns]
            rows = [[esc(v) for v in row] for row in df.values.tolist()]
            heading = (
                '<div class="qrx-card"><div class="qrx-card-title">Strategy comparison</div>'
                f'<div class="qrx-muted" style="margin-bottom:8px;">Strategy: {esc(self.strategy_select.value)}</div>'
                + html_table(headers, rows, numeric_cols=range(1, len(headers))) + '</div>'
            )
            display(HTML(heading))
            sharpes = {t: d['metrics'].get('sharpe_ratio', 0) for t, d in self.results_dict.items()}
            if len(sharpes) > 1:
                try:
                    display(charts.render_figure(charts.sharpe_by_ticker(sharpes)))
                except Exception as exc:
                    display(HTML(_info_html(
                        f"Sharpe chart could not be rendered: {html_escape(exc)}", "warning",
                    )))

    def run_risk_attribution(self, _btn):
        with self.output:
            clear_output(wait=True)
            if self.results is None or not isinstance(self.results, dict):
                display(HTML(_info_html("Run a backtest first.", "warning"))); return
            if self.factor_data is None or self.factor_data.empty:
                display(HTML(_info_html("Factor data not available.", "warning"))); return
            strat_returns = self.results['returns']
            required = ['mkt_rf', 'smb', 'hml']
            missing = [c for c in required if c not in self.factor_data.columns]
            if missing:
                display(HTML(_info_html(
                    f"Missing factor columns: {html_escape(missing)}", "warning",
                ))); return
            factors = self.factor_data[required]
            display(HTML(
                '<div class="qrx-card"><div class="qrx-card-title">Risk attribution</div>'
                '<div class="qrx-muted" style="font-size:12px;">Rolling factor exposures, '
                'factor attribution, drawdown attribution and tail dependence.</div></div>'
            ))
            roll_betas = RiskAnalytics.rolling_factor_exposures(strat_returns, factors, window=252)
            if not roll_betas.empty:
                self._plot_rolling_betas(roll_betas)
            attr = RiskAnalytics.factor_attribution(strat_returns, factors)
            if attr:
                self._display_factor_attribution(attr)
            dd_attr = RiskAnalytics.drawdown_attribution(strat_returns, factors, threshold=-0.05)
            if not dd_attr.empty:
                display(HTML(_table_html("Drawdown periods and factor exposures", dd_attr)))
            if hasattr(self, 'vix_data') and self.vix_data is not None and not self.vix_data.empty:
                tail = RiskAnalytics.tail_dependence(
                    strat_returns, vix_returns=self.vix_data['Returns'].dropna())
                if tail:
                    tail_rows = [
                        [esc(k), f"{v:.4f}"] for k, v in tail.items() if not np.isnan(v)
                    ]
                    if tail_rows:
                        display(HTML(
                            '<div class="qrx-card"><div class="qrx-card-title">Tail dependence metrics</div>'
                            + html_table(["Metric", "Value"], tail_rows, numeric_cols=[1])
                            + '</div>'
                        ))
            else:
                display(HTML(_info_html("VIX data not available – skipping tail dependence.")))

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

    def run_validation(self, _btn=None):
        """Run built-in strategy validation on the selected ticker."""
        with self.validation_output:
            self.validation_output.clear_output()
            tickers = list(self.data_dict.keys()) if self.data_dict else []
            if not tickers:
                print("❌ No data available. Fetch data first.")
                return
            ticker = (self.opt_ticker_dropdown.value
                      if self.mode_toggle.value == 'Multi'
                      and getattr(self, 'opt_ticker_dropdown', None) is not None
                      and self.opt_ticker_dropdown.value in self.data_dict
                      else tickers[0])
            data = self.data_dict[ticker] if getattr(self, 'data_dict', None) else self.data
            if data is None or getattr(data, 'empty', True):
                print("❌ No data for validation.")
                return
            params = self._prepare_strategy_params()
            bench = (self.benchmark_data.get('Returns')
                     if self.benchmark_data is not None
                     and 'Returns' in self.benchmark_data.columns else None)
            display(HTML(_info_html(
                f"Validating {esc(self.strategy_select.value)} on {esc(ticker)}…"
            )))
            report = self.backtest_runner.validate(
                self.strategy_select.value, ticker, data,
                params=params, benchmark_returns=bench)
            status = "PASS" if report.overall_pass else "FAIL"
            tone = "accent" if report.overall_pass else "warning"
            rows = [["Overall", status]]
            for level, payload in [('L1', report.level_1), ('L2', report.level_2),
                                   ('L3', report.level_3)]:
                if payload:
                    rows.append([level, "pass" if payload.get('pass') else "fail"])
            display(HTML(
                '<div class="qrx-card"><div class="qrx-card-title">Validation report</div>'
                + f'<div style="margin-bottom:8px;">{info_box(f"Overall pass: {status}", tone).value}</div>'
                + html_table(["Level", "Result"], rows)
                + '</div>'
            ))

    def _clear_cache(self, _btn):
        cache_dir = default_manager.cache_dir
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

