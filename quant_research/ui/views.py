"""ui/views.py — Pure rendering into self.output. — split from ui/notebook.py (Phase 2)."""
import logging

logger = logging.getLogger(__name__)

try:
    from IPython.display import display, HTML, clear_output
except ImportError:
    display = print
    HTML = str
    clear_output = lambda: None
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from ..analytics.engine import AnalyticsEngine
from ..visualization.engine import VisualizationEngine
from ..utils import strip_timezone



class ViewsMixin:
    """Pure rendering into self.output."""

    def _show_ensemble_diagnostics(self, _btn):
        with self.ensemble_diagnostics_output:
            clear_output()
            if not hasattr(self, 'last_ml_gen') or self.last_ml_gen is None:
                print("❌ No ML model trained yet.")
                return
            ml_gen = self.last_ml_gen
            if not hasattr(ml_gen, 'ensemble_weights_history') or not ml_gen.ensemble_weights_history:
                print("ℹ️ No ensemble history available.")
                return
            history = ml_gen.ensemble_weights_history
            print(f"📊 Ensemble Diagnostics ({len(history)} windows)")
            print("=" * 60)
            all_models = sorted(set().union(*[h.get('weights', {}).keys() for h in history]))
            header = f"{'Window':>6} {'Date':>12} {'Regime':>10} " + " ".join([f"{m:>8}" for m in all_models])
            print(header)
            print("-" * len(header))
            for h in history:
                date_str = pd.Timestamp(h['date']).strftime('%Y-%m-%d') if hasattr(h['date'], 'strftime') else str(h['date'])[:10]
                weights_str = " ".join([f"{h['weights'].get(m, 0):>8.2f}" for m in all_models])
                print(f"{h['window']:>6} {date_str:>12} {h.get('regime', 'normal'):>10} {weights_str}")
            weight_series = {m: [h['weights'].get(m, 0) for h in history] for m in all_models}
            for m, series in weight_series.items():
                if any(s > 0 for s in series):
                    mean_w = np.mean(series); std_w = np.std(series)
                    cv = std_w / mean_w if mean_w > 0 else float('inf')
                    print(f"  {m}: mean={mean_w:.3f}, std={std_w:.3f}, CV={cv:.2f}")
            if any('regime' in h for h in history):
                print("\n🌊 Regime-Conditional Weights:")
                regime_groups = {}
                for h in history:
                    r = h.get('regime', 'normal')
                    regime_groups.setdefault(r, []).append(h.get('weights', {}))
                for regime, weights_list in regime_groups.items():
                    avg_weights = {}
                    for m in all_models:
                        vals = [w.get(m, 0) for w in weights_list]
                        avg_weights[m] = np.mean(vals) if any(v > 0 for v in vals) else 0
                    print(f"  {regime}: " + ", ".join([f"{m}={avg_weights[m]:.2f}" for m in all_models if avg_weights[m] > 0]))
            if len(history) > 1:
                fig, ax = plt.subplots(figsize=(12, 6))
                dates = [h['date'] for h in history]
                for m in all_models:
                    series = [h['weights'].get(m, 0) for h in history]
                    if any(s > 0 for s in series):
                        ax.plot(dates, series, label=m, marker='o', markersize=3)
                ax.set_title('Ensemble Weight Evolution'); ax.set_xlabel('Date'); ax.set_ylabel('Weight')
                ax.legend(loc='upper left', ncol=2); ax.grid(True, alpha=0.3); ax.set_ylim(0, 1)
                if any('regime' in h for h in history):
                    for i, h in enumerate(history):
                        if h.get('regime') == 'high_vol':
                            ax.axvspan(dates[i], dates[min(i+1, len(dates)-1)], alpha=0.1, color='red')
                plt.tight_layout()
                from IPython.display import display as _ipy_display
                _ipy_display(fig)
                plt.close(fig)

    def _extract_ensemble_feature_importance(self, ml_gen):
        if not hasattr(ml_gen, 'ensemble_models_') or ml_gen.ensemble_models_ is None:
            return None
        importances = {}
        feature_names = ml_gen.feature_names if hasattr(ml_gen, 'feature_names') else None
        for name, model in ml_gen.ensemble_models_:
            if hasattr(model, 'feature_importances_'):
                imp = model.feature_importances_
                if feature_names and len(imp) == len(feature_names):
                    importances[name] = dict(zip(feature_names, imp))
                else:
                    importances[name] = {f'feat_{i}': v for i, v in enumerate(imp)}
        if not importances:
            return None
        aggregated = {}; total_weight = 0
        weights = {}
        if hasattr(ml_gen, 'ensemble_diagnostics') and ml_gen.ensemble_diagnostics:
            last_window = max(ml_gen.ensemble_diagnostics.keys())
            weights = ml_gen.ensemble_diagnostics[last_window].get('final_weights', {})
        for name, feat_dict in importances.items():
            w = weights.get(name, 1.0 / len(importances))
            for feat, imp in feat_dict.items():
                aggregated[feat] = aggregated.get(feat, 0.0) + imp * w
            total_weight += w
        if total_weight > 0:
            aggregated = {k: v / total_weight for k, v in aggregated.items()}
        top_features = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)[:20]
        return {'per_model': importances, 'aggregated': aggregated, 'top_features': top_features}

    def _show_rolling_sharpe(self, _btn):
        """Display rolling Sharpe for the currently viewed ticker."""
        with self.ml_rolling_sharpe_output:
            clear_output()
            if self.results_dict and self.current_ticker in self.results_dict:
                returns = self.results_dict[self.current_ticker]['results']['returns']
            elif self.results is not None and 'returns' in self.results:
                returns = self.results['returns']
            else:
                print("❌ No backtest results available.")
                return
            if returns.empty:
                return
            rolling_sharpe = returns.rolling(252).apply(
                lambda x: np.sqrt(252) * x.mean() / x.std() if x.std() > 0 else 0,
                raw=True
            )
            plt.figure(figsize=(12, 5))
            rolling_sharpe.plot()
            plt.axhline(0, color='gray', linestyle='--', alpha=0.7)
            plt.axhline(1, color='green', linestyle=':', alpha=0.5, label='Sharpe=1')
            plt.title('Rolling 1-Year Sharpe Ratio (Out-of-Sample)')
            plt.ylabel('Sharpe')
            plt.xlabel('Date')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            fig = plt.gcf()
            from IPython.display import display as _ipy_display
            _ipy_display(fig)
            plt.close(fig)

            print(f"Mean rolling Sharpe: {rolling_sharpe.mean():.2f}")
            print(f"Std rolling Sharpe: {rolling_sharpe.std():.2f}")
            print(f"Min rolling Sharpe: {rolling_sharpe.min():.2f}")
            print(f"Max rolling Sharpe: {rolling_sharpe.max():.2f}")

    def _show_feature_importance(self, _btn):
        with self.ml_feat_importance_output:
            clear_output()
            if not hasattr(self, 'last_ml_gen') or self.last_ml_gen is None:
                print("❌ No ML model trained yet. Run an ML Alpha backtest first.")
                return

            ml_gen = self.last_ml_gen

            # ── Ensemble case ──
            if hasattr(ml_gen, 'ensemble_models_') and ml_gen.ensemble_models_ is not None:
                ensemble_imp = self._extract_ensemble_feature_importance(ml_gen)
                if ensemble_imp:
                    print("📊 Ensemble Feature Importance (Weighted Average)")
                    print("=" * 60)
                    print("\nPer-Model Top 5:")
                    for name, feats in ensemble_imp['per_model'].items():
                        top5 = sorted(feats.items(), key=lambda x: x[1], reverse=True)[:5]
                        print(f"\n  {name}:")
                        for feat, imp in top5:
                            print(f"    {feat}: {imp:.4f}")
                    print(f"\n{'Aggregated Top 10':=^60}")
                    for feat, imp in ensemble_imp['top_features'][:10]:
                        print(f"  {feat}: {imp:.4f}")
                    fig, ax = plt.subplots(figsize=(12, 8))
                    feats, imps = zip(*ensemble_imp['top_features'][:15])
                    ax.barh(range(len(feats)), imps, color='teal')
                    ax.set_yticks(range(len(feats)))
                    ax.set_yticklabels(feats)
                    ax.set_xlabel('Importance')
                    ax.set_title('Ensemble-Aggregated Feature Importance')
                    ax.invert_yaxis()
                    plt.tight_layout()
                    from IPython.display import display as _ipy_display
                    _ipy_display(fig)
                    plt.close(fig)
                else:
                    print("⚠️ Could not extract ensemble feature importances.")
                return

            # ── Single model case ──
            if not hasattr(ml_gen, 'model') or ml_gen.model is None:
                print("❌ Model not fitted.")
                return

            raw_model = ml_gen.model
            if isinstance(raw_model, list):
                print("⚠️ Model is a list but ensemble_models_ is None. Using first estimator.")
                raw_model = raw_model[0][1] if raw_model else None

            if raw_model is None or not hasattr(raw_model, 'feature_importances_'):
                print("⚠️ Model does not expose feature_importances_.")
                return

            importances   = raw_model.feature_importances_
            feature_names = (ml_gen.feature_names
                             if hasattr(ml_gen, 'feature_names') and ml_gen.feature_names
                             else None)

            if feature_names and len(importances) == len(feature_names):
                feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
            else:
                feat_imp = pd.Series(
                    importances,
                    index=[f"Feature_{i}" for i in range(len(importances))]
                ).sort_values(ascending=False)

            fig, ax = plt.subplots(figsize=(10, 6))
            feat_imp.head(20).plot(kind='barh', ax=ax)
            ax.set_title('Top 20 Feature Importances')
            ax.set_xlabel('Importance')
            ax.invert_yaxis()
            plt.tight_layout()
            from IPython.display import display as _ipy_display
            _ipy_display(fig)
            plt.close(fig)

            print("\nTop 10 features:")
            print(feat_imp.head(10).to_string())

    def _show_rolling_analytics(self, _btn):
        """Universal rolling analytics: rolling Sharpe, volatility, and drawdown."""
        with self.rolling_analytics_output:
            clear_output(wait=True)

            ticker = getattr(self, 'current_ticker', None)
            if self.results_dict and ticker in (self.results_dict or {}):
                res = self.results_dict[ticker].get('results', {})
            elif self.results:
                res = self.results
            else:
                print("❌ No backtest results available.")
                return

            returns = res.get('returns')
            if returns is None or returns.empty:
                print("❌ No returns data available.")
                return

            returns = returns.dropna()
            if len(returns) < 63:
                print("❌ Not enough data for rolling analytics (need 63+ days).")
                return

            fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)

            # Panel 1: Rolling Sharpe (63-day)
            roll_std    = returns.rolling(63).std().replace(0, np.nan)
            roll_sharpe = (returns.rolling(63).mean() / roll_std) * np.sqrt(252)
            axes[0].plot(roll_sharpe.index, roll_sharpe.values, color='steelblue', linewidth=1.2)
            axes[0].axhline(0, color='red', linestyle='--', alpha=0.5)
            axes[0].fill_between(roll_sharpe.index, roll_sharpe.values, 0,
                                 where=(roll_sharpe.fillna(0).values >= 0), alpha=0.2, color='green')
            axes[0].fill_between(roll_sharpe.index, roll_sharpe.values, 0,
                                 where=(roll_sharpe.fillna(0).values < 0), alpha=0.2, color='red')
            axes[0].set_ylabel('Rolling Sharpe (63d)')
            axes[0].set_title(f'Rolling Analytics — {ticker}', fontsize=13, fontweight='bold')
            axes[0].grid(True, alpha=0.3)

            # Panel 2: Rolling volatility (21-day annualised)
            roll_vol = returns.rolling(21).std() * np.sqrt(252)
            axes[1].plot(roll_vol.index, roll_vol.values, color='darkorange', linewidth=1.2)
            axes[1].set_ylabel('Rolling Vol (21d ann.)')
            axes[1].grid(True, alpha=0.3)

            # Panel 3: Drawdown
            equity   = (1 + returns).cumprod()
            drawdown = (equity - equity.cummax()) / equity.cummax()
            axes[2].fill_between(drawdown.index, drawdown.values, 0, alpha=0.4, color='crimson')
            axes[2].set_ylabel('Drawdown')
            axes[2].set_xlabel('Date')
            axes[2].grid(True, alpha=0.3)

            plt.tight_layout()
            from IPython.display import display as _d
            _d(fig)
            plt.close(fig)

    def display_optimization_results(self):
        if not self.optimization_results:
            return
        best = self.optimization_results.get('best')
        if best is None:
            print("⚠️ No optimisation best results to display.")
            return
        metric = self.optimization_results.get('metric', '')
        strategy = self.optimization_results.get('strategy', '')
        universe_mode = self.optimization_results.get('universe_mode', False)
        print("\n" + "=" * 70)
        print("  🔍  OPTIMISATION RESULTS")
        print("=" * 70)
        print(f"  Strategy : {strategy}")
        print(f"  Metric   : {metric}")
        if universe_mode:
            print("  Mode     : Equal-weight universe portfolio")
        if 'param3' in best and best['param3'] is not None:
            print(f"  Best P1  : {best['param1']}   Best P2: {best['param2']}   Best P3: {best['param3']}")
        else:
            print(f"  Best P1  : {best['param1']}   Best P2: {best['param2']}")
        all_results = self.optimization_results.get('all', [])
        top5 = sorted(all_results, key=lambda x: x['metric'], reverse=True)[:5] if all_results else []
        has_p3 = any('param3' in r and r['param3'] is not None for r in top5)
        if has_p3:
            print(f"\n  {'Rank':>4} {'P1':>6} {'P2':>6} {'P3':>6} {metric:>14}")
            for i, r in enumerate(top5, 1):
                p3 = r.get('param3', '')
                print(f"  {i:>4} {r['param1']:>6} {r['param2']:>6} {p3:>6} {r['metric']:>14.4f}")
        else:
            print(f"\n  {'Rank':>4} {'P1':>6} {'P2':>6} {metric:>14}")
            for i, r in enumerate(top5, 1):
                print(f"  {i:>4} {r['param1']:>6} {r['param2']:>6} {r['metric']:>14.4f}")
        if self.optimization_results.get('walk_forward'):
            wf = self.optimization_results['walk_forward']
            print(f"\n  🔄 Walk-Forward  ({wf.get('n_windows', 0)} windows)")
            print("  " + "-" * 40)
            fm = wf.get('formatted_metrics', {})
            for k, v in fm.items():
                print(f"    {k:<28} {v}")

    # =====================================================================
    #  DISPLAY RESULTS
    # =====================================================================
    def display_results(self):
        if self.results is None:
            print("❌ No results to display.")
            return
        if not self.metrics:
            print("❌ No metrics to display.")
            return
        if self.current_ticker == 'PORTFOLIO' and self.results_dict and 'PORTFOLIO' not in self.results_dict:
            self.current_ticker = next(iter(self.results_dict))
            print(f"ℹ️  Resetting current ticker to {self.current_ticker}")
        special_mode = self.current_ticker in ('PORTFOLIO', 'COMPOSITE')
        has_multiple = (self.results_dict is not None and len(self.results_dict) > 1)
        multi_mode = (not special_mode and has_multiple)
        if hasattr(self, 'ticker_view_dropdown'):
            self.ticker_view_dropdown.layout.display = '' if has_multiple else 'none'

        if special_mode:
            ticker = self.current_ticker
            res = self.results_dict[ticker]['results']
            metrics = self.results_dict[ticker]['metrics']
            data_for_display = None
        elif multi_mode:
            current_keys = list(self.results_dict.keys())
            self.ticker_view_dropdown.unobserve(self._on_ticker_view_change, 'value')
            self.ticker_view_dropdown.options = current_keys
            self.ticker_view_dropdown.value = self.current_ticker if self.current_ticker in current_keys else current_keys[0]
            self.ticker_view_dropdown.observe(self._on_ticker_view_change, 'value')
            ticker = self.ticker_view_dropdown.value
            res = self.results_dict[ticker]['results']
            metrics = self.results_dict[ticker]['metrics']
            data_for_display = self.data_dict.get(ticker) if self.data_dict else None
            self.ticker_view_dropdown.layout.display = ''
        else:
            self.ticker_view_dropdown.layout.display = '' if has_multiple else 'none'
            ticker = next(iter(self.results_dict), self.ticker_input.value.upper())
            if ticker in (self.results_dict or {}):
                res = self.results_dict[ticker]['results']
                metrics = self.results_dict[ticker]['metrics']
            else:
                res = self.results
                metrics = self.metrics
            data_for_display = self.data_dict.get(ticker) if self.data_dict else self.data

        fmt = AnalyticsEngine.format_metrics(metrics)
        self._display_header(ticker)
        returns_s = res['returns']
        if not returns_s.empty:
            print(f"\n📅 {returns_s.index[0].date()} → {returns_s.index[-1].date()}  ({len(returns_s)} trading days)")
        self._display_key_metrics(fmt)
        if not special_mode:
            self._display_exposure_metrics(fmt)
        self._display_drawdown_duration(fmt)
        if self.benchmark_data is not None and not self.benchmark_data.empty:
            self._display_benchmark_comparison(fmt)
        self._display_advanced_metrics(fmt)
        self._display_tail_risk(fmt)
        self._display_consistency(fmt)
        self._display_basic_stats(fmt)
        if 'avg_trade_return' in res and 'n_trade_days' in res:
            print("\n📈 TRADE-SPECIFIC METRICS (active days only):")
            print("-" * 40)
            print(f"  Avg return/trade-day : {res['avg_trade_return']:.2%}")
            print(f"  Trade Sharpe (ann.)  : {res.get('trade_sharpe', 0):.2f}")
            print(f"  Active trade days    : {res['n_trade_days']:,}")
        if not special_mode:
            self._display_trade_analysis(res)
        if multi_mode:
            self._display_portfolio_summary()
        if multi_mode and self.results_dict:
            self._display_multi_equity_overlay()
        bench_ret_raw = self.benchmark_data.get('Returns') if self.benchmark_data is not None else None
        self._display_visualizations(res, data_for_display)
        self._display_monte_carlo()
        self._display_regime_analysis(bench_ret_raw, res, data_for_display)
        print("\n" + "=" * 70)
        print("✅ All visualisations displayed.")
        print("=" * 70)

    # ---------- Display helpers ----------
    def _display_header(self, ticker):
        print("\n" + "=" * 70)
        print(f"  📊  PERFORMANCE REPORT — {ticker}")
        print("=" * 70)

    def _display_key_metrics(self, fmt):
        rows = [('Total Return', 'Total Return'), ('CAGR', 'Cagr'), ('Annual Volatility', 'Annual Volatility'),
                ('Sharpe Ratio', 'Sharpe Ratio'), ('Deflated Sharpe', 'Deflated Sharpe'), ('Sortino Ratio', 'Sortino Ratio'),
                ('Max Drawdown', 'Max Drawdown'), ('Calmar Ratio', 'Calmar Ratio'), ('Win Rate', 'Win Rate'),
                ('Profit Factor', 'Profit Factor'), ('Alpha', 'Alpha'), ('Beta', 'Beta')]
        print("\n🔑 KEY METRICS:")
        print("-" * 42)
        for label, key in rows:
            if key.title() in fmt:
                print(f"  {label:<22} {fmt[key.title()]}")

    def _display_exposure_metrics(self, fmt):
        rows = [('Exposure %', 'Exposure Pct'), ('Days In Market', 'Total Days In Market'),
                ('Avg Holding (days)', 'Avg Holding Days'), ('Trades / Year', 'Trades Per Year'),
                ('Return/Exposure (ann.)', 'Return Per Exposure Day Annualized'),
                ('Avg Return (in-market)', 'Avg Daily Return In Market')]
        print("\n⏱️  EXPOSURE & TURNOVER:")
        print("-" * 42)
        for label, key in rows:
            if key.title() in fmt:
                print(f"  {label:<26} {fmt[key.title()]}")

    def _display_drawdown_duration(self, fmt):
        rows = [('Max DD Duration (days)', 'Max Drawdown Duration'), ('Avg DD Duration (days)', 'Avg Drawdown Duration'),
                ('Ulcer Index', 'Ulcer Index')]
        print("\n📉 DRAWDOWN DURATION:")
        print("-" * 42)
        for label, key in rows:
            if key.title() in fmt:
                print(f"  {label:<28} {fmt[key.title()]}")

    def _display_benchmark_comparison(self, fmt):
        rows = [('Information Ratio', 'Information Ratio'), ('Up Capture', 'Up Capture'), ('Down Capture', 'Down Capture'),
                ('Batting Average', 'Batting Average'), ('Tracking Error', 'Tracking Error'), ('Treynor Ratio', 'Treynor Ratio'),
                ('R²', 'R Squared')]
        print("\n📊 VS BENCHMARK:")
        print("-" * 42)
        for label, key in rows:
            if key.title() in fmt:
                print(f"  {label:<22} {fmt[key.title()]}")

    def _display_advanced_metrics(self, fmt):
        rows = [('M-Squared', 'M Squared'), ('Appraisal Ratio', 'Appraisal Ratio'), ('Timing Coef (TM)', 'Timing Coef'),
                ('Timing p-value', 'Timing Pvalue'), ('Ljung-Box p-value', 'Lb Pvalue'), ('Tail Ratio (5%)', 'Tail Ratio'),
                ('FF Alpha (ann.)', 'Alpha Factor'), ('FF R²', 'R Squared Factor'), ('FF adj-R²', 'Adj R Squared')]
        print("\n📐 ADVANCED RISK METRICS:")
        print("-" * 42)
        for label, key in rows:
            if key.title() in fmt:
                print(f"  {label:<28} {fmt[key.title()]}")

    def _display_tail_risk(self, fmt):
        rows = [('VaR 95% (daily)', 'VaR 95% (daily)'), ('CVaR 95% (daily)', 'CVaR 95% (daily)'),
                ('VaR 99% (daily)', 'VaR 99% (daily)'), ('CVaR 99% (daily)', 'CVaR 99% (daily)'),
                ('Return/CVaR Ratio', 'Return/CVaR Ratio'), ('Annual Turnover', 'Annual Turnover'),
                ('Annual Cost Drag', 'Annual Cost Drag')]
        print("\n⚠️  TAIL RISK:")
        print("-" * 42)
        for label, key in rows:
            if key in fmt:
                print(f"  {label:<24} {fmt[key]}")

    def _display_consistency(self, fmt):
        rows = [('Max Consecutive Wins', 'Max Consecutive Wins'), ('Max Consecutive Losses', 'Max Consecutive Losses')]
        print("\n📈 CONSISTENCY:")
        print("-" * 42)
        for label, key in rows:
            if key.title() in fmt:
                print(f"  {label:<26} {fmt[key.title()]}")

    def _display_basic_stats(self, fmt):
        rows = [('Total Days', 'Total Days'), ('Positive Days', 'Positive Days'), ('Negative Days', 'Negative Days'),
                ('Best Day', 'Best Day'), ('Worst Day', 'Worst Day'), ('Avg Daily Return', 'Avg Daily Return'),
                ('Median Daily Return', 'Median Daily Return'), ('Skewness', 'Skewness'), ('Kurtosis', 'Kurtosis')]
        print("\n📊 DAILY STATISTICS:")
        print("-" * 42)
        for label, key in rows:
            if key.title() in fmt:
                print(f"  {label:<22} {fmt[key.title()]}")

    def _display_trade_analysis(self, res):
        trades = res.get('trades')
        if trades is None or trades.empty:
            print("\n  ℹ️ Continuous strategy — no discrete trades to analyse")
            return
        print("\n" + "=" * 70)
        print("  📋  TRADE ANALYSIS")
        print("=" * 70)
        print(f"\n  Total trades: {len(trades):,}")
        if 'Net_Return' in trades.columns:
            nr = trades['Net_Return'].dropna()
            if len(nr):
                print(f"  Avg return / trade : {nr.mean():.2%}")
                print(f"  Win rate           : {(nr > 0).mean():.2%}")
        if 'Holding_Days' in trades.columns:
            print(f"  Avg holding period : {trades['Holding_Days'].mean():.1f} days")
        recent = trades.tail(5).copy()
        if not recent.empty:
            disp_cols = [c for c in ['Entry_Date','Exit_Date','Position','Net_Return'] if c in recent.columns]
            df = recent[disp_cols].copy()
            if 'Net_Return' in df.columns:
                df['Net_Return'] = df['Net_Return'].apply(lambda x: f'{x:.2%}')
            for dc in ['Entry_Date', 'Exit_Date']:
                if dc in df.columns:
                    df[dc] = df[dc].apply(lambda x: pd.Timestamp(x).strftime('%Y-%m-%d') if pd.notna(x) else '')
            print(f"\n  📝 Last {len(recent)} trades:")
            print(df.to_string(index=False))

    def _build_summary_df(self) -> pd.DataFrame:
        rows = []
        for t, d in self.results_dict.items():
            m = d['metrics']
            rows.append({'Ticker': t, 'Total Return': f"{m.get('total_return', 0):.2%}",
                         'CAGR': f"{m.get('cagr', 0):.2%}", 'Sharpe': f"{m.get('sharpe_ratio', 0):.2f}",
                         'Sortino': f"{m.get('sortino_ratio', 0):.2f}", 'Calmar': f"{m.get('calmar_ratio', 0):.2f}",
                         'Max DD': f"{m.get('max_drawdown', 0):.2%}", 'Win Rate': f"{m.get('win_rate', 0):.2%}",
                         'Vol': f"{m.get('annual_volatility', 0):.2%}", 'Beta': f"{m.get('beta', 0):.2f}"})
        return pd.DataFrame(rows)

    def _display_portfolio_summary(self):
        if not self.results_dict:
            return
        print("\n" + "=" * 70)
        print("  📈  PORTFOLIO SUMMARY")
        print("=" * 70)
        pm = getattr(self, 'portfolio_metrics', None) or {}
        if pm:
            fmt = AnalyticsEngine.format_metrics(pm)
            for label, key in [('Portfolio Total Return', 'Total Return'),
                               ('Portfolio CAGR', 'Cagr'),
                               ('Portfolio Volatility', 'Annual Volatility'),
                               ('Portfolio Sharpe', 'Sharpe Ratio'),
                               ('Portfolio Max Drawdown', 'Max Drawdown')]:
                if key.title() in fmt:
                    print(f"  {label:<26} {fmt[key.title()]}")
            print("-" * 70)
        print(self._build_summary_df().to_string(index=False))

    def _display_multi_equity_overlay(self):
        print("\n📈 Multi-Ticker Equity Curve Overlay…")
        items = sorted(
            self.results_dict.items(),
            key=lambda x: x[1]['metrics'].get('sharpe_ratio') if x[1]['metrics'].get('sharpe_ratio') is not None else float('-inf'),
            reverse=True,
        )[:20]
        fig, ax = plt.subplots(figsize=(14, 6))
        for i, (ticker, d) in enumerate(items):
            ec = d['results']['equity_curve']
            ax.plot(ec.index, ec * (100.0 / ec.iloc[0]), label=ticker, linewidth=1.5, color=plt.cm.tab20(i / len(items)), alpha=0.85)
        ax.set_title('Equity Curves — Top by Sharpe', fontsize=14, fontweight='bold')
        ax.set_ylabel('Normalised Value (base 100)'); ax.set_xlabel('Date')
        ax.legend(loc='upper left', fontsize=8, ncol=max(1, len(items)//10), framealpha=0.7); ax.grid(True, alpha=0.3)
        plt.tight_layout(); from IPython.display import display as _d; _d(fig); plt.close(fig)

    def _display_visualizations(self, res, data_for_display):
        print("\n" + "="*70); print("  📊  VISUALISATIONS"); print("="*70)
        bench_curve = None
        if self.benchmark_data is not None and not self.benchmark_data.empty and 'Returns' in self.benchmark_data.columns and not res['equity_curve'].empty:
            start_val = res['equity_curve'].iloc[0]
            bench_curve = start_val * (1 + self.benchmark_data['Returns'].fillna(0)).cumprod()
        bmark_label = f"Benchmark ({self.benchmark_ticker_input.value.upper()})"
        for viz_name, viz_call in [
            ("1. 📈 Equity Curve", lambda: VisualizationEngine.create_equity_curve(res['equity_curve'], bench_curve, bmark_label)),
            ("2. 📉 Drawdown Analysis", lambda: VisualizationEngine.create_drawdown_chart(res['equity_curve'])),
            ("3. 📊 Returns Distribution", lambda: VisualizationEngine.create_returns_distribution(res['returns'])),
            ("4. 🗓️ Monthly Returns Heatmap", lambda: VisualizationEngine.create_monthly_returns_heatmap(res['returns'])),
        ]:
            print(f"\n{viz_name}…")
            try:
                viz_call()
            except Exception as e:
                print(f"⚠️ {viz_name} failed: {e}")
        if data_for_display is None or data_for_display.empty:
            print("\nℹ️ No ticker-level data for signals chart.")
        else:
            sigs = res.get('signals')
            if sigs is not None and not sigs.empty:
                print("\n5. 🎯 Price & Signals…")
                try:
                    VisualizationEngine.create_signals_chart(data_for_display, sigs)
                except Exception as e:
                    print(f"⚠️ Price & Signals chart failed: {e}")
            else:
                print("\nℹ️ No trade signals.")
        print("\n6. 📈 Rolling Risk Metrics…")
        bench_ret_roll = self.benchmark_data.get('Returns') if self.benchmark_data is not None else None
        try:
            VisualizationEngine.create_rolling_metrics(res['returns'], bench_ret_roll, window=252)
        except Exception as e:
            print(f"⚠️ Rolling Risk Metrics failed: {e}")

    def _display_monte_carlo(self):
        if self.monte_carlo_results is None:
            return
        mc = self.monte_carlo_results
        print("\n" + "=" * 70)
        print("  🎲  MONTE CARLO  (1 000 paths)")
        print("=" * 70)
        print(f"\n  {'Metric':<20} {'5%':>10} {'50%':>10} {'95%':>10}")
        print("-" * 52)
        for metric in ['cagr', 'max_drawdown', 'sharpe', 'sortino', 'calmar']:
            if metric not in mc['metrics']:
                continue
            p = mc['metrics'][metric]
            fmt = '{:>10.2%}' if metric in ('max_drawdown', 'cagr') else '{:>10.2f}'
            row = f"  {metric.replace('_',' ').title():<20}"
            for pct in [5, 50, 95]:
                row += fmt.format(p[pct])
            print(row)

        dates = mc['dates']
        ep5, ep50, ep95 = mc['equity_percentiles']
        if len(dates) != len(ep50):
            min_len = min(len(dates), len(ep50))
            dates = dates[:min_len]
            ep5 = ep5[:min_len]
            ep50 = ep50[:min_len]
            ep95 = ep95[:min_len]
        dates = strip_timezone(dates)
        dates_num = mdates.date2num(dates.to_pydatetime())

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.fill_between(dates_num, ep5, ep95,
                        color='#0d9488', alpha=0.25, label='5–95 % band')
        ax.plot(dates_num, ep50, color='#0d9488', linewidth=2, label='Median')
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        ax.set_title('Monte Carlo Equity Fan Chart', fontsize=16, fontweight='bold')
        ax.set_xlabel('Date'); ax.set_ylabel('Portfolio Value ($)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))
        plt.tight_layout()
        from IPython.display import display as _ipy_display
        _ipy_display(fig)
        plt.close(fig)

    def _display_regime_analysis(self, bench_ret_raw, res, data_for_display):
        if not (hasattr(self, 'regime_checkbox') and self.regime_checkbox.value):
            return
        if bench_ret_raw is None or bench_ret_raw.empty:
            print("\nℹ️ No benchmark data for regime analysis.")
            return

        print("\n" + "=" * 70)
        print("  📊  MARKET REGIME ANALYSIS")
        print("=" * 70)

        method = getattr(self, '_effective_regime_method', None) or self.regime_method.value

        if method == 'hmm':
            ticker = self.current_ticker
            if hasattr(self, 'regimes_dict') and ticker in self.regimes_dict:
                regimes = self.regimes_dict[ticker]
            elif hasattr(self, 'regimes') and self.regimes is not None:
                regimes = self.regimes
            else:
                print("⚠️ No cached HMM regimes. Re-running walk-forward…")
                regimes = AnalyticsEngine.hmm_regimes_walkforward(
                    bench_ret_raw,
                    n_states=self.hmm_states.value,
                    train_window=self.hmm_train.value,
                    test_window=self.hmm_test.value)
                self.regimes = regimes

            if regimes is None or regimes.empty or (regimes == 'Unknown').all():
                print("⚠️ HMM all Unknown – falling back to volatility.")
                regimes = AnalyticsEngine.classify_regimes(bench_ret_raw, method='volatility')
                method  = 'volatility'
        else:
            regimes = AnalyticsEngine.classify_regimes(bench_ret_raw, method=method, lookback=20)

        strat_ret = strip_timezone(res['returns'])
        regimes = strip_timezone(regimes)
        regimes = regimes.fillna('Unknown')

        common = strat_ret.index.intersection(regimes.index)
        if not len(common):
            print("⚠️ No overlapping dates for regime analysis.")
            return

        sr_aligned  = strat_ret.loc[common]
        reg_aligned = regimes.loc[common]
        rf_rate     = self.rf_rate_input.value / 100.0

        regime_sharpes = {}
        for regime in [r for r in reg_aligned.unique() if r != 'Unknown']:
            rr = sr_aligned[reg_aligned == regime]
            if len(rr) < 10:
                continue
            rm = AnalyticsEngine._quick_metrics(rr, rf_rate=rf_rate)
            regime_sharpes[regime] = rm.get('Sharpe', 0.0)
            n_days = len(rr)
            print(f"\n  📌 {regime.upper()} ({n_days} days):")
            print("  " + "-" * 38)
            for k, v in rm.items():
                fmt = f'{v:.2%}' if any(x in k.lower() for x in ['return','drawdown','win','rate']) else f'{v:.2f}'
                print(f"    {k:<22} {fmt}")

        if method == 'hmm':
            states = sorted([s for s in regimes.unique()
                             if isinstance(s, str) and s != 'Unknown'])
            if states:
                s2n    = {s: i for i, s in enumerate(states)}
                colors = plt.cm.tab10(np.linspace(0, 1, len(states)))
                fig, ax = plt.subplots(figsize=(14, 3))
                for st, num in s2n.items():
                    mask = (regimes == st)
                    ax.scatter(regimes.index[mask], [num] * mask.sum(),
                               color=colors[num], label=st, s=8, alpha=0.7)
                ax.set_yticks(list(s2n.values()))
                ax.set_yticklabels(list(s2n.keys()))
                ax.set_title('HMM Regime Timeline')
                ax.legend(loc='upper right', fontsize=9)
                ax.grid(True, alpha=0.3)
                plt.tight_layout()
                from IPython.display import display as _ipy_display
                _ipy_display(fig)
                plt.close(fig)

        if regime_sharpes and data_for_display is not None and not data_for_display.empty:
            best_two = sorted(regime_sharpes, key=regime_sharpes.get, reverse=True)[:2]
            price    = data_for_display['Adj Close'].reindex(common)
            regs_p   = regimes.reindex(common)
            VisualizationEngine.create_regime_price_chart(
                price=price, regimes=regs_p, highlight_states=best_two)

    def _plot_rolling_betas(self, betas_df):
        fig, ax = plt.subplots(figsize=(14, 6))
        for col in betas_df.columns:
            if col.startswith('beta_'):
                ax.plot(betas_df.index, betas_df[col], label=col.replace('beta_',''))
        ax.set_title('Rolling Factor Exposures (252-day window)'); ax.set_xlabel('Date'); ax.set_ylabel('Beta')
        ax.legend(loc='upper left'); ax.grid(True, alpha=0.3); plt.tight_layout()
        from IPython.display import display as _d; _d(fig); plt.close(fig)

    def _display_factor_attribution(self, attr):
        total_idx = strip_timezone(attr['total_cum']).index
        total_vals = attr['total_cum'].values * 100

        alpha_idx = strip_timezone(attr['alpha_cum']).index
        alpha_vals = attr['alpha_cum'].values * 100

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(total_idx, total_vals, label='Strategy', linewidth=2, color='black')
        ax.plot(alpha_idx, alpha_vals, label='Alpha', linestyle='--', color='green')

        for col, contrib in attr['factor_contrib'].items():
            idx = strip_timezone(contrib).index
            ax.plot(idx, contrib.values * 100, label=col, linestyle=':', alpha=0.7)

        ax.set_title('Cumulative Return Attribution')
        ax.set_xlabel('Date'); ax.set_ylabel('Cumulative Return (%)')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        plt.tight_layout()
        from IPython.display import display
        display(fig)
        plt.close(fig)

        print(f"\nR²: {attr['r_squared']:.3f}   Adjusted R²: {attr['adj_r_squared']:.3f}")
        print("\nFactor contributions (average daily):")
        for col, contrib in attr['factor_contrib'].items():
            print(f"  {col}: {contrib.mean():.6f}")

