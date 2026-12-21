"""ui/views.py — Pure rendering into self.output. — split from ui/notebook.py (Phase 2)."""
import logging

logger = logging.getLogger(__name__)

try:
    from IPython.display import display, HTML, clear_output
except ImportError:
    display = print
    HTML = str
    clear_output = lambda: None

import numpy as np
import pandas as pd

from ..analytics.engine import AnalyticsEngine
from ..utils import strip_timezone
from . import charts
from .components import esc, html_table, kpi_grid, info_box


def _card(title: str, body: str, subtitle: str = "") -> str:
    sub = f'<div class="qrx-card-sub">{esc(subtitle)}</div>' if subtitle else ""
    return (
        f'<div class="qrx-card"><div class="qrx-card-title">{esc(title)}</div>'
        f'{sub}{body}</div>'
    )


def _table_card(title: str, headers, rows, numeric_cols=(), subtitle: str = "") -> str:
    if not rows:
        return ""
    return _card(title, html_table(list(headers), rows, numeric_cols=numeric_cols), subtitle)


def _banner(text: str, tone: str = "neutral") -> str:
    return info_box(text, tone).value


def _metric_rows(pairs, fmt: dict, *, title_lookup: bool = True):
    rows = []
    for label, key in pairs:
        lookup = key.title() if title_lookup else key
        if lookup in fmt:
            rows.append([esc(label), esc(fmt[lookup])])
    return rows


class ViewsMixin:
    """Pure rendering into self.output."""

    def _show_ensemble_diagnostics(self, _btn):
        with self.ensemble_diagnostics_output:
            clear_output(wait=True)
            if not hasattr(self, 'last_ml_gen') or self.last_ml_gen is None:
                display(HTML(_banner("No ML model trained yet. Run an ML Alpha backtest first.")))
                return
            ml_gen = self.last_ml_gen
            history = getattr(ml_gen, 'ensemble_weights_history', None)
            if not history:
                display(HTML(_banner("No ensemble history available.")))
                return

            all_models = sorted(set().union(*[h.get('weights', {}).keys() for h in history]))
            headers = ['Window', 'Date', 'Regime'] + all_models
            history_rows = []
            for h in history:
                date_val = h.get('date')
                date_str = (pd.Timestamp(date_val).strftime('%Y-%m-%d')
                            if hasattr(date_val, 'strftime') else str(date_val)[:10])
                weights = h.get('weights', {}) or {}
                row = [str(h.get('window', '')), esc(date_str), esc(h.get('regime', 'normal'))]
                row.extend(f"{float(weights.get(m, 0) or 0):.2f}" for m in all_models)
                history_rows.append(row)

            parts = [
                _table_card(
                    f"Ensemble diagnostics ({len(history)} windows)",
                    headers, history_rows, numeric_cols=range(3, len(headers)),
                )
            ]

            summary_rows = []
            for model in all_models:
                series = [float((h.get('weights') or {}).get(model, 0) or 0) for h in history]
                if not any(v > 0 for v in series):
                    continue
                mean_w = float(np.mean(series))
                std_w = float(np.std(series))
                cv = std_w / mean_w if mean_w > 0 else float('inf')
                summary_rows.append([
                    esc(model), f"{mean_w:.3f}", f"{std_w:.3f}",
                    "∞" if not np.isfinite(cv) else f"{cv:.2f}",
                ])
            if summary_rows:
                parts.append(_table_card(
                    "Weight summary", ["Model", "Mean", "Std", "CV"],
                    summary_rows, numeric_cols=[1, 2, 3],
                ))

            if any('regime' in h for h in history):
                groups = {}
                for h in history:
                    groups.setdefault(h.get('regime', 'normal'), []).append(h.get('weights', {}) or {})
                regime_rows = []
                for regime, weights_list in groups.items():
                    row = [esc(regime)]
                    for model in all_models:
                        vals = [float(w.get(model, 0) or 0) for w in weights_list]
                        row.append(f"{np.mean(vals):.2f}" if any(v > 0 for v in vals) else "—")
                    regime_rows.append(row)
                parts.append(_table_card(
                    "Regime-conditional weights", ["Regime"] + all_models,
                    regime_rows, numeric_cols=range(1, len(all_models) + 1),
                ))

            display(HTML(''.join(parts)))
            if len(history) > 1:
                try:
                    display(charts.render_figure(charts.ensemble_weights(history, all_models)))
                except Exception as exc:
                    display(HTML(_banner(
                        f"Ensemble weight chart could not be rendered: {esc(str(exc))}",
                        "warning",
                    )))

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
        aggregated = {}
        total_weight = 0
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
            clear_output(wait=True)
            if self.results_dict and self.current_ticker in self.results_dict:
                returns = self.results_dict[self.current_ticker]['results']['returns']
            elif self.results is not None and 'returns' in self.results:
                returns = self.results['returns']
            else:
                display(HTML(_banner("No backtest results available.", "warning")))
                return
            if returns is None or returns.empty:
                display(HTML(_banner("No returns data available.", "warning")))
                return
            returns = returns.dropna()
            if len(returns) <= 252:
                display(HTML(_banner(
                    "Not enough data for rolling Sharpe (need more than 252 observations).",
                    "warning",
                )))
                return

            roll = returns.rolling(252)
            rolling_sharpe = ((roll.mean() / roll.std().replace(0, np.nan)) * np.sqrt(252)).dropna()
            if rolling_sharpe.empty:
                display(HTML(_banner("Rolling Sharpe is unavailable for this series.", "warning")))
                return

            mean_val = float(rolling_sharpe.mean())
            kpis = [
                {"label": "Mean Sharpe", "value": f"{mean_val:.2f}",
                 "tone": "positive" if mean_val > 0 else "negative"},
                {"label": "Std Dev", "value": f"{float(rolling_sharpe.std()):.2f}"},
                {"label": "Minimum", "value": f"{float(rolling_sharpe.min()):.2f}",
                 "tone": "negative" if float(rolling_sharpe.min()) < 0 else ""},
                {"label": "Maximum", "value": f"{float(rolling_sharpe.max()):.2f}",
                 "tone": "positive" if float(rolling_sharpe.max()) > 0 else ""},
            ]
            display(HTML(_card(
                "Rolling 1-Year Sharpe Ratio (Out-of-Sample)",
                kpi_grid(kpis),
            )))
            try:
                display(charts.render_figure(charts.rolling_sharpe(returns)))
            except Exception as exc:
                display(HTML(_banner(
                    f"Rolling Sharpe chart could not be rendered: {esc(str(exc))}",
                    "warning",
                )))

    def _show_feature_importance(self, _btn):
        with self.ml_feat_importance_output:
            clear_output(wait=True)
            if not hasattr(self, 'last_ml_gen') or self.last_ml_gen is None:
                display(HTML(_banner(
                    "No ML model trained yet. Run an ML Alpha backtest first.", "warning",
                )))
                return

            ml_gen = self.last_ml_gen

            # ── Ensemble case ──
            if hasattr(ml_gen, 'ensemble_models_') and ml_gen.ensemble_models_ is not None:
                ensemble_imp = self._extract_ensemble_feature_importance(ml_gen)
                if not ensemble_imp:
                    display(HTML(_banner("Could not extract ensemble feature importances.", "warning")))
                    return
                parts = []
                for name, feats in ensemble_imp['per_model'].items():
                    top5 = sorted(feats.items(), key=lambda x: x[1], reverse=True)[:5]
                    rows = [[esc(feat), f"{imp:.4f}"] for feat, imp in top5]
                    parts.append(_table_card(
                        f"{name} — top 5 features", ["Feature", "Importance"],
                        rows, numeric_cols=[1],
                    ))
                agg_rows = [[esc(feat), f"{imp:.4f}"]
                            for feat, imp in ensemble_imp['top_features'][:10]]
                parts.append(_table_card(
                    "Aggregated top 10", ["Feature", "Importance"],
                    agg_rows, numeric_cols=[1],
                ))
                display(HTML(''.join(parts)))
                try:
                    display(charts.render_figure(charts.feature_importance(
                        ensemble_imp['top_features'][:15], top=None,
                        title="Ensemble-Aggregated Feature Importance",
                    )))
                except Exception as exc:
                    display(HTML(_banner(
                        f"Feature importance chart could not be rendered: {esc(str(exc))}",
                        "warning",
                    )))
                return

            # ── Single model case ──
            if not hasattr(ml_gen, 'model') or ml_gen.model is None:
                display(HTML(_banner("Model not fitted.", "warning")))
                return

            raw_model = ml_gen.model
            if isinstance(raw_model, list):
                display(HTML(_banner(
                    "Model is a list but ensemble_models_ is None. Using first estimator.",
                    "warning",
                )))
                raw_model = raw_model[0][1] if raw_model else None

            if raw_model is None or not hasattr(raw_model, 'feature_importances_'):
                display(HTML(_banner("Model does not expose feature_importances_.", "warning")))
                return

            importances = raw_model.feature_importances_
            feature_names = (ml_gen.feature_names
                             if hasattr(ml_gen, 'feature_names') and ml_gen.feature_names
                             else None)

            if feature_names and len(importances) == len(feature_names):
                feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
            else:
                feat_imp = pd.Series(
                    importances,
                    index=[f"Feature_{i}" for i in range(len(importances))],
                ).sort_values(ascending=False)

            top_rows = [[esc(feat), f"{imp:.4f}"] for feat, imp in feat_imp.head(10).items()]
            display(HTML(_table_card(
                "Top 10 features", ["Feature", "Importance"], top_rows, numeric_cols=[1],
            )))
            try:
                display(charts.render_figure(charts.feature_importance(
                    feat_imp.head(20), top=None, title="Top 20 Feature Importances",
                )))
            except Exception as exc:
                display(HTML(_banner(
                    f"Feature importance chart could not be rendered: {esc(str(exc))}",
                    "warning",
                )))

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
                display(HTML(_banner("No backtest results available.", "warning")))
                return

            returns = res.get('returns')
            if returns is None or returns.empty:
                display(HTML(_banner("No returns data available.", "warning")))
                return

            returns = returns.dropna()
            if len(returns) < 63:
                display(HTML(_banner(
                    "Not enough data for rolling analytics (need 63+ observations).",
                    "warning",
                )))
                return

            try:
                fig = charts.rolling_analytics(
                    returns, title=f"Rolling Analytics — {ticker or 'Strategy'}",
                )
                display(charts.render_figure(fig))
            except Exception as exc:
                display(HTML(_banner(
                    f"Rolling analytics could not be rendered: {esc(str(exc))}",
                    "warning",
                )))

    def display_optimization_results(self):
        if not self.optimization_results:
            return
        best = self.optimization_results.get('best')
        if best is None:
            with self.optimisation_output:
                clear_output(wait=True)
                display(HTML('<div class="qrx-empty">No best optimisation result to display.</div>'))
            return
        metric = self.optimization_results.get('metric', '')
        strategy = self.optimization_results.get('strategy', '')
        universe_mode = self.optimization_results.get('universe_mode', False)
        all_results = self.optimization_results.get('all', [])
        best_rows = []
        for key in ('param1', 'param2', 'param3', 'metric'):
            if key in best and best.get(key) is not None:
                label = {'param1': 'Parameter 1', 'param2': 'Parameter 2', 'param3': 'Parameter 3',
                         'metric': metric}.get(key, key)
                value = f"{best[key]:.4f}" if key == 'metric' and isinstance(best[key], (int, float)) else best[key]
                best_rows.append([esc(label), esc(value)])
        top = sorted(all_results, key=lambda x: x.get('metric', float('-inf')), reverse=True)[:10] if all_results else []
        has_p3 = any(r.get('param3') is not None for r in top)
        headers = ['Rank', 'P1', 'P2'] + (['P3'] if has_p3 else []) + [metric or 'Score']
        rows = []
        for i, r in enumerate(top, 1):
            row = [str(i), esc(r.get('param1', '')), esc(r.get('param2', ''))]
            if has_p3:
                row.append(esc(r.get('param3', '')))
            score = r.get('metric')
            row.append(f"{score:.4f}" if isinstance(score, (int, float)) else esc(score))
            rows.append(row)
        html_parts = [
            '<div class="qrx-card"><div class="qrx-card-title">Optimisation result</div>'
            f'<div style="font-size:16px;font-weight:700;">{esc(strategy)} · {esc(metric)}</div>'
            f'<div class="qrx-muted" style="margin-top:4px;">{"Equal-weight universe portfolio" if universe_mode else "Single-ticker optimisation"} · {len(all_results):,} combinations</div>'
            '<div style="margin-top:12px;">' + html_table(['Field', 'Value'], best_rows) + '</div></div>'
        ]
        if rows:
            html_parts.append('<div class="qrx-card"><div class="qrx-card-title">Top combinations</div>'
                              + html_table(headers, rows, numeric_cols=range(1, len(headers))) + '</div>')
        wf = self.optimization_results.get('walk_forward')
        if wf:
            wf_rows = [[esc(k), esc(v)] for k, v in (wf.get('formatted_metrics') or {}).items()]
            html_parts.append('<div class="qrx-card"><div class="qrx-card-title">Walk-forward</div>'
                              + html_table(['Metric', 'Value'], wf_rows) + '</div>')
        target = getattr(self, 'optimisation_output', None)
        if target is not None:
            with target:
                clear_output(wait=True)
                display(HTML(''.join(html_parts)))
        else:
            display(HTML(''.join(html_parts)))

    # =====================================================================
    #  DISPLAY RESULTS
    # =====================================================================
    def _tone(self, value, *, positive_above=0.0, invert=False):
        try:
            v = float(value)
        except (TypeError, ValueError):
            return ""
        if not np.isfinite(v):
            return ""
        good = (v < 0) if invert else (v > positive_above)
        return "positive" if good else ("negative" if v != 0 else "")

    def _render_overview(self, ticker, res, metrics, fmt, special_mode, multi_mode):
        m = metrics or {}
        returns_s = res.get("returns", pd.Series(dtype=float))
        if not returns_s.empty:
            period = f"{returns_s.index[0].date()} → {returns_s.index[-1].date()}"
            days = f"{len(returns_s):,} trading days"
        else:
            period, days = "—", "—"
        kpis = [
            {"label": "Total Return", "value": fmt.get("Total Return", "—"),
             "tone": self._tone(m.get("total_return"))},
            {"label": "CAGR", "value": fmt.get("Cagr", "—"),
             "tone": self._tone(m.get("cagr"))},
            {"label": "Sharpe", "value": fmt.get("Sharpe Ratio", "—"),
             "tone": self._tone(m.get("sharpe_ratio"))},
            {"label": "Max Drawdown", "value": fmt.get("Max Drawdown", "—"),
             "tone": self._tone(m.get("max_drawdown"), invert=True)},
            {"label": "Volatility", "value": fmt.get("Annual Volatility", "—"), "tone": ""},
            {"label": "Win Rate", "value": fmt.get("Win Rate", "—"), "tone": ""},
            {"label": "Sortino", "value": fmt.get("Sortino Ratio", "—"),
             "tone": self._tone(m.get("sortino_ratio"))},
            {"label": "Exposure", "value": fmt.get("Exposure Pct", "—"), "tone": ""},
        ]
        summary_rows = [
            ["View", esc(ticker)],
            ["Strategy", esc(getattr(self, "strategy_select").value if hasattr(self, "strategy_select") else "—")],
            ["Period", esc(period)],
            ["Observations", esc(days)],
            ["Capital", f"${float(getattr(self, 'capital_input').value):,.0f}" if hasattr(self, "capital_input") else "—"],
            ["Benchmark", esc(getattr(self, "benchmark_ticker_input").value if hasattr(self, "benchmark_ticker_input") else "—")],
        ]
        summary_table = html_table(["Field", "Value"], summary_rows)
        benchmark_rows = []
        for key in ["Alpha", "Beta", "Information Ratio", "Tracking Error", "Up Capture", "Down Capture"]:
            if key in fmt:
                benchmark_rows.append([esc(key), esc(fmt[key])])
        details = ""
        if benchmark_rows:
            details = (
                '<div class="qrx-card" style="margin-top:12px;"><div class="qrx-card-title">Benchmark comparison</div>'
                + html_table(["Metric", "Value"], benchmark_rows) + '</div>'
            )
        risk_rows = []
        for key in ["Deflated Sharpe", "Calmar Ratio", "Profit Factor", "Max Drawdown Date", "VaR 95% (daily)", "CVaR 95% (daily)"]:
            if key in fmt:
                risk_rows.append([esc(key), esc(fmt[key])])
        risk_table = ""
        if risk_rows:
            risk_table = (
                '<div class="qrx-card" style="margin-top:12px;"><div class="qrx-card-title">Risk snapshot</div>'
                + html_table(["Metric", "Value"], risk_rows) + '</div>'
            )
        return (
            '<div class="qrx-card"><div style="display:flex;align-items:center;justify-content:space-between;gap:12px;">'
            f'<div><div class="qrx-card-title">Performance overview</div><div style="font-size:18px;font-weight:700;">{esc(ticker)}</div></div>'
            f'<div class="qrx-muted" style="font-size:12px;text-align:right;">{esc(period)}<br>{esc(days)}</div></div>'
            + kpi_grid(kpis) + '</div>'
            + '<div class="qrx-card" style="margin-top:0;"><div class="qrx-card-title">Run context</div>'
            + summary_table + '</div>'
            + details + risk_table
        )

    def display_results(self):
        if self.results is None:
            display(HTML(_banner("No results to display.", "warning")))
            return
        if not self.metrics:
            display(HTML(_banner("No metrics to display.", "warning")))
            return
        if self.current_ticker == 'PORTFOLIO' and self.results_dict and 'PORTFOLIO' not in self.results_dict:
            self.current_ticker = next(iter(self.results_dict))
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
        overview_html = self._render_overview(ticker, res, metrics, fmt, special_mode, multi_mode)

        with self.overview_output:
            clear_output(wait=True)
            display(HTML(overview_html))

        with self.charts_output:
            clear_output(wait=True)
            self._display_visualizations(res, data_for_display)
            if multi_mode:
                self._display_multi_equity_overlay()

        with self.risk_output:
            clear_output(wait=True)
            parts = [self._display_header(ticker)]
            if not special_mode:
                parts.append(self._display_exposure_metrics(fmt))
            parts.append(self._display_drawdown_duration(fmt))
            if self.benchmark_data is not None and not self.benchmark_data.empty:
                parts.append(self._display_benchmark_comparison(fmt))
            parts.extend([
                self._display_advanced_metrics(fmt),
                self._display_tail_risk(fmt),
                self._display_consistency(fmt),
                self._display_basic_stats(fmt),
            ])
            if 'avg_trade_return' in res and 'n_trade_days' in res:
                trade_rows = [
                    ["Avg return / trade-day", f"{res['avg_trade_return']:.2%}"],
                    ["Trade Sharpe (ann.)", f"{res.get('trade_sharpe', 0):.2f}"],
                    ["Active trade days", f"{res['n_trade_days']:,}"],
                ]
                parts.append(_table_card(
                    "Trade-specific metrics (active days only)",
                    ["Metric", "Value"], trade_rows, numeric_cols=[1],
                ))
            if not special_mode:
                parts.append(self._display_trade_analysis(res))
            if multi_mode:
                parts.append(self._display_portfolio_summary())
            display(HTML(''.join(part for part in parts if part)))
            bench_ret_raw = self.benchmark_data.get('Returns') if self.benchmark_data is not None else None
            self._display_monte_carlo()
            self._display_regime_analysis(bench_ret_raw, res, data_for_display)
        with self.output:
            print(f"✅ Results ready for {ticker}. See the workspace tabs for KPIs, charts, and detailed risk.")

    # ---------- Display helpers ----------
    def _display_header(self, ticker):
        return _card(
            "Risk & trade report",
            f'<div style="font-size:18px;font-weight:700;">{esc(ticker)}</div>',
        )

    def _display_key_metrics(self, fmt):
        rows = _metric_rows([
            ('Total Return', 'Total Return'), ('CAGR', 'Cagr'),
            ('Annual Volatility', 'Annual Volatility'), ('Sharpe Ratio', 'Sharpe Ratio'),
            ('Deflated Sharpe', 'Deflated Sharpe'), ('Sortino Ratio', 'Sortino Ratio'),
            ('Max Drawdown', 'Max Drawdown'), ('Calmar Ratio', 'Calmar Ratio'),
            ('Win Rate', 'Win Rate'), ('Profit Factor', 'Profit Factor'),
            ('Alpha', 'Alpha'), ('Beta', 'Beta'),
        ], fmt)
        return _table_card("Key metrics", ["Metric", "Value"], rows, numeric_cols=[1])

    def _display_exposure_metrics(self, fmt):
        rows = _metric_rows([
            ('Exposure %', 'Exposure Pct'), ('Days In Market', 'Total Days In Market'),
            ('Avg Holding (days)', 'Avg Holding Days'), ('Trades / Year', 'Trades Per Year'),
            ('Return/Exposure (ann.)', 'Return Per Exposure Day Annualized'),
            ('Avg Return (in-market)', 'Avg Daily Return In Market'),
        ], fmt)
        return _table_card("Exposure & turnover", ["Metric", "Value"], rows, numeric_cols=[1])

    def _display_drawdown_duration(self, fmt):
        rows = _metric_rows([
            ('Max DD Duration (days)', 'Max Drawdown Duration'),
            ('Avg DD Duration (days)', 'Avg Drawdown Duration'),
            ('Ulcer Index', 'Ulcer Index'),
        ], fmt)
        return _table_card("Drawdown duration", ["Metric", "Value"], rows, numeric_cols=[1])

    def _display_benchmark_comparison(self, fmt):
        rows = _metric_rows([
            ('Information Ratio', 'Information Ratio'), ('Up Capture', 'Up Capture'),
            ('Down Capture', 'Down Capture'), ('Batting Average', 'Batting Average'),
            ('Tracking Error', 'Tracking Error'), ('Treynor Ratio', 'Treynor Ratio'),
            ('R²', 'R Squared'),
        ], fmt)
        return _table_card("Vs benchmark", ["Metric", "Value"], rows, numeric_cols=[1])

    def _display_advanced_metrics(self, fmt):
        rows = _metric_rows([
            ('M-Squared', 'M Squared'), ('Appraisal Ratio', 'Appraisal Ratio'),
            ('Timing Coef (TM)', 'Timing Coef'), ('Timing p-value', 'Timing Pvalue'),
            ('Ljung-Box p-value', 'Lb Pvalue'), ('Tail Ratio (5%)', 'Tail Ratio'),
            ('FF Alpha (ann.)', 'Alpha Factor'), ('FF R²', 'R Squared Factor'),
            ('FF adj-R²', 'Adj R Squared'),
        ], fmt)
        return _table_card("Advanced risk metrics", ["Metric", "Value"], rows, numeric_cols=[1])

    def _display_tail_risk(self, fmt):
        rows = _metric_rows([
            ('VaR 95% (daily)', 'VaR 95% (daily)'), ('CVaR 95% (daily)', 'CVaR 95% (daily)'),
            ('VaR 99% (daily)', 'VaR 99% (daily)'), ('CVaR 99% (daily)', 'CVaR 99% (daily)'),
            ('Return/CVaR Ratio', 'Return/CVaR Ratio'), ('Annual Turnover', 'Annual Turnover'),
            ('Annual Cost Drag', 'Annual Cost Drag'),
        ], fmt, title_lookup=False)
        return _table_card("Tail risk", ["Metric", "Value"], rows, numeric_cols=[1])

    def _display_consistency(self, fmt):
        rows = _metric_rows([
            ('Max Consecutive Wins', 'Max Consecutive Wins'),
            ('Max Consecutive Losses', 'Max Consecutive Losses'),
        ], fmt)
        return _table_card("Consistency", ["Metric", "Value"], rows, numeric_cols=[1])

    def _display_basic_stats(self, fmt):
        rows = _metric_rows([
            ('Total Days', 'Total Days'), ('Positive Days', 'Positive Days'),
            ('Negative Days', 'Negative Days'), ('Best Day', 'Best Day'),
            ('Worst Day', 'Worst Day'), ('Avg Daily Return', 'Avg Daily Return'),
            ('Median Daily Return', 'Median Daily Return'),
            ('Skewness', 'Skewness'), ('Kurtosis', 'Kurtosis'),
        ], fmt)
        return _table_card("Daily statistics", ["Metric", "Value"], rows, numeric_cols=[1])

    def _display_trade_analysis(self, res):
        trades = res.get('trades')
        if trades is None or trades.empty:
            return _card(
                "Trade analysis",
                _banner("Continuous strategy — no discrete trades to analyse."),
            )
        summary_rows = [["Total trades", f"{len(trades):,}"]]
        if 'Net_Return' in trades.columns:
            nr = trades['Net_Return'].dropna()
            if len(nr):
                summary_rows.append(["Avg return / trade", f"{nr.mean():.2%}"])
                summary_rows.append(["Win rate", f"{(nr > 0).mean():.2%}"])
        if 'Holding_Days' in trades.columns:
            summary_rows.append(["Avg holding period", f"{trades['Holding_Days'].mean():.1f} days"])
        parts = [_table_card(
            "Trade analysis summary", ["Metric", "Value"],
            summary_rows, numeric_cols=[1],
        )]

        recent = trades.tail(5).copy()
        if not recent.empty:
            disp_cols = [c for c in ['Entry_Date', 'Exit_Date', 'Position', 'Net_Return']
                         if c in recent.columns]
            rows = []
            for _, row in recent.iterrows():
                out_row = []
                for col in disp_cols:
                    val = row[col]
                    if col == 'Net_Return':
                        try:
                            out_row.append(f"{float(val):.2%}" if pd.notna(val) else "")
                        except (TypeError, ValueError):
                            out_row.append(esc(val))
                    elif col in ('Entry_Date', 'Exit_Date'):
                        out_row.append(
                            pd.Timestamp(val).strftime('%Y-%m-%d') if pd.notna(val) else ""
                        )
                    else:
                        out_row.append(esc(val))
                rows.append(out_row)
            headers = [c.replace('_', ' ') for c in disp_cols]
            numeric_cols = [i for i, c in enumerate(disp_cols) if c == 'Net_Return']
            table = _table_card(
                f"Last {len(recent)} trades", headers, rows, numeric_cols=numeric_cols,
            )
            if table:
                parts.append(table)
        return ''.join(parts)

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
            return ""
        parts = []
        pm = getattr(self, 'portfolio_metrics', None) or {}
        if pm:
            fmt = AnalyticsEngine.format_metrics(pm)
            rows = _metric_rows([
                ('Portfolio Total Return', 'Total Return'), ('Portfolio CAGR', 'Cagr'),
                ('Portfolio Volatility', 'Annual Volatility'), ('Portfolio Sharpe', 'Sharpe Ratio'),
                ('Portfolio Max Drawdown', 'Max Drawdown'),
            ], fmt)
            parts.append(_table_card(
                "Portfolio metrics", ["Metric", "Value"], rows, numeric_cols=[1],
            ))
        summary_df = self._build_summary_df()
        if not summary_df.empty:
            headers = [str(c) for c in summary_df.columns]
            rows = [[esc(v) for v in row] for row in summary_df.values.tolist()]
            parts.append(_table_card(
                "Portfolio summary", headers, rows,
                numeric_cols=range(1, len(headers)),
            ))
        return ''.join(parts)

    def _display_multi_equity_overlay(self):
        items = sorted(
            self.results_dict.items(),
            key=lambda x: x[1]['metrics'].get('sharpe_ratio') if x[1]['metrics'].get('sharpe_ratio') is not None else float('-inf'),
            reverse=True,
        )[:20]
        curves = {}
        for ticker, data in items:
            eq = data['results'].get('equity_curve')
            if eq is not None and not eq.empty:
                curves[ticker] = eq
        if not curves:
            display(HTML(_banner("No equity curves available for the overlay.", "neutral")))
            return
        try:
            fig = charts.equity_overlay(curves)
            display(charts.render_figure(fig))
        except Exception as exc:
            display(HTML(_banner(
                f"Equity overlay could not be rendered: {esc(str(exc))}", "warning",
            )))

    def _display_visualizations(self, res, data_for_display):
        equity = res.get('equity_curve')
        bench_curve = None
        benchmark_data = getattr(self, 'benchmark_data', None)
        if (benchmark_data is not None and not benchmark_data.empty
                and 'Returns' in benchmark_data.columns
                and equity is not None and not equity.empty):
            start_val = float(equity.iloc[0])
            bench_curve = start_val * (1 + benchmark_data['Returns'].fillna(0)).cumprod()
        benchmark_ticker = getattr(self, 'benchmark_ticker_input', None)
        bench_name = benchmark_ticker.value.upper() if benchmark_ticker is not None else "Benchmark"
        bmark_label = f"Benchmark ({bench_name})"

        chart_specs = [
            ("Equity curve", lambda: charts.equity_curve(equity, bench_curve, bmark_label)),
            ("Drawdown analysis", lambda: charts.drawdown(equity)),
            ("Returns distribution", lambda: charts.returns_distribution(res.get('returns'))),
            ("Monthly returns heatmap", lambda: charts.monthly_heatmap(res.get('returns'))),
        ]
        for name, builder in chart_specs:
            try:
                display(charts.render_figure(builder()))
            except Exception as exc:
                display(HTML(_banner(
                    f"{esc(name)} could not be rendered: {esc(str(exc))}", "warning",
                )))

        if data_for_display is None or data_for_display.empty:
            display(HTML(_banner("No ticker-level data for the signals chart.", "neutral")))
        else:
            sigs = res.get('signals')
            if sigs is not None and not sigs.empty:
                try:
                    display(charts.render_figure(charts.signals(data_for_display, sigs)))
                except Exception as exc:
                    display(HTML(_banner(
                        f"Price & signals chart could not be rendered: {esc(str(exc))}",
                        "warning",
                    )))
            else:
                display(HTML(_banner("No trade signals to plot for this run.", "neutral")))

        bench_ret_roll = benchmark_data.get('Returns') if benchmark_data is not None else None
        try:
            display(charts.render_figure(
                charts.rolling_metrics(res.get('returns'), bench_ret_roll, window=252)
            ))
        except Exception as exc:
            display(HTML(_banner(
                f"Rolling risk metrics could not be rendered: {esc(str(exc))}", "warning",
            )))

    def _display_monte_carlo(self):
        if self.monte_carlo_results is None:
            return
        mc = self.monte_carlo_results
        rows = []
        metrics = mc.get('metrics', {}) if isinstance(mc, dict) else {}
        for metric in ['cagr', 'max_drawdown', 'sharpe', 'sortino', 'calmar']:
            if metric not in metrics or not isinstance(metrics[metric], dict):
                continue
            p = metrics[metric]
            pct = metric in ('max_drawdown', 'cagr')
            cells = []
            for pct_key in (5, 50, 95):
                val = p.get(pct_key, float('nan'))
                try:
                    val_f = float(val)
                    cells.append(f"{val_f:.2%}" if pct else f"{val_f:.2f}")
                except (TypeError, ValueError):
                    cells.append("—")
            rows.append([esc(metric.replace('_', ' ').title())] + cells)
        if rows:
            display(HTML(_table_card(
                "Monte Carlo (1,000 paths)", ["Metric", "5%", "50%", "95%"],
                rows, numeric_cols=[1, 2, 3],
            )))
        else:
            display(HTML(_banner("No Monte Carlo metrics available.", "neutral")))
        try:
            display(charts.render_figure(charts.monte_carlo_fan(mc)))
        except Exception as exc:
            display(HTML(_banner(
                f"Monte Carlo fan chart could not be rendered: {esc(str(exc))}", "warning",
            )))

    def _display_regime_analysis(self, bench_ret_raw, res, data_for_display):
        if not (hasattr(self, 'regime_checkbox') and self.regime_checkbox.value):
            return
        if bench_ret_raw is None or bench_ret_raw.empty:
            display(HTML(_banner("No benchmark data for regime analysis.", "neutral")))
            return

        method = getattr(self, '_effective_regime_method', None) or self.regime_method.value
        notes = []
        if method == 'hmm':
            ticker = self.current_ticker
            if hasattr(self, 'regimes_dict') and ticker in self.regimes_dict:
                regimes = self.regimes_dict[ticker]
            elif hasattr(self, 'regimes') and self.regimes is not None:
                regimes = self.regimes
            else:
                notes.append("No cached HMM regimes — running walk-forward HMM.")
                regimes = AnalyticsEngine.hmm_regimes_walkforward(
                    bench_ret_raw,
                    n_states=self.hmm_states.value,
                    train_window=self.hmm_train.value,
                    test_window=self.hmm_test.value)
                self.regimes = regimes

            if regimes is None or regimes.empty or (regimes == 'Unknown').all():
                notes.append("HMM produced only Unknown — falling back to volatility regimes.")
                regimes = AnalyticsEngine.classify_regimes(bench_ret_raw, method='volatility')
                method = 'volatility'
        else:
            regimes = AnalyticsEngine.classify_regimes(bench_ret_raw, method=method, lookback=20)

        strat_ret = strip_timezone(res['returns'])
        regimes = strip_timezone(regimes).fillna('Unknown')
        common = strat_ret.index.intersection(regimes.index)
        if not len(common):
            display(HTML(_banner("No overlapping dates for regime analysis.", "warning")))
            return

        sr_aligned = strat_ret.loc[common]
        reg_aligned = regimes.loc[common]
        rf_rate = self.rf_rate_input.value / 100.0

        parts = [_banner(esc(note), "neutral") for note in notes]
        regime_sharpes = {}
        regime_cards = []
        for regime in [r for r in reg_aligned.unique() if r != 'Unknown']:
            rr = sr_aligned[reg_aligned == regime]
            if len(rr) < 10:
                continue
            rm = AnalyticsEngine._quick_metrics(rr, rf_rate=rf_rate)
            regime_sharpes[regime] = rm.get('Sharpe', 0.0)
            rows = []
            for k, v in rm.items():
                try:
                    value = float(v)
                    fmt_val = (f'{value:.2%}'
                               if any(x in k.lower() for x in ['return', 'drawdown', 'win', 'rate'])
                               else f'{value:.2f}')
                except (TypeError, ValueError):
                    fmt_val = esc(v)
                rows.append([esc(k), fmt_val])
            regime_cards.append(_table_card(
                f"{str(regime).upper()} ({len(rr)} days)", ["Metric", "Value"],
                rows, numeric_cols=[1],
            ))
        if regime_cards:
            parts.append('<div class="qrx-card"><div class="qrx-card-title">Market regime analysis</div>'
                         '<div class="qrx-muted" style="font-size:12px;">'
                         f'Method: {esc(method)} · {len(common):,} overlapping days</div></div>')
            parts.extend(regime_cards)
        if parts:
            display(HTML(''.join(parts)))

        if method == 'hmm':
            states = sorted([s for s in regimes.unique()
                             if isinstance(s, str) and s != 'Unknown'])
            if states:
                try:
                    display(charts.render_figure(charts.regime_timeline(regimes)))
                except Exception as exc:
                    display(HTML(_banner(
                        f"HMM regime timeline could not be rendered: {esc(str(exc))}",
                        "warning",
                    )))

        if regime_sharpes and data_for_display is not None and not data_for_display.empty:
            best_two = sorted(regime_sharpes, key=regime_sharpes.get, reverse=True)[:2]
            price_col = 'Adj Close' if 'Adj Close' in data_for_display.columns else 'Close'
            if price_col in data_for_display.columns:
                price = data_for_display[price_col].reindex(common)
                regs_p = regimes.reindex(common)
                try:
                    display(charts.render_figure(charts.regime_price(
                        price=price, regimes=regs_p, highlight_states=best_two,
                    )))
                except Exception as exc:
                    display(HTML(_banner(
                        f"Regime price chart could not be rendered: {esc(str(exc))}",
                        "warning",
                    )))

    def _plot_rolling_betas(self, betas_df):
        try:
            display(charts.render_figure(charts.rolling_betas(betas_df)))
        except Exception as exc:
            display(HTML(_banner(
                f"Rolling factor exposures could not be rendered: {esc(str(exc))}",
                "warning",
            )))

    def _display_factor_attribution(self, attr):
        if not attr:
            return
        try:
            display(charts.render_figure(charts.factor_attribution(attr)))
        except Exception as exc:
            display(HTML(_banner(
                f"Factor attribution chart could not be rendered: {esc(str(exc))}",
                "warning",
            )))
        stats_rows = []
        for label, key in [("R²", "r_squared"), ("Adjusted R²", "adj_r_squared")]:
            val = attr.get(key)
            try:
                stats_rows.append([esc(label), f"{float(val):.3f}"])
            except (TypeError, ValueError):
                stats_rows.append([esc(label), "—"])
        parts = [_table_card(
            "Factor attribution statistics", ["Metric", "Value"],
            stats_rows, numeric_cols=[1],
        )]
        contrib_rows = []
        for col, contrib in (attr.get('factor_contrib') or {}).items():
            try:
                value = f"{float(contrib.mean()):.6f}"
            except (TypeError, ValueError, AttributeError):
                value = "—"
            contrib_rows.append([esc(col), value])
        parts.append(_table_card(
            "Factor contributions (average daily)", ["Factor", "Contribution"],
            contrib_rows, numeric_cols=[1],
        ))
        display(HTML(''.join(part for part in parts if part)))
