"""ui/widgets.py — Widget construction (no I/O, no runners). — split from ui/notebook.py (Phase 2)."""
import logging
from datetime import datetime, timedelta
import pandas as pd
from typing import Dict, List

logger = logging.getLogger(__name__)

import ipywidgets as widgets
from ipywidgets import VBox, HBox, Layout
try:
    from IPython.display import display, HTML, clear_output
except ImportError:
    display = print
    HTML = str
    clear_output = lambda: None
from ..backtesting.plugin_runner import PluginBacktestRunner
from ..core import PluginRegistry
from ..plugins.strategies.legacy_adapter import (
    BuyHoldAdapter, MACrossoverAdapter, RSIAdapter, MeanReversionAdapter,
    MomentumAdapter, MACDAdapter, CompositeAdapter, LongShortAdapter,
    MLAlphaAdapter, RankingAlphaAdapter, HullSuiteAdapter,
)
from .schema_ui import plugin_ui
from .components import empty_state, esc, ticker_chips_html
from ..config.constants import DEFAULT_MULTI_UNIVERSE_TEXT



class WidgetsMixin:
    """Widget construction (no I/O, no runners)."""

    # =====================================================================
    #  WIDGET SETUP
    # =====================================================================
    def _setup_plugin_registry(self):
        """Build the plugin registry with all legacy adapters."""
        try:
            r = PluginRegistry()
            for cls in [BuyHoldAdapter, MACrossoverAdapter, RSIAdapter,
                        MeanReversionAdapter, MomentumAdapter, MACDAdapter,
                        CompositeAdapter, LongShortAdapter,
                        MLAlphaAdapter, RankingAlphaAdapter, HullSuiteAdapter]:
                r.register(cls)
            self._plugin_registry = r
            self.backtest_runner = PluginBacktestRunner(registry=r)
        except Exception as e:
            logger.warning("Plugin registry setup failed: %s", e)
            self._plugin_registry = None

    def setup_widgets(self):
        # Header is now displayed via show() method
        pass

        # ── Ticker inputs ──────────────────────────────────────────────
        self.ticker_input = widgets.Text(
            value='AAPL', description='Ticker:',
            style={'description_width': '120px'}, layout=Layout(width='300px'))

        self.multi_ticker_input = widgets.Textarea(
            value=DEFAULT_MULTI_UNIVERSE_TEXT,
            description='Tickers (multi):',
            style={'description_width': '120px'},
            layout=Layout(width='400px', height='80px'))

        self.max_tickers = widgets.IntText(
            value=50, step=1,
            description='Max tickers:',
            style={'description_width': '120px'}, layout=Layout(width='250px'))
        self.max_tickers_box = HBox([self.max_tickers])

        self.mode_toggle = widgets.ToggleButtons(
            options=['Single', 'Multi'], value='Single',
            description='Mode:', style={'description_width': '120px'})

        # ── Dates & capital ───────────────────────────────────────────
        self.start_date = widgets.DatePicker(
            value=datetime.now() - timedelta(days=5 * 365),
            description='Start Date:',
            style={'description_width': '120px'}, layout=Layout(width='300px'))

        self.end_date = widgets.DatePicker(
            value=datetime.now(),
            description='End Date:',
            style={'description_width': '120px'}, layout=Layout(width='300px'))

        self.capital_input = widgets.FloatText(
            value=1_000_000, description='Capital ($):',
            style={'description_width': '120px'}, layout=Layout(width='300px'))

        # ── Costs & rates ─────────────────────────────────────────────
        self.commission_input = widgets.FloatText(
            value=0.001, step=0.0001,
            description='Commission (fraction):',
            style={'description_width': '130px'}, layout=Layout(width='280px'))

        self.slippage_input = widgets.FloatText(
            value=0.001, step=0.0001,
            description='Slippage (fraction):',
            style={'description_width': '130px'}, layout=Layout(width='280px'))

        self.leverage_cost_input = widgets.FloatText(
            value=1.5, step=0.1,
            description='Leverage cost (annual %):',
            style={'description_width': '130px'}, layout=Layout(width='280px'))

        self.rf_rate_input = widgets.FloatText(
            value=3.0, step=0.1,
            description='Risk-Free Rate (%/yr):',
            style={'description_width': '130px'}, layout=Layout(width='280px'))

        self.use_market_impact = widgets.Checkbox(
            value=False, description='Enable market impact model',
            tooltip='Apply a square-root market impact cost based on order size versus average daily volume.',
            style={'description_width': 'initial'}, layout=Layout(width='300px'))
        self.market_impact_coef = widgets.FloatText(
            value=0.1, step=0.01, description='Impact coefficient:',
            tooltip='Scales the market impact cost. Higher values assume more price impact per unit of ADV.',
            style={'description_width': '130px'}, layout=Layout(width='280px'))
        self.max_adv_fraction = widgets.FloatText(
            value=0.1, step=0.01, description='Max % of ADV:',
            tooltip='Maximum share of average daily volume allowed per order; orders above this are capped.',
            style={'description_width': '130px'}, layout=Layout(width='280px'))

        self.max_return_cap = widgets.FloatSlider(
            value=50.0, min=0.0, max=1000.0, step=10.0,
            description='Max daily return %:',
            style={'description_width': '130px'}, layout=Layout(width='280px'),
            continuous_update=False
        )

        self.benchmark_ticker_input = widgets.Text(
            value='SPY', description='Benchmark:',
            style={'description_width': '120px'}, layout=Layout(width='300px'))

        # ── Strategy selector ─────────────────────────────────────────
        self.strategy_select = widgets.Dropdown(
            options=self.available_strategies,
            value='Buy & Hold', description='Strategy:',
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        # ── Indicators ────────────────────────────────────────────────
        self.indicators_select = widgets.SelectMultiple(
            options=self.available_indicators,
            value=['SMA_20', 'RSI', 'MACD'],
            description='Indicators:', rows=6,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.macd_ind_fast = widgets.IntText(
            value=12, step=1,
            description='MACD fast:',
            style={'description_width': '100px'}, layout=Layout(width='150px'))
        self.macd_ind_slow = widgets.IntText(
            value=26, step=1,
            description='slow:',
            style={'description_width': '100px'}, layout=Layout(width='150px'))
        self.macd_ind_signal = widgets.IntText(
            value=9, step=1,
            description='signal:',
            style={'description_width': '100px'}, layout=Layout(width='150px'))
        self.macd_ind_box = HBox([self.macd_ind_fast, self.macd_ind_slow, self.macd_ind_signal])

        self.bb_ind_period = widgets.IntText(
            value=20, step=1,
            description='BB period:',
            style={'description_width': '100px'}, layout=Layout(width='150px'))
        self.bb_ind_std = widgets.FloatText(
            value=2.0, step=0.1,
            description='BB std:',
            style={'description_width': '100px'}, layout=Layout(width='150px'))
        self.bb_ind_box = HBox([self.bb_ind_period, self.bb_ind_std])

        self.bb_lower_thresh = widgets.FloatSlider(
            value=0.2, min=0.05, max=0.45, step=0.05,
            description='BB buy below:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='320px'))

        self.bb_upper_thresh = widgets.FloatSlider(
            value=0.8, min=0.55, max=0.95, step=0.05,
            description='BB sell above:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='320px'))

        self.bb_thresh_box = VBox([self.bb_lower_thresh, self.bb_upper_thresh])

        def _toggle_bb_params(change=None):
            self.bb_ind_box.layout.display = '' if 'BB' in self.indicators_select.value else 'none'
        self.indicators_select.observe(_toggle_bb_params, 'value')
        _toggle_bb_params()

        def _toggle_bb_thresh(change=None):
            self.bb_thresh_box.layout.display = '' if self.strategy_select.value == 'Mean Reversion (BB)' else 'none'
        self.strategy_select.observe(_toggle_bb_thresh, 'value')
        _toggle_bb_thresh()

        def _toggle_macd_params(change=None):
            self.macd_ind_box.layout.display = '' if 'MACD' in self.indicators_select.value else 'none'
        self.indicators_select.observe(_toggle_macd_params, 'value')
        _toggle_macd_params()

        # Wrap MACD/BB param boxes in an Accordion — these affect feature
        # pre-computation only, NOT strategy behaviour (strategy uses the
        # param1/param2/param3 sliders under the Strategy section).
        self.ind_feature_accordion = widgets.Accordion(
            children=[VBox([widgets.HTML(
                '<span style="color:var(--qrx-muted);font-size:0.85em;">'
                'These params control pre-computed feature columns only. '
                'Strategy tuning uses the param sliders above.</span>'),
                self.macd_ind_box, self.bb_ind_box])],
            titles=('Data feature params (pre-computation only)',),
        )
        self.ind_feature_accordion.selected_index = None  # collapsed by default

        def _toggle_feature_accordion(change=None):
            show = 'BB' in self.indicators_select.value or 'MACD' in self.indicators_select.value
            self.ind_feature_accordion.layout.display = '' if show else 'none'
        self.indicators_select.observe(_toggle_feature_accordion, 'value')
        _toggle_feature_accordion()

        # ── ML Alpha ──────────────────────────────────────────────────
        self.ml_checkbox = widgets.Checkbox(
            value=True,
            description='🤖 Show ML settings',
            style={'description_width': 'initial'},
            layout=Layout(width='300px'))
        self._ml_strategy_touched = False

        self.use_trailing_stop = widgets.Checkbox(
            value=False,
            description='🛡️ Enable trailing stop loss',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))
        self.trailing_stop_pct = widgets.FloatSlider(
            value=0.20, min=0.05, max=0.50, step=0.05,
            description='Stop loss %:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))
        self.trailing_stop_info = widgets.HTML(
            value='<span style="color:var(--qrx-muted);font-size:0.85em;">'
                  'ℹ️ 20% = exit when trade P&L falls 20% from its peak. '
                  'Applied per-position independently of the ML signal.</span>',
            layout=Layout(width='420px'))

        self.use_confidence_sizing = widgets.Checkbox(
            value=False,
            description='📐 Confidence-scaled position sizing',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))
        self.sizing_target_vol = widgets.FloatSlider(
            value=0.15, min=0.05, max=0.40, step=0.01,
            description='Target vol:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))
        self.sizing_dd_sensitivity = widgets.FloatSlider(
            value=2.0, min=0.5, max=5.0, step=0.5,
            description='DD sensitivity:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))
        self.sizing_info = widgets.HTML(
            value='<span style="color:var(--qrx-muted);font-size:0.85em;">'
                  'ℹ️ Sensitivity=2: a 20% drawdown reduces size by 40%. '
                  'Sensitivity=5: a 20% drawdown reduces size by 100% (flat).</span>',
            layout=Layout(width='420px'))

        self.ml_model_type = widgets.Dropdown(
            options=['xgb', 'lgb', 'rf'],
            value='xgb',
            description='Model:',
            style={'description_width': '120px'},
            layout=Layout(width='250px'))

        self.ml_n_estimators = widgets.IntSlider(
            value=100, min=10, max=1000, step=10,
            description='N estimators:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_max_depth = widgets.IntSlider(
            value=5, min=2, max=50, step=1,
            description='Max depth:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_train_window = widgets.IntSlider(
            value=756, min=252, max=1512, step=21,
            description='Train days:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_test_window = widgets.IntSlider(
            value=21, min=5, max=126, step=5,
            description='Test days:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_regime_checkbox = widgets.Checkbox(
            value=True,
            description='Detect regimes (GMM)',
            tooltip='Split the sample into hidden volatility regimes with a Gaussian mixture model.',
            style={'description_width': 'initial'},
            layout=Layout(width='300px'))

        self.ml_n_regimes = widgets.IntSlider(
            value=3, min=2, max=5, step=1,
            description='N regimes:',
            tooltip='Number of GMM regimes to fit. More regimes fit finer market states but risk overfitting.',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_vol_scale = widgets.Checkbox(
            value=False,
            description='📉 Scale signal by volatility',
            tooltip='Divide position size by recent volatility so risk stays roughly constant across regimes.',
            style={'description_width': 'initial'},
            layout=Layout(width='300px'))
        self.ml_vol_window = widgets.IntSlider(
            value=20, min=5, max=100, step=5,
            description='Vol window (days):',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_signal_type = widgets.Dropdown(
            options=['continuous', 'binary', 'ternary'],
            value='continuous',
            description='Signal type:',
            style={'description_width': '120px'},
            layout=Layout(width='250px'))
        self.ml_threshold = widgets.FloatSlider(
            value=0.5, min=0.1, max=2.0, step=0.1,
            description='Threshold:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ranking_score_threshold = widgets.FloatSlider(
            value=0.0, min=0.0, max=1.0, step=0.01,
            description='Score threshold:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        def _toggle_ranking_params(change=None):
            self.ranking_score_threshold.layout.display = '' if self.strategy_select.value == 'Ranking Alpha' else 'none'
        self.strategy_select.observe(_toggle_ranking_params, 'value')
        _toggle_ranking_params()

        self.ml_n_features = widgets.IntSlider(
            value=20, min=5, max=100, step=5,
            description='Top K features:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ranking_loss_type = widgets.Dropdown(
            options=['spearman', 'listnet', 'margin', 'ndcg'],
            value='spearman',
            description='Ranking loss:',
            style={'description_width': '120px'},
            layout=Layout(width='250px'))

        def _toggle_ranking_loss(change=None):
            self.ranking_loss_type.layout.display = '' if self.strategy_select.value == 'Ranking Alpha' else 'none'
        self.strategy_select.observe(_toggle_ranking_loss, 'value')
        _toggle_ranking_loss()

        self.ml_tune_checkbox = widgets.Checkbox(
            value=False,
            description='🔧 Enable hyperparameter tuning',
            style={'description_width': 'initial'},
            layout=Layout(width='300px'))

        self.ml_tune_n_estimators = widgets.Text(
            value='50,100,200',
            description='n_estimators:',
            style={'description_width': '120px'},
            layout=Layout(width='250px'))

        self.ml_tune_max_depth = widgets.Text(
            value='3,4,5',
            description='max_depth:',
            style={'description_width': '120px'},
            layout=Layout(width='250px'))

        self.ml_retune_every = widgets.IntSlider(
            value=4, min=0, max=20, step=1,
            description='Retune every N windows:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_signal_smoothing = widgets.IntSlider(
            value=0, min=0, max=50, step=1,
            description='Signal smoothing:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))
        self.ml_signal_smoothing_info = widgets.HTML(
            value='<span style="color:var(--qrx-muted);font-size:0.85em;">'
                  'ℹ️ 0 = disabled. EMA smoothing span applied to ML signal before trading.</span>',
            layout=Layout(width='420px'))

        self.ml_target_vol = widgets.FloatSlider(
            value=0.15, min=0.05, max=0.5, step=0.01,
            description='Target vol:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_purge_window = widgets.IntSlider(
            value=10, min=1, max=63, step=1,
            description='Purge window:',
            tooltip='Purged cross-validation drops training samples whose labels overlap the test window.',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_embargo_window = widgets.IntSlider(
            value=5, min=0, max=31, step=1,
            description='Embargo window:',
            tooltip='Extra days removed after each test fold to prevent leakage from serial correlation.',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_rolling_sharpe_btn = widgets.Button(
            description='📈 Show Rolling Sharpe',
            button_style='info',
            layout=Layout(width='220px', height='38px')
        )
        self.ml_rolling_sharpe_btn.on_click(self._show_rolling_sharpe)
        self.ml_rolling_sharpe_output = widgets.Output()

        self.use_ensemble = widgets.Checkbox(
            value=True,
            description='🤝 Use Hybrid Ensemble (XGB+LGB+RF)',
            tooltip='Combine XGBoost, LightGBM and Random Forest predictions into one blended signal.',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))

        self.ensemble_weighting = widgets.Dropdown(
            options=['equal', 'sharpe', 'rank'],
            value='sharpe',
            description='Weighting:',
            tooltip='How models are blended: equal weights, prior out-of-sample Sharpe, or rank-based weights.',
            style={'description_width': '120px'},
            layout=Layout(width='250px'))

        self.ensemble_validation_pct = widgets.FloatSlider(
            value=0.2, min=0.1, max=0.4, step=0.05,
            description='Validation %:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ensemble_stability_floor = widgets.FloatSlider(
            value=0.1, min=0.0, max=0.3, step=0.05,
            description='Min weight floor:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ensemble_regime_adapt = widgets.Checkbox(
            value=True,
            description='🌊 Regime-adaptive (VIX-based)',
            tooltip='Up-weight defensive models when the VIX regime is stressed.',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))

        self.ensemble_max_correlation = widgets.FloatSlider(
            value=0.7, min=0.5, max=0.95, step=0.05,
            description='Max model correlation:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ensemble_diversity_force = widgets.Checkbox(
            value=True,
            description='🔀 Force diversity (different seeds/params)',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))

        self.ensemble_diagnostics_btn = widgets.Button(
            description='📊 Ensemble Diagnostics',
            button_style='info',
            layout=Layout(width='220px', height='38px')
        )
        self.ensemble_diagnostics_btn.on_click(self._show_ensemble_diagnostics)
        self.ensemble_diagnostics_output = widgets.Output()

        self.max_drawdown_kill = widgets.FloatSlider(
            value=0.0, min=0.0, max=0.50, step=0.01,
            description='Max DD kill:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))
        self.max_drawdown_kill_info = widgets.HTML(
            value='<span style="color:var(--qrx-muted);font-size:0.85em;">'
                  'ℹ️ 0 = disabled. Non-zero flattens portfolio when drawdown exceeds threshold.</span>',
            layout=Layout(width='420px'))

        self.use_cross_assets = widgets.Checkbox(
            value=False,
            description='🌍 Use cross‑asset features (VIX, yields, etc.)',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))

        self.target_type = widgets.Dropdown(
            options=['raw_1d', 'vol_adj_5d', 'vol_adj_21d', 'binary_5d'],
            value='vol_adj_21d',
            description='Target type:',
            style={'description_width': '120px'},
            layout=Layout(width='350px'))

        self.use_cross_sectional = widgets.Checkbox(
            value=True,
            description='📐 Cross-sectional feature normalization',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))

        self.sector_neutral = widgets.Checkbox(
            value=False,
            description='🏭 Sector neutralization (Ranking Alpha)',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))

        self.use_state_machine = widgets.Checkbox(
            value=False,
            description='⚙️ Enable state‑machine trading',
            style={'description_width': 'initial'},
            layout=Layout(width='350px'))

        self.state_min_hold = widgets.IntSlider(
            value=5, min=1, max=20, step=1,
            description='Min hold days:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.state_entry_threshold = widgets.FloatSlider(
            value=0.3, min=0.0, max=1.0, step=0.05,
            description='Entry threshold:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.state_exit_threshold = widgets.FloatSlider(
            value=0.15, min=0.0, max=1.0, step=0.05,
            description='Exit threshold:',
            continuous_update=False,
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.ml_feat_importance_btn = widgets.Button(
            description='📊 Feature Importance',
            button_style='info',
            layout=Layout(width='200px', height='38px')
        )
        self.ml_feat_importance_btn.on_click(self._show_feature_importance)
        self.ml_feat_importance_output = widgets.Output()

        self.opt_metric_mult = widgets.Dropdown(
            options=['Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio', 'CAGR'],
            value='Sharpe Ratio',
            description='Optimise for:',
            style={'description_width': '120px'},
            layout=Layout(width='300px')
        )
        self.mult_grid_input = widgets.Text(
            value='0.0,0.5,1.0,1.5,2.0,2.5,3.0',
            description='Multiplier grid:',
            style={'description_width': '120px'},
            layout=Layout(width='300px')
        )
        self.optimize_mult_btn = widgets.Button(
            description='⚡ Optimise Multipliers',
            button_style='warning',
            layout=Layout(width='200px', height='38px')
        )
        self.optimize_mult_btn.on_click(self.optimize_multipliers)

        self.ml_box = VBox([
            self.ml_model_type,
            self.ml_n_estimators,
            self.ml_max_depth,
            self.ml_train_window,
            self.ml_test_window,
            self.ml_purge_window,
            self.ml_embargo_window,
            self.ml_regime_checkbox,
            self.ml_n_regimes,
            self.ml_vol_scale,
            self.ml_vol_window,
            self.ml_signal_type,
            self.ml_threshold,
            self.ranking_score_threshold,
            self.ranking_loss_type,
            self.ml_tune_checkbox,
            self.ml_tune_n_estimators,
            self.ml_tune_max_depth,
            self.ml_retune_every,
            self.use_cross_assets,
            self.target_type,
            self.use_cross_sectional,
            self.sector_neutral,
            self.use_state_machine,
            self.state_min_hold,
            self.state_entry_threshold,
            self.state_exit_threshold,
            self.ml_feat_importance_btn,
            self.ml_feat_importance_output,
            self.ml_target_vol,
        ], layout=Layout(display='none'))

        self.ml_box.children = list(self.ml_box.children) + [
            widgets.HTML('<hr style="margin:12px 0"><h3>🤝 Ensemble Configuration</h3>'),
            self.use_ensemble,
            self.ensemble_weighting,
            self.ensemble_validation_pct,
            self.ensemble_stability_floor,
            self.ensemble_regime_adapt,
            self.ensemble_max_correlation,
            self.ensemble_diversity_force,
            self.ensemble_diagnostics_btn,
            self.ensemble_diagnostics_output,
        ]

        self.risk_box = VBox([
            widgets.HTML('<h3>🛡️ Risk Management</h3>'),
            self.use_trailing_stop,
            self.trailing_stop_pct,
            self.trailing_stop_info,
            self.use_confidence_sizing,
            self.sizing_target_vol,
            self.sizing_dd_sensitivity,
            self.sizing_info,
            self.max_drawdown_kill,
            self.max_drawdown_kill_info,
            self.ml_rolling_sharpe_btn,
            self.ml_rolling_sharpe_output,
        ])

        def _toggle_ensemble_config(change=None):
            visible = self.use_ensemble.value
            for w in [self.ensemble_weighting, self.ensemble_validation_pct, self.ensemble_stability_floor,
                      self.ensemble_regime_adapt, self.ensemble_max_correlation, self.ensemble_diversity_force,
                      self.ensemble_diagnostics_btn, self.ensemble_diagnostics_output]:
                if w is not None:
                    w.layout.display = '' if visible else 'none'
        self.use_ensemble.observe(_toggle_ensemble_config, 'value')
        _toggle_ensemble_config()

        def _toggle_ml(change=None):
            self.ml_box.layout.display = '' if self.ml_checkbox.value else 'none'
        self.ml_checkbox.observe(_toggle_ml, 'value')
        _toggle_ml()

        _toggle_macd_params()

        # ── Monte Carlo & Regime ──────────────────────────────────────
        self.mc_checkbox = widgets.Checkbox(
            value=False, description='Run Monte Carlo (1 000 sims)',
            tooltip='Resample daily returns 1,000 times to estimate a confidence band for performance and drawdown.',
            style={'description_width': 'initial'}, layout=Layout(width='300px'))

        self.regime_checkbox = widgets.Checkbox(
            value=False, description='Show Market Regime Analysis',
            tooltip='Classify market states and report performance, exposure and multipliers by regime.',
            style={'description_width': 'initial'}, layout=Layout(width='300px'))

        self.regime_method = widgets.Dropdown(
            options=['volatility', 'trend', 'hmm'],
            value='volatility', description='Regime method:',
            tooltip='Regime model: volatility buckets, trend classification, or a causal walk-forward HMM.',
            style={'description_width': '120px'}, layout=Layout(width='300px'))
        self.regime_source = widgets.Dropdown(
            options=[('Shared benchmark (SPY)', 'benchmark'), ('Per-ticker HMM', 'per_ticker')],
            value='benchmark', description='Regime source:',
            tooltip='Whether regimes come from the shared benchmark or are fitted separately for each ticker.',
            style={'description_width': '120px'}, layout=Layout(width='300px'))
        self.regime_multiplier_scope = widgets.Dropdown(
            options=[('Shared map', 'shared'), ('Per-ticker maps', 'per_ticker')],
            value='shared', description='Multiplier scope:',
            tooltip='Share one regime-to-multiplier map across tickers or fit a separate map per ticker.',
            style={'description_width': '120px'}, layout=Layout(width='300px'))
        self.regime_shrinkage = widgets.FloatSlider(
            value=0.5, min=0.0, max=1.0, step=0.05, description='Ticker shrinkage:',
            tooltip='Blend per-ticker multipliers toward the shared map; 1.0 uses only the shared map.',
            continuous_update=False, readout_format='.2f',
            style={'description_width': '120px'}, layout=Layout(width='300px'))

        def _clear_per_ticker_maps(change=None):
            self._per_ticker_multipliers = None
            self._last_per_ticker_research = None
        self.regime_source.observe(_clear_per_ticker_maps, 'value')
        self.regime_multiplier_scope.observe(_clear_per_ticker_maps, 'value')
        self.regime_checkbox.observe(_clear_per_ticker_maps, 'value')

        self.hmm_states = widgets.IntSlider(
            value=2, min=2, max=5, step=1,
            description='HMM states:',
            tooltip='Number of hidden regime states. States are ordered by volatility after each fit.',
            style={'description_width': '120px'}, layout=Layout(width='300px'))
        self.hmm_train = widgets.IntSlider(
            value=504, min=252, max=756, step=21,
            description='Train days:',
            tooltip='Rolling training window (in trading days) used to fit the causal HMM.',
            style={'description_width': '120px'}, layout=Layout(width='300px'))
        self.hmm_test = widgets.IntSlider(
            value=21, min=5, max=63, step=1,
            description='Test days:',
            tooltip='Out-of-sample block length between HMM refits.',
            style={'description_width': '120px'}, layout=Layout(width='300px'))
        self.hmm_smooth = widgets.IntSlider(
            value=1, min=1, max=20, step=1,
            description='Smooth window:',
            tooltip='Rolling median applied to regime labels; values above 1 reduce whipsaw but distort returns.',
            style={'description_width': '120px'}, layout=Layout(width='300px'))
        self.hmm_smooth_warning = widgets.HTML(
            value='<span style="color:var(--qrx-warning);">⚠️ Smoothing >1 distorts returns – use with caution</span>',
            layout=Layout(width='420px'))

        self.hmm_sort_by = widgets.Dropdown(
            options=['volatility', 'mean_return'],
            value='volatility',
            description='State order:',
            tooltip='How states are numbered. Use volatility for multipliers; mean_return is visualisation-only.',
            style={'description_width': '120px'},
            layout=Layout(width='300px'))
        self.hmm_sort_info = widgets.HTML(
            value='<span style="color:var(--qrx-muted);font-size:0.85em;">'
                  'ℹ️ Use <b>volatility</b> when applying regime multipliers. '
                  '<b>mean_return</b> is only safe for visualisation — '
                  'labels are unstable across walk-forward windows.</span>',
            layout=Layout(width='420px'))

        self.hmm_box = VBox([
            self.hmm_states,
            self.hmm_train,
            self.hmm_test,
            self.hmm_smooth,
            self.hmm_smooth_warning,
            self.hmm_sort_by,
            self.hmm_sort_info,
        ])
        self.multiplier_box = VBox([])

        self.top_pct = widgets.FloatText(
            value=0.1, step=0.01, description='Top % (L/S):',
            style={'description_width': '130px'}, layout=Layout(width='280px'))
        self.weighting = widgets.Dropdown(
            options=['equal', 'rank', 'vol_parity'], value='equal',
            description='Weighting:',
            style={'description_width': '130px'}, layout=Layout(width='280px'))
        self.stability_filter = widgets.Checkbox(
            value=False, description='Stability filter',
            style={'description_width': 'initial'}, layout=Layout(width='280px'))
        self.min_weight_change = widgets.FloatText(
            value=0.01, step=0.005, description='Min wt change:',
            style={'description_width': '130px'}, layout=Layout(width='280px'))

        self.ls_max_weight = widgets.FloatText(
            value=0.2, step=0.05, description='Max weight:',
            style={'description_width': '130px'}, layout=Layout(width='280px'))
        self.beta_neutral = widgets.Checkbox(
            value=False,
            description='🎯 Target Beta Neutrality',
            tooltip='Hedge the portfolio beta to the benchmark so returns are less directional.',
            style={'description_width': 'initial'},
            layout=Layout(width='300px')
        )

        self.ls_rebalance_freq = widgets.Dropdown(
            options=['D', 'W', 'ME'], value='W',
            description='L/S rebalance:',
            style={'description_width': '130px'}, layout=Layout(width='250px'))

        self.rebalance_freq = widgets.Dropdown(
            options=['D', 'W', 'ME'], value='W',
            description='Rebalance:',
            style={'description_width': '120px'}, layout=Layout(width='220px'))

        self.ls_params_box = VBox([
            widgets.HTML('<b>📊 Long-Short Parameters</b>'),
            self.top_pct,
            self.ls_rebalance_freq,
            self.weighting, self.stability_filter, self.min_weight_change,
            self.ls_max_weight, self.beta_neutral
        ])

        self.use_orchestrator = widgets.Checkbox(
            value=False, description='Enable Multi-Strategy Orchestrator',
            tooltip='Blend several strategies and rebalance them dynamically by recent performance.',
            style={'description_width': 'initial'}, layout=Layout(width='320px'))
        self.orchestrator_strategies = widgets.SelectMultiple(
            options=[s for s in self.available_strategies
                     if s not in ('ML Alpha', 'Ranking Alpha')],
            value=['RSI Strategy', 'Momentum'],
            description='Strategies:', rows=5,
            style={'description_width': '120px'}, layout=Layout(width='350px'))
        self.orchestrator_lookback = widgets.IntText(
            value=60, description='Lookback (days):',
            style={'description_width': '130px'}, layout=Layout(width='280px'))
        self.orchestrator_max_weight = widgets.FloatText(
            value=0.6, step=0.05, description='Max weight:',
            style={'description_width': '130px'}, layout=Layout(width='280px'))
        self.orchestrator_rebalance_freq = widgets.IntSlider(
            value=21, min=5, max=126, step=5,
            description='Rebalance days:',
            style={'description_width': '120px'},
            layout=Layout(width='280px'),
            continuous_update=False
        )
        self.orchestrator_window_type = widgets.Dropdown(
            options=['sliding', 'expanding'],
            value='sliding',
            description='Window type:',
            style={'description_width': '120px'},
            layout=Layout(width='280px')
        )
        self.orchestrator_box = VBox([
            widgets.HTML('<b>🎻 Orchestrator Settings</b>'),
            self.orchestrator_strategies,
            self.orchestrator_lookback,
            self.orchestrator_max_weight,
            self.orchestrator_rebalance_freq,
            self.orchestrator_window_type,
        ])

        self.ticker_view_dropdown = widgets.Dropdown(
            options=[],
            value=None,
            description='View ticker:',
            style={'description_width': 'initial'},
            layout=Layout(width='300px')
        )
        self.ticker_view_dropdown.observe(self._on_ticker_view_change, 'value')

        def _toggle_mult_widgets(change=None):
            enabled = self.regime_checkbox.value
            self.mult_grid_input.disabled = not enabled
            self.optimize_mult_btn.disabled = not enabled
            self.opt_metric_mult.disabled = not enabled
        _toggle_mult_widgets()
        self.regime_checkbox.observe(_toggle_mult_widgets, 'value')

        self.robustness_btn = widgets.Button(
            description='🔬 Robustness Check', button_style='warning',
            tooltip='Stress-test the strategy across costs, lookbacks and parameter perturbations.',
            layout=Layout(width='200px', height='38px'))
        self.robustness_btn.on_click(self.robustness_check)

        self.risk_btn = widgets.Button(
            description='📊 Risk Attribution', button_style='info',
            tooltip='Decompose returns by factor exposures and estimate VaR/CVaR.',
            layout=Layout(width='200px', height='38px'))
        self.risk_btn.on_click(self.run_risk_attribution)
        self.validation_btn = widgets.Button(
            description='🧪 Validate Strategy', button_style='info',
            tooltip='Run purged walk-forward validation with CPCV, PBO and deflated Sharpe checks.',
            layout=Layout(width='200px', height='38px'))
        self.validation_btn.on_click(self.run_validation)
        self.validation_output = widgets.Output()

        self.opt_checkbox = widgets.Checkbox(
            value=False, description='Enable Parameter Optimisation',
            tooltip='Grid-search parameter ranges and rank combinations by the chosen metric.',
            style={'description_width': 'initial'}, layout=Layout(width='300px'))
        self.opt_metric = widgets.Dropdown(
            options=['Sharpe Ratio', 'CAGR', 'Calmar Ratio', 'Sortino Ratio', 'Win Rate'],
            value='Sharpe Ratio', description='Optimise for:',
            tooltip='Score used to rank parameter combinations. Prefer risk-adjusted metrics over raw return.',
            style={'description_width': '120px'}, layout=Layout(width='300px'))
        self.opt_apply_regime = widgets.Checkbox(
            value=False, description='Apply HMM regime overlay when scoring candidates',
            tooltip='Apply the HMM regime multiplier when scoring each candidate.',
            style={'description_width': 'initial'}, layout=Layout(width='380px'))
        self.param1_min = widgets.FloatText(value=5, description='P1 min:', layout=Layout(width='130px'))
        self.param1_max = widgets.FloatText(value=50, description='max:', layout=Layout(width='130px'))
        self.param1_step = widgets.FloatText(value=5, description='step:', layout=Layout(width='130px'))
        self.param2_min = widgets.FloatText(value=10, description='P2 min:', layout=Layout(width='130px'))
        self.param2_max = widgets.FloatText(value=200, description='max:', layout=Layout(width='130px'))
        self.param2_step = widgets.FloatText(value=10, description='step:', layout=Layout(width='130px'))
        self.param3_min = widgets.FloatText(value=70, description='P3 min:', layout=Layout(width='130px'))
        self.param3_max = widgets.FloatText(value=90, description='max:', layout=Layout(width='130px'))
        self.param3_step = widgets.FloatText(value=5, description='step:', layout=Layout(width='130px'))
        self.param3_range_box = VBox([
            widgets.HTML('<b>Parameter 3 range:</b>'),
            HBox([self.param3_min, self.param3_max, self.param3_step])
        ])
        self.opt_universe_checkbox = widgets.Checkbox(
            value=False,
            description='🌍 Optimise entire universe (portfolio)',
            style={'description_width': 'initial'},
            layout=Layout(width='300px'))
        self.opt_universe_info = widgets.HTML(
            value='<span style="color:var(--qrx-muted); font-size:0.9em;">ℹ️ Tests each combination across all tickers and scores the equal-weight portfolio</span>',
            layout=Layout(width='400px'))

        self.opt_ticker_dropdown = widgets.Dropdown(
            options=['(fetch data first)'],
            value='(fetch data first)',
            description='Ticker:',
            style={'description_width': '120px'},
            layout=Layout(width='250px'))

        self.wf_checkbox = widgets.Checkbox(
            value=False, description='Enable Walk-Forward',
            tooltip='Roll the optimiser through time: fit on past data, then test on unseen data.',
            style={'description_width': 'initial'}, layout=Layout(width='300px'))
        self.wf_train = widgets.IntSlider(
            value=2, min=1, max=5, step=1,
            description='Train years:',
            tooltip='In-sample length for each walk-forward fold.',
            layout=Layout(width='300px'))
        self.wf_test = widgets.IntSlider(
            value=6, min=1, max=12, step=1,
            description='Test months:',
            tooltip='Out-of-sample length for each walk-forward fold.',
            layout=Layout(width='300px'))
        self.opt_button = widgets.Button(
            description='🔍 Run Optimisation', button_style='info',
            layout=Layout(width='200px', height='38px'))
        self.opt_button.on_click(self.run_optimization)
        self.opt_progress = widgets.IntProgress(
            value=0, min=0, max=100, description='Progress:',
            bar_style='info', style={'description_width': '100px'},
            layout=Layout(width='400px'))
        self.opt_progress_label = widgets.HTML(value='')
        self.opt_cancel_btn = widgets.Button(
            description='⏹ Stop Optimisation', button_style='danger',
            layout=Layout(width='200px', height='38px'))
        self.opt_cancel_btn.on_click(self.cancel_optimization)
        self.opt_cancel_btn.layout.display = 'none'

        def _toggle_opt_widgets(change=None):
            enabled = self.opt_checkbox.value
            for w in [self.opt_metric, self.param1_min, self.param1_max, self.param1_step,
                      self.param2_min, self.param2_max, self.param2_step,
                      self.param3_min, self.param3_max, self.param3_step,
                      self.wf_checkbox, self.wf_train, self.wf_test]:
                w.disabled = not enabled
        _toggle_opt_widgets()

        def _toggle_universe_opt(change=None):
            multi_mode = self.mode_toggle.value == 'Multi'
            opt_enabled = self.opt_checkbox.value
            if not multi_mode:
                self.opt_universe_checkbox.value = False
            visible = multi_mode and opt_enabled
            self.opt_universe_checkbox.layout.display = '' if visible else 'none'
            self.opt_universe_info.layout.display = '' if visible else 'none'
        self.mode_toggle.observe(_toggle_universe_opt, 'value')
        self.opt_checkbox.observe(_toggle_universe_opt, 'value')
        _toggle_universe_opt()
        self.opt_checkbox.observe(_toggle_opt_widgets, 'value')

        def _toggle_param3_range(change=None):
            three_param_strategies = ('RSI Strategy', 'MACD Crossover')
            visible = self.strategy_select.value in three_param_strategies and self.opt_checkbox.value
            self.param3_range_box.layout.display = '' if visible else 'none'
        self.opt_checkbox.observe(_toggle_param3_range, 'value')
        self.strategy_select.observe(_toggle_param3_range, 'value')

        def _toggle_ticker_selector(change=None):
            multi_mode = self.mode_toggle.value == 'Multi'
            universe_off = not self.opt_universe_checkbox.value
            opt_enabled = self.opt_checkbox.value
            visible = multi_mode and universe_off and opt_enabled
            self.opt_ticker_dropdown.layout.display = '' if visible else 'none'
        self.mode_toggle.observe(_toggle_ticker_selector, 'value')
        self.opt_universe_checkbox.observe(_toggle_ticker_selector, 'value')
        self.opt_checkbox.observe(_toggle_ticker_selector, 'value')
        _toggle_ticker_selector()

        def _toggle_wf_for_universe(change=None):
            wf_disabled = self.opt_universe_checkbox.value and self.opt_checkbox.value
            self.wf_checkbox.disabled = wf_disabled
            self.wf_train.disabled = wf_disabled
            self.wf_test.disabled = wf_disabled
            if wf_disabled:
                self.wf_checkbox.value = False
        self.opt_universe_checkbox.observe(_toggle_wf_for_universe, 'value')
        self.opt_checkbox.observe(_toggle_wf_for_universe, 'value')
        _toggle_wf_for_universe()

        self.export_opt_btn = widgets.Button(
            description='💾 Export Optimisation CSV', button_style='',
            layout=Layout(width='200px', height='38px'))
        self.export_opt_btn.on_click(self._export_optimisation_results)

        opt_box = VBox([
            self.opt_checkbox,
            self.opt_metric,
            self.opt_apply_regime,
            self.opt_universe_checkbox,
            self.opt_universe_info,
            self.opt_ticker_dropdown,
            widgets.HTML('<b>Parameter 1 range:</b>'),
            HBox([self.param1_min, self.param1_max, self.param1_step]),
            widgets.HTML('<b>Parameter 2 range:</b>'),
            HBox([self.param2_min, self.param2_max, self.param2_step]),
            self.param3_range_box,
            self.wf_checkbox,
            HBox([self.wf_train, self.wf_test]),
            HBox([self.opt_button, self.opt_cancel_btn]),
            self.opt_progress,
            self.opt_progress_label,
            self.export_opt_btn,
        ])
        self.opt_box = opt_box
        accordion = widgets.Accordion(children=[opt_box])
        accordion.set_title(0, 'Parameter Optimisation')
        accordion.selected_index = None
        self.optimisation_accordion = accordion

        # ── Export & utilities ───────────────────────────────────────
        self.export_btn = widgets.Button(
            description='💾 Export Metrics CSV', button_style='',
            layout=Layout(width='200px', height='38px'))
        self.export_btn.on_click(self._export_metrics)

        self.clear_cache_btn = widgets.Button(
            description='🗑️ Clear Cache', button_style='danger',
            layout=Layout(width='150px', height='38px'))
        self.clear_cache_btn.on_click(self._clear_cache)

        self.fetch_button = widgets.Button(
            description='📊 Fetch Data', button_style='primary',
            icon='download', layout=Layout(width='150px', height='40px'))
        self.fetch_button.on_click(self.fetch_data)

        self.run_button = widgets.Button(
            description='🚀 Run Backtest', button_style='success',
            icon='rocket', layout=Layout(width='160px', height='40px'))
        self.run_button.on_click(self.run_backtest)

        self.progress = widgets.IntProgress(
            value=0, min=0, max=100, description='Progress:',
            bar_style='info',
            style={'description_width': '120px'}, layout=Layout(width='350px'))

        self.status_label = widgets.Label(value='')

        self.last_run_label = widgets.HTML(value='', layout=Layout(width='500px'))

        self.rolling_analytics_btn = widgets.Button(
            description='📈 Rolling Analytics',
            button_style='info',
            layout=Layout(width='180px', height='38px'))
        self.rolling_analytics_btn.on_click(self._show_rolling_analytics)
        self.rolling_analytics_output = widgets.Output()

        self.redisplay_btn = widgets.Button(
            description='🔄 Show Results',
            button_style='info',
            layout=Layout(width='150px', height='38px'))

        def _redisplay(_btn):
            if self.results is None:
                with self.output:
                    print("❌ No results yet. Run a backtest first.")
                return
            with self.output:
                clear_output(wait=True)
                self.display_results()
        self.redisplay_btn.on_click(_redisplay)

        self.reapply_ind_btn = widgets.Button(
            description='🔁 Reapply Indicators',
            button_style='',
            layout=Layout(width='160px', height='38px'))

        def _reapply(_btn):
            with self.output:
                clear_output(wait=True)
                if not self.raw_data_dict:
                    print("❌ No raw data. Fetch data first.")
                    return
                self._reapply_indicators(verbose=True)
                print(f"✅ Indicators reapplied for {len(self.data_dict)} ticker(s) using current params.")
        self.reapply_ind_btn.on_click(_reapply)

        self.fetch_run_button = widgets.Button(
            description='⚡ Fetch & Run',
            button_style='warning',
            layout=Layout(width='140px', height='40px'))

        def _fetch_then_run(_btn):
            self.fetch_data(None)
            if self.data_dict:
                self.run_backtest(None)
        self.fetch_run_button.on_click(_fetch_then_run)

        self.compare_btn = widgets.Button(
            description='📊 Compare Tickers',
            button_style='warning',
            layout=Layout(width='180px', height='38px'))
        self.compare_btn.on_click(self._compare_strategies)
        self.compare_output = widgets.Output()

        self.strategy_select.observe(self.update_parameters, 'value')

        def _toggle_multi(change=None):
            v = self.mode_toggle.value
            self.multi_ticker_input.layout.display = 'none' if v == 'Single' else ''
            self.ticker_input.layout.display = '' if v == 'Single' else 'none'
            self.max_tickers_box.layout.display = '' if v == 'Multi' else 'none'
        self.mode_toggle.observe(_toggle_multi, 'value')
        _toggle_multi()

        # Plugin auto-UI container — must be initialised before _toggle_orch
        # calls update_parameters → _build_plugin_ui.
        self.plugin_params_box = VBox([])
        self._build_plugin_ui()

        def _toggle_orch(change=None):
            self.orchestrator_box.layout.display = '' if self.use_orchestrator.value else 'none'
            self.update_parameters({'new': self.strategy_select.value})
            self._update_optimisation_visibility()
        self.use_orchestrator.observe(_toggle_orch, 'value')
        _toggle_orch()

        def _update_multipliers(change=None):
            if not self.regime_checkbox.value:
                self.multiplier_box.children = []
                return
            method = self.regime_method.value
            children = []
            if method == 'volatility':
                names = ['Low Vol', 'High Vol']
            elif method == 'trend':
                names = ['Bull', 'Neutral', 'Bear']
            else:
                names = [f'State {i}' for i in range(self.hmm_states.value)]
            for name in names:
                w = widgets.FloatText(value=1.0, step=0.1,
                                      description=f'{name} mult:',
                                      style={'description_width': '130px'},
                                      layout=Layout(width='280px'))
                attr = f'regime_mult_{name.replace(" ", "_")}'
                setattr(self, attr, w)
                children.append(w)
            self.multiplier_box.children = children

        def _toggle_regime_mults(change=None):
            visible = self.regime_checkbox.value
            self.regime_method.layout.display = '' if visible else 'none'
            self.multiplier_box.layout.display = '' if visible else 'none'
            self.hmm_box.layout.display = '' if (visible and self.regime_method.value == 'hmm') else 'none'
            _update_multipliers()
        self.regime_checkbox.observe(_toggle_regime_mults, 'value')
        self.regime_method.observe(_toggle_regime_mults, 'value')
        self.hmm_states.observe(_toggle_regime_mults, 'value')
        _toggle_regime_mults()

        self.regime_checkbox.observe(_update_multipliers, 'value')
        self.regime_method.observe(_update_multipliers, 'value')
        self.hmm_states.observe(_update_multipliers, 'value')
        _update_multipliers()

        # Save / Load state buttons
        self.save_state_btn = widgets.Button(
            description='💾 Save State',
            button_style='', layout=Layout(width='150px', height='32px'))
        self.load_state_btn = widgets.Button(
            description='📂 Load State',
            button_style='', layout=Layout(width='150px', height='32px'))

        def _save_state(_btn):
            state = self._state_manager.save_state()
            for attr, widget in vars(self).items():
                if attr.startswith('_') or not hasattr(widget, 'value'):
                    continue
                val = widget.value
                if isinstance(val, (int, float, bool, str)):
                    state[attr] = val
                elif isinstance(val, (list, tuple)):
                    state[attr] = list(val)
                elif val is None:
                    state[attr] = None
                elif hasattr(val, 'strftime'):
                    state[attr] = val.strftime('%Y-%m-%d')
            if self._plugin_widgets:
                for name, w in self._plugin_widgets.items():
                    if hasattr(w, 'value'):
                        val = w.value
                        if isinstance(val, (int, float, bool, str, list)):
                            state[f'_plugin_{name}'] = val
            import json, datetime
            ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            fname = f'backtest_state_{ts}.json'
            with open(fname, 'w') as f:
                json.dump(state, f, indent=2, default=str)
            print(f"💾 State saved to {fname}")

        def _load_state(_btn):
            import json, glob
            files = sorted(glob.glob('backtest_state_*.json'))
            if not files:
                print("📂 No saved state files found.")
                return
            fname = files[-1]
            with open(fname) as f:
                state = json.load(f)
            plugin_state = {}
            for key in list(state.keys()):
                if key.startswith('_plugin_'):
                    plugin_state[key.replace('_plugin_', '')] = state.pop(key)
            self._state_manager.load_state(state)
            for attr, val in state.items():
                widget = getattr(self, attr, None)
                if widget is None or not hasattr(widget, 'value'):
                    continue
                try:
                    if hasattr(widget.value, 'year') and isinstance(val, str):
                        widget.value = pd.to_datetime(val).date()
                    else:
                        widget.value = val
                except Exception:
                    pass
            if plugin_state and self._plugin_widgets:
                for name, val in plugin_state.items():
                    w = self._plugin_widgets.get(name)
                    if w is not None and hasattr(w, 'value'):
                        try:
                            w.value = val
                        except Exception:
                            pass
            print(f"📂 State loaded from {fname}")

        self.save_state_btn.on_click(_save_state)
        self.load_state_btn.on_click(_load_state)

        self.update_parameters({'new': self.strategy_select.value})

        self.legacy_params_box = VBox([])
        self.legacy_params_box.layout.display = 'none'

        # ── Dark research workspace shell ─────────────────────────────
        self.date_preset = widgets.ToggleButtons(
            options=['1Y', '3Y', '5Y', 'Max'], value='5Y',
            description='Range:', style={'description_width': '70px'},
            layout=Layout(width='330px'))

        def _apply_date_preset(change):
            if change.get('new') == 'Max':
                start_date = datetime(2000, 1, 1).date()
            else:
                years = {'1Y': 1, '3Y': 3, '5Y': 5}.get(change.get('new'), 5)
                start_date = (datetime.now() - timedelta(days=365 * years)).date()
            self.start_date.value = start_date
            self.end_date.value = datetime.now().date()
        self.date_preset.observe(_apply_date_preset, 'value')

        self.ticker_preview_html = widgets.HTML('')
        self.setup_summary_html = widgets.HTML('')
        for w in (self.mode_toggle, self.ticker_input, self.multi_ticker_input,
                  self.strategy_select, self.capital_input, self.benchmark_ticker_input,
                  self.start_date, self.end_date):
            try:
                w.observe(lambda _change: self._update_setup_summary(), names='value')
            except Exception:
                pass
        self._update_setup_summary()

        # Width tuning for the 430px sidebar
        self.fetch_run_button.button_style = 'primary'
        self.fetch_run_button.layout = Layout(width='100%', height='42px')
        self.fetch_button.button_style = ''
        self.fetch_button.layout = Layout(width='48%', height='38px')
        self.run_button.layout = Layout(width='48%', height='38px')
        for w in (self.start_date, self.end_date, self.capital_input, self.benchmark_ticker_input,
                  self.commission_input, self.slippage_input, self.leverage_cost_input,
                  self.rf_rate_input, self.market_impact_coef, self.max_adv_fraction,
                  self.save_state_btn, self.load_state_btn, self.export_btn, self.export_opt_btn,
                  self.clear_cache_btn, self.redisplay_btn, self.reapply_ind_btn, self.compare_btn):
            try:
                w.layout = Layout(width='100%')
            except Exception:
                pass
        for w in (self.opt_metric_mult, self.mult_grid_input):
            try:
                w.layout = Layout(width='100%')
            except Exception:
                pass

        self.publish_live_btn = widgets.Button(
            description='Publish current strategy + HMM overlay to Live Fund',
            button_style='primary', icon='upload', layout=Layout(width='100%', height='38px'),
        )
        self.publish_live_btn.on_click(self.publish_to_live_fund)
        self.publish_live_output = widgets.Output()

        # Sidebar sections
        data_section = VBox([
            self.mode_toggle,
            self.ticker_input,
            self.multi_ticker_input,
            self.ticker_preview_html,
            widgets.HTML('<div class="qrx-divider"></div>'),
            self.date_preset,
            self.start_date,
            self.end_date,
            self.capital_input,
            self.benchmark_ticker_input,
            widgets.HTML('<div class="qrx-help" style="margin-top:6px;">Data limits</div>'),
            self.max_tickers_box,
            self.max_return_cap,
        ], layout=Layout(width='100%'))
        strategy_section = VBox([
            self.strategy_select,
            widgets.HTML('<div class="qrx-divider"></div>'),
            self.plugin_params_box,
            self.legacy_params_box,
            self.use_orchestrator,
            self.orchestrator_box,
            self.ls_params_box,
            self.rebalance_freq,
        ], layout=Layout(width='100%'))
        costs_section = VBox([
            self.commission_input,
            self.slippage_input,
            self.leverage_cost_input,
            self.rf_rate_input,
            self.use_market_impact,
            self.market_impact_coef,
            self.max_adv_fraction,
        ], layout=Layout(width='100%'))
        risk_section = VBox([
            self.risk_box,
            widgets.HTML('<div class="qrx-divider"></div>'),
            widgets.HTML('<div class="qrx-section-title">Indicators & features</div>'),
            self.indicators_select,
            self.bb_thresh_box,
            self.ind_feature_accordion,
            widgets.HTML('<div class="qrx-divider"></div>'),
            self.mc_checkbox,
        ], layout=Layout(width='100%'))
        ml_section = VBox([
            self.ml_checkbox,
            self.ml_box,
            widgets.HTML('<div class="qrx-divider"></div>'),
            self.regime_checkbox,
            self.regime_method,
            self.regime_source,
            self.regime_multiplier_scope,
            self.regime_shrinkage,
            self.hmm_box,
            self.multiplier_box,
            self.opt_metric_mult,
            self.mult_grid_input,
            self.optimize_mult_btn,
            self.robustness_btn,
            self.risk_btn,
        ], layout=Layout(width='100%'))
        optimisation_section = VBox([
            self.opt_box,
        ], layout=Layout(width='100%'))
        session_section = VBox([
            self.save_state_btn,
            self.load_state_btn,
            self.export_btn,
            self.export_opt_btn,
            self.clear_cache_btn,
            self.redisplay_btn,
            self.reapply_ind_btn,
            self.compare_btn,
            self.compare_output,
            widgets.HTML('<div class="qrx-divider"></div>'),
            widgets.HTML('<div class="qrx-section-title">Publish to Live Fund</div>'),
            self.publish_live_btn,
            self.publish_live_output,
        ], layout=Layout(width='100%'))
        for section in (data_section, strategy_section, costs_section, risk_section,
                        ml_section, optimisation_section, session_section):
            section.add_class('qrx-card')

        self.sidebar_accordion = widgets.Accordion(children=[
            data_section, strategy_section, costs_section, risk_section,
            ml_section, optimisation_section, session_section,
        ])
        for idx, title in enumerate([
            'Data & Universe', 'Strategy', 'Costs & Execution', 'Risk & Analysis',
            'ML & Regime', 'Optimisation', 'Session',
        ]):
            self.sidebar_accordion.set_title(idx, title)
        self.sidebar_accordion.selected_index = 0

        self.controls = VBox([
            self.setup_summary_html,
            self.fetch_run_button,
            HBox([self.fetch_button, self.run_button], layout=Layout(width='100%', justify_content='space-between')),
            self.progress,
            self.status_label,
            self.sidebar_accordion,
        ], layout=Layout(width='430px'))
        self.controls.add_class('qrx-sidebar')

    def _preview_tickers(self) -> List[str]:
        mode = getattr(self, 'mode_toggle').value
        single = (getattr(self, 'ticker_input').value or '').upper().strip()
        multi_raw = getattr(self, 'multi_ticker_input').value or ''
        if mode == 'Single':
            return [t.strip() for t in single.split(',') if t.strip()]
        tickers = [t.strip().upper() for t in multi_raw.replace('\n', ',').split(',') if t.strip()]
        return tickers or ([single] if single else [])

    def _update_setup_summary(self) -> None:
        if not hasattr(self, 'setup_summary_html'):
            return
        try:
            tickers = self._preview_tickers()
            dates = f"{self._date_to_str(self.start_date.value)} → {self._date_to_str(self.end_date.value)}"
            strategy = self.strategy_select.value
            capital = float(self.capital_input.value or 0)
            bench = (self.benchmark_ticker_input.value or '').upper()
            compact = (
                '<div class="qrx-card" style="margin-bottom:10px;padding:12px 14px;">'
                '<div class="qrx-card-title">Current setup</div>'
                f'<div style="font-size:12.5px;line-height:1.65;color:var(--qrx-text-soft);">'
                f'<b style="color:var(--qrx-text);">{len(tickers)} ticker(s)</b> · {esc(strategy)}<br>'
                f'<span class="qrx-muted">{esc(dates)} · ${capital:,.0f} · benchmark {esc(bench)}</span>'
                '</div></div>'
            )
            self.setup_summary_html.value = compact
            if hasattr(self, 'ticker_preview_html'):
                self.ticker_preview_html.value = ticker_chips_html(tickers, max_show=24)
        except Exception:
            self.setup_summary_html.value = ''

    def _build_workspace(self):
        """Build the right-hand KPI dashboard workspace."""
        from .chrome_tabs import ChromeTabs
        with self.overview_output:
            display(empty_state('No results yet', 'Configure the backtest on the left, then run Fetch & Run.'))
        with self.charts_output:
            display(empty_state('Charts will appear here', 'Run a backtest to render the equity curve, drawdown, and diagnostics.'))
        with self.risk_output:
            display(empty_state('Risk analysis will appear here', 'Exposure, trades, Monte Carlo, and regime analysis are shown after a run.'))
        with self.optimisation_output:
            display(empty_state('No optimisation yet', 'Open Optimisation in the sidebar to search parameters.'))
        self.result_tabs = ChromeTabs([
            ('Overview', self.overview_output),
            ('Charts', self.charts_output),
            ('Risk & Trades', VBox([self.risk_output, self.rolling_analytics_btn, self.rolling_analytics_output], layout=Layout(width='100%'))),
            ('Optimisation', self.optimisation_output),
            ('Validation', VBox([self.validation_btn, self.validation_output], layout=Layout(width='100%'))),
        ])
        self.run_log_accordion = widgets.Accordion(children=[self.output])
        self.run_log_accordion.set_title(0, 'Run log & diagnostics')
        self.run_log_accordion.selected_index = None
        header = HBox([
            widgets.HTML('<div class="qrx-section-title" style="margin:0;">Results workspace</div>'),
        ], layout=Layout(width='100%', align_items='center'))
        workspace = VBox([
            header,
            HBox([self.ticker_view_dropdown, self.last_run_label], layout=Layout(width='100%', align_items='center')),
            self.result_tabs.widget,
            widgets.HTML('<div style="height:8px;"></div>'),
            self.run_log_accordion,
        ], layout=Layout(width='100%'))
        workspace.add_class('qrx-workspace')
        return workspace

    def _build_backtester_view(self):
        view = widgets.GridBox(
            children=[self.controls, self._build_workspace()],
            layout=Layout(width='100%', grid_template_columns='430px minmax(0, 1fr)', grid_gap='16px'),
        )
        view.add_class('qrx-main-grid')
        return view

    # =====================================================================
    #  HELPER METHODS
    # =====================================================================
    def _update_optimisation_visibility(self):
        strategy = self.strategy_select.value
        orchestrator_on = self.use_orchestrator.value
        unsupported = ['ML Alpha', 'Ranking Alpha', 'Long-Short Portfolio', 'Composite Alpha',
                       'Buy & Hold', 'Hull Suite']
        if orchestrator_on or strategy in unsupported:
            if hasattr(self, 'optimisation_accordion'):
                self.optimisation_accordion.layout.display = 'none'
        else:
            if hasattr(self, 'optimisation_accordion'):
                self.optimisation_accordion.layout.display = ''

    # =====================================================================
    #  PARAMETER HELPERS
    # =====================================================================
    def _apply_opt_range_defaults(self, strategy):
        defaults = {
            'Moving Average Crossover': ((5, 50, 5), (10, 200, 10), None),
            'RSI Strategy': ((5, 50, 5), (10, 40, 5), (50, 90, 5)),
            'MACD Crossover': ((5, 30, 5), (10, 60, 10), (5, 15, 1)),
            'Mean Reversion (BB)': ((5, 100, 5), (0.5, 4.0, 0.5), None),
            'Momentum': ((5, 50, 5), (1, 20, 1), None),
        }
        if getattr(self, '_opt_ranges_strategy', None) == strategy:
            return
        self._opt_ranges_strategy = strategy
        if strategy not in defaults:
            return
        ranges = defaults[strategy]
        for prefix, vals in zip(('param1', 'param2', 'param3'), ranges):
            if vals is None:
                continue
            lo, hi, step = vals
            getattr(self, f'{prefix}_min').value = lo
            getattr(self, f'{prefix}_max').value = hi
            getattr(self, f'{prefix}_step').value = step

    def update_parameters(self, change):
        strategy = (change['new'] if isinstance(change, dict) and 'new' in change else self.strategy_select.value)
        self._apply_opt_range_defaults(strategy)

        self.ls_params_box.layout.display = 'none'
        self.rebalance_freq.layout.display = 'none'
        self.param3_range_box.layout.display = 'none'
        self.macd_ind_box.layout.display = 'none'
        self.bb_ind_box.layout.display = 'none'
        self.bb_thresh_box.layout.display = 'none'

        strategy_needs_ml = strategy in ('ML Alpha', 'Ranking Alpha')
        self.ml_checkbox.layout.display = '' if strategy_needs_ml else 'none'
        if strategy_needs_ml and not self.use_orchestrator.value:
            self.ml_box.layout.display = '' if self.ml_checkbox.value else 'none'
        else:
            self.ml_box.layout.display = 'none'

        if strategy == 'Long-Short Portfolio':
            self.ls_params_box.layout.display = ''
            self.rebalance_freq.layout.display = ''
        elif strategy in ('RSI Strategy', 'MACD Crossover'):
            self.param3_range_box.layout.display = '' if self.opt_checkbox.value else 'none'

        if self.use_orchestrator.value:
            self.ls_params_box.layout.display = 'none'
            self.param3_range_box.layout.display = 'none'
            self.ml_box.layout.display = 'none'
            self.ml_checkbox.layout.display = 'none'
            self.bb_thresh_box.layout.display = 'none'
            self.rebalance_freq.layout.display = ''

        self._build_plugin_ui()
        self._update_optimisation_visibility()

        if not self.use_orchestrator.value:
            if 'MACD' in self.indicators_select.value:
                self.macd_ind_box.layout.display = ''
            if 'BB' in self.indicators_select.value:
                self.bb_ind_box.layout.display = ''
            if strategy == 'Mean Reversion (BB)':
                self.bb_thresh_box.layout.display = ''

    def _restore_plugin_state(self):
        """Restore plugin widget values from saved state JSON if available."""
        if not self._plugin_widgets:
            return
        import json, glob
        files = sorted(glob.glob('backtest_state_*.json'))
        if not files:
            return
        try:
            with open(files[-1]) as f:
                state = json.load(f)
            plugin_state = {k.replace('_plugin_', ''): v for k, v in state.items() if k.startswith('_plugin_')}
            for name, val in plugin_state.items():
                w = self._plugin_widgets.get(name)
                if w is not None and hasattr(w, 'value'):
                    try:
                        w.value = val
                    except Exception:
                        pass
        except Exception:
            pass

    def _build_plugin_ui(self):
        """Generate auto-UI widgets from the selected strategy's ParamDef schema."""
        if self._plugin_registry is None:
            self.plugin_params_box.children = []
            return
        strategy = self.strategy_select.value
        if (getattr(self, '_plugin_ui_strategy', None) == strategy
                and self._plugin_widgets):
            return
        if not hasattr(self, '_plugin_state_cache'):
            self._plugin_state_cache = {}
        prev_strategy = getattr(self, '_plugin_ui_strategy', None)
        if prev_strategy and self._plugin_widgets:
            self._plugin_state_cache[prev_strategy] = {
                name: w.value for name, w in self._plugin_widgets.items()
                if hasattr(w, 'value')
            }
        internal_name = None
        from ..strategies.registry import StrategyType
        for s in StrategyType:
            if s.display == strategy:
                internal_name = s.internal
                break
        cls = self._plugin_registry.get_strategy(internal_name or strategy)
        if cls is None:
            self.plugin_params_box.children = []
            return
        plugin = cls()
        self._plugin_widgets = {}
        self._plugin_ui_strategy = strategy
        if hasattr(self, 'legacy_params_box'):
            self.legacy_params_box.layout.display = 'none'

        if not plugin.params_schema and not plugin.actions_schema and not plugin.sections_schema:
            self.plugin_params_box.children = []
            self._plugin_widgets = {}
            return

        widgets_dict = plugin_ui(plugin)
        saved_state = self._plugin_state_cache.get(strategy, {})
        skip_names = {'cost_pct'}
        if strategy == 'Long-Short Portfolio':
            skip_names |= {
                'rebalance_freq', 'top_pct', 'weighting',
                'stability_filter', 'ls_max_weight', 'beta_neutral',
            }
        children = []
        for name, w in widgets_dict.items():
            if name in skip_names:
                continue
            if name in saved_state:
                try:
                    w.value = saved_state[name]
                except Exception:
                    pass
            self._plugin_widgets[name] = w
            if hasattr(w, 'layout'):
                w.layout.margin = '2px 0'
            children.append(w)

        self.plugin_params_box.children = children

    def _get_ticker_list(self) -> List[str]:
        single = self.ticker_input.value.upper().strip()
        multi_raw = self.multi_ticker_input.value
        mode = self.mode_toggle.value
        if ',' in single:
            tickers = [t.strip() for t in single.split(',') if t.strip()]
            print(f"📌 Comma-separated tickers detected in single field: {tickers}")
            return tickers
        if mode == 'Single':
            return [single] if single else []
        tickers = [t.strip().upper() for t in multi_raw.split(',') if t.strip()]
        return tickers or ([single] if single else [])

    @staticmethod
    def _date_to_str(d):
        if d is None:
            return None
        if isinstance(d, str):
            return d
        if hasattr(d, 'strftime'):
            return d.strftime('%Y-%m-%d')
        return str(d)

    def _prepare_strategy_params(self) -> Dict:
        cost_pct = self.commission_input.value + self.slippage_input.value
        risk_free_rate = self.rf_rate_input.value / 100.0
        strategy = self.strategy_select.value
        rebalance_freq = self.ls_rebalance_freq.value if strategy == 'Long-Short Portfolio' else (self.rebalance_freq.value if hasattr(self, 'rebalance_freq') else 'ME')
        params = {
            'cost_pct': cost_pct,
            'risk_free_rate': risk_free_rate,
            'rebalance_freq': rebalance_freq,
            'leverage_cost': self.leverage_cost_input.value / 100.0,
            'top_pct': self.top_pct.value,
            'weighting': self.weighting.value,
            'stability_filter': self.stability_filter.value,
            'min_weight_change': self.min_weight_change.value,
            'ls_max_weight': self.ls_max_weight.value,
            'use_market_impact': self.use_market_impact.value,
            'market_impact_coef': self.market_impact_coef.value,
            'max_adv_fraction': self.max_adv_fraction.value,
            'use_trailing_stop': self.use_trailing_stop.value,
            'trailing_stop_pct': self.trailing_stop_pct.value,
            'use_confidence_sizing': self.use_confidence_sizing.value,
            'sizing_target_vol': self.sizing_target_vol.value,
            'sizing_dd_sensitivity': self.sizing_dd_sensitivity.value,
            'beta_neutral': self.beta_neutral.value if hasattr(self, 'beta_neutral') else False,
        }
        # Read from auto-UI plugin widgets if available. Global cost/rate
        # controls are authoritative and must not be overwritten by schema
        # defaults (e.g. each adapter's cost_pct=0.001).
        global_keys = {'cost_pct', 'risk_free_rate', 'leverage_cost'}
        for name, w in self._plugin_widgets.items():
            if name in global_keys or name.startswith('_'):
                continue
            if hasattr(w, 'value'):
                val = w.value
                if isinstance(val, (int, float, bool, str)):
                    params[name] = val
                elif isinstance(val, tuple):
                    params[name] = list(val)
                elif val is None:
                    pass
                else:
                    params[name] = val
        return params

    def _get_regime_multipliers(self):
        mults = {}
        if not hasattr(self, 'regime_checkbox') or not self.regime_checkbox.value:
            return mults
        method = getattr(self, '_effective_regime_method', None) or self.regime_method.value
        if method == 'volatility':
            names = ['Low Vol', 'High Vol']
        elif method == 'trend':
            names = ['Bull', 'Neutral', 'Bear']
        else:
            names = [f'State {i}' for i in range(self.hmm_states.value)]
        for name in names:
            attr = f'regime_mult_{name.replace(" ", "_")}'
            if hasattr(self, attr):
                mults[name] = getattr(self, attr).value
        return mults

