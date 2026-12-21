"""Interactive backtester with ipywidgets UI – thin coordinator, delegates to runners."""
import logging
import traceback
from typing import Dict, Optional

logger = logging.getLogger(__name__)

import ipywidgets as widgets
from ipywidgets import VBox, Output, Layout
try:
    from IPython.display import display
except ImportError:
    display = print

from ..backtesting.runner import BacktestRunner
from ..backtesting.optimisation import OptimisationRunner
from .visibility import VisibilityRuleEngine
from .state import WidgetStateManager, create_header
from .widgets import WidgetsMixin
from .callbacks import CallbacksMixin
from .views import ViewsMixin



class HedgeFundBacktester(WidgetsMixin, CallbacksMixin, ViewsMixin):
    def __init__(self):
        # ---------- state attributes ----------
        self.data = None
        self.benchmark_data = None
        self.factor_data = None
        self.results = None
        self.metrics = None
        self.run_monte_carlo = False
        self.monte_carlo_results = None
        self.optimization_results = None
        self.output = Output()
        self.output.layout = Layout(
            width='auto', height='300px',
            overflow='auto', border='none'
        )
        self.overview_output = Output(layout=Layout(width='100%', overflow='auto'))
        self.charts_output = Output(layout=Layout(width='100%', overflow='auto'))
        self.risk_output = Output(layout=Layout(width='100%', overflow='auto'))
        self.optimisation_output = Output(layout=Layout(width='100%', overflow='auto'))
        self.results_dict = None
        self.current_ticker = None
        self.data_dict = None
        self.raw_data_dict = None
        self.raw_returns = None
        self.portfolio_returns = None
        self.composite_signal = None
        self.benchmark_regimes = None
        self.regimes_dict = {}
        self._optimizing = False
        self._hmm_cache_key = None
        self.regimes = None
        self.last_ml_gen = None
        self.last_orchestrator_regimes = None
        self.last_orchestrator_raw_returns = None
        self.cross_asset_data = {}
        self.risk_attribution_results = None
        self.available_indicators = [
            'SMA_20', 'SMA_50', 'EMA_12', 'EMA_26',
            'RSI', 'MACD', 'BB', 'ATR', 'VWAP', 'OBV',
            'Stoch', 'CCI', 'ADX', 'MFI',
        ]
        self.available_strategies = [
            'Buy & Hold',
            'Moving Average Crossover',
            'RSI Strategy',
            'Mean Reversion (BB)',
            'Momentum',
            'MACD Crossover',
            'Hull Suite',
            'Composite Alpha',
            'Long-Short Portfolio',
            'ML Alpha',
            'Ranking Alpha',
        ]
        # Runners
        self.backtest_runner = BacktestRunner()
        self.optimisation_runner = OptimisationRunner()
        self._state_manager = WidgetStateManager()
        self._widgets_built = False
        self._opt_running = False
        self._opt_cancel_event = None
        self._opt_thread = None
        self._per_ticker_multipliers = None
        self._last_per_ticker_research = None

        # Plugin registry
        self._plugin_registry = None
        self._plugin_widgets: Dict[str, widgets.Widget] = {}
        self._visibility_engine: Optional[VisibilityRuleEngine] = None
        self._setup_plugin_registry()

        try:
            self.setup_widgets()
            print("✅ Widgets initialised successfully.")
        except Exception as e:
            print(f"❌ Widget initialisation failed: {e}")
            traceback.print_exc()
            self.controls = None
    def _get_live_fund_panel(self):
        """Build the Live Paper Fund panel lazily so headless imports stay light."""
        panel = getattr(self, 'live_fund_panel', None)
        if panel is None:
            from .live_fund import LiveFundPanel
            panel = LiveFundPanel(host=self)
            self.live_fund_panel = panel
        return panel

    def _build_app_header(self):
        from .components import pill
        return widgets.HTML(
            '<div class="qrx-header">'
            '<div><div class="qrx-brand-kicker">Quant Research</div>'
            '<div class="qrx-brand-title">Research Terminal</div>'
            '<div class="qrx-brand-sub">Backtest, validate, and paper-trade systematic strategies.</div></div>'
            f'<div class="qrx-header-badges">{pill("FIXED DARK", "accent")}{pill("RESEARCH", "neutral")}{pill("PAPER", "positive")}</div>'
            '</div>'
        )

    def display_interface(self):
        if not hasattr(self, 'controls') or self.controls is None:
            print("❌ Widgets not initialised.")
            return
        from .theme import theme_html
        from .chrome_tabs import ChromeTabs
        from .help import HelpPanel
        try:
            backtester_view = self._build_backtester_view()
            live_panel = self._get_live_fund_panel()
            help_panel = getattr(self, 'help_panel', None) or HelpPanel()
            self.help_panel = help_panel
            self._main_tabs = ChromeTabs([
                ("Backtester", backtester_view),
                ("Live Paper Fund", live_panel.widget),
                ("Help & Concepts", help_panel.widget),
            ])
            app = VBox(
                [theme_html(), self._build_app_header(), self._main_tabs.widget],
                layout=Layout(width='100%', max_width='1600px'),
            )
            app.add_class('qrx-app')
            display(app)
        except Exception as exc:
            logger.exception("Could not display terminal interface: %s", exc)
            try:
                display(VBox([self.controls, self.output]))
            except Exception:
                print("❌ Could not display interface.")

    def show(self):
        """Explicitly build and display the UI with header."""
        if not self._widgets_built:
            # Widgets should already be built in __init__
            pass
        # Display the full terminal shell and interface
        self.display_interface()

