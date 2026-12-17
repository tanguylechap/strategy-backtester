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
            width='auto', height='900px',
            overflow='auto', border='1px solid #334155'
        )
        self.results_dict = None
        self.current_ticker = None
        self.data_dict = None
        self.raw_data_dict = None
        self.raw_returns = None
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

        # Plugin registry
        self._plugin_registry = None
        self._plugin_backtest_runner = None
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
    def display_interface(self):
        if not hasattr(self, 'controls') or self.controls is None:
            print("❌ Widgets not initialised.")
            return
        try:
            display(widgets.GridBox(children=[self.controls, self.output],
                                    layout=Layout(width='100%', grid_template_columns='540px 1fr', grid_gap='12px')))
        except Exception:
            display(VBox([self.controls, self.output]))

    def show(self):
        """Explicitly build and display the UI with header."""
        if not self._widgets_built:
            # Widgets should already be built in __init__
            pass
        # Display header
        display(create_header())
        # Display the interface
        self.display_interface()

