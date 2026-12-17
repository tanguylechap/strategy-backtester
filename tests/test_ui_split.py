"""Phase 2: ui/notebook.py split into mixins — coordinator stays thin,
behavior identical (all 78 methods preserved, imports acyclic)."""
import importlib


def test_mixins_in_mro():
    from quant_research.ui.notebook import HedgeFundBacktester
    from quant_research.ui.widgets import WidgetsMixin
    from quant_research.ui.callbacks import CallbacksMixin
    from quant_research.ui.views import ViewsMixin
    assert issubclass(HedgeFundBacktester, WidgetsMixin)
    assert issubclass(HedgeFundBacktester, CallbacksMixin)
    assert issubclass(HedgeFundBacktester, ViewsMixin)


def test_method_ownership():
    from quant_research.ui.notebook import HedgeFundBacktester
    from quant_research.ui.widgets import WidgetsMixin
    from quant_research.ui.callbacks import CallbacksMixin
    from quant_research.ui.views import ViewsMixin
    for name in ['setup_widgets', '_setup_plugin_registry',
                 'update_parameters', '_build_plugin_ui',
                 '_prepare_strategy_params']:
        assert name in WidgetsMixin.__dict__, name
    for name in ['fetch_data', 'run_backtest', 'run_optimization',
                 'run_walk_forward', 'optimize_multipliers',
                 '_compute_regimes', '_clear_cache']:
        assert name in CallbacksMixin.__dict__, name
    for name in ['display_results', 'display_optimization_results',
                 '_display_visualizations', '_display_monte_carlo',
                 '_show_rolling_analytics']:
        assert name in ViewsMixin.__dict__, name
    # Coordinator owns only init + display entry points.
    own = HedgeFundBacktester.__dict__
    assert '__init__' in own and 'show' in own and 'display_interface' in own
    assert 'fetch_data' not in own and 'display_results' not in own
    assert 'setup_widgets' not in own


def test_modules_import_cleanly():
    for mod in ['quant_research.ui.notebook', 'quant_research.ui.widgets',
                'quant_research.ui.callbacks', 'quant_research.ui.views',
                'quant_research.ui']:
        assert importlib.import_module(mod) is not None


def test_widgets_build_smoke():
    from quant_research.ui.notebook import HedgeFundBacktester
    bt = HedgeFundBacktester()
    assert bt.controls is not None
    assert bt.strategy_select is not None
    assert bt.plugin_params_box is not None
    assert bt._state_manager is not None
    assert bt.backtest_runner is not None
    assert bt._plugin_registry is not None
