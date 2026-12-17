"""Centralized widget state management for HedgeFundBacktester UI."""
import json
import logging
import ipywidgets as widgets
from typing import Callable, Dict, List, Any, Optional, Tuple
from IPython.display import display, HTML

logger = logging.getLogger(__name__)


class WidgetStateManager:
    """Centralized widget visibility/state management to avoid callback spaghetti.

    Supports ipywidgets 7.x and 8.x.
    """

    def __init__(self):
        self._observers: Dict[int, Tuple[widgets.Widget, str, Callable]] = {}
        self._obs_counter: int = 0
        self._visibility_rules: Dict[widgets.Widget, Callable] = {}
        self._widget_refs: Dict[str, widgets.Widget] = {}

    def register_widget(self, name: str, widget: widgets.Widget):
        """Register a widget by name for later reference."""
        self._widget_refs[name] = widget

    def get_widget(self, name: str) -> Optional[widgets.Widget]:
        """Get a registered widget by name."""
        return self._widget_refs.get(name)

    def observe(self, widget: widgets.Widget, trait: str, callback: Callable):
        """Register an observer and track it for cleanup (8.x compat)."""
        widget.observe(callback, names=trait)
        self._obs_counter += 1
        self._observers[self._obs_counter] = (widget, trait, callback)

    def link_visibility(self, widget: widgets.Widget, condition_fn: Callable[[], bool]):
        """Show/hide widget based on condition_fn() returning bool."""
        def update(change=None):
            widget.layout.display = '' if condition_fn() else 'none'
        self._visibility_rules[widget] = condition_fn
        update()

    def link_visibility_to_widget(self, target_widget: widgets.Widget,
                                    source_widget: widgets.Widget,
                                    condition_fn: Callable[[Any], bool],
                                    trait: str = 'value'):
        """Show/hide target_widget based on source_widget value via condition_fn."""
        def update(change):
            target_widget.layout.display = '' if condition_fn(change.new) else 'none'
        source_widget.observe(update, names=trait)
        self._obs_counter += 1
        self._observers[self._obs_counter] = (source_widget, trait, update)
        update(type('obj', (object,), {'new': source_widget.value})())

    def update_all_visibility(self):
        """Re-evaluate all visibility rules."""
        for widget, condition_fn in self._visibility_rules.items():
            widget.layout.display = '' if condition_fn() else 'none'

    def save_state(self) -> Dict[str, Any]:
        """Serialize widget values to a JSON-safe dict."""
        state: Dict[str, Any] = {}
        for name, w in self._widget_refs.items():
            if hasattr(w, 'value'):
                val = w.value
                if isinstance(val, (int, float, bool, str, list, dict)):
                    state[name] = val
                elif val is None:
                    state[name] = None
                else:
                    try:
                        json.dumps(val)
                        state[name] = val
                    except (TypeError, ValueError):
                        state[name] = str(val)
        return state

    def load_state(self, state: Dict[str, Any]):
        """Restore widget values from a previously saved state dict."""
        for name, val in state.items():
            w = self._widget_refs.get(name)
            if w is not None and hasattr(w, 'value'):
                try:
                    w.value = val
                except Exception as e:
                    logger.warning("Failed to restore widget '%s' value: %s", name, e)

    def unobserve_all(self):
        """Remove all observers to prevent memory leaks."""
        for widget, trait, callback in list(self._observers.values()):
            try:
                widget.unobserve(callback, names=trait)
            except Exception as e:
                logger.warning("Failed to unobserve widget '%s': %s", widget, e)
        self._observers.clear()
        self._visibility_rules.clear()
        self._widget_refs.clear()

    def __del__(self):
        self.unobserve_all()


def create_header():
    """Create the header HTML - call explicitly, not at import time."""
    return HTML('''
    <div style="background: linear-gradient(90deg, #1e3a8a 0%, #3b82f6 100%); 
                padding: 1rem 2rem; border-radius: 0.5rem; margin-bottom: 1rem;
                box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1);">
        <h1 style="color: white; margin: 0; font-size: 1.5rem; font-weight: 600;">
            🏦 Hedge Fund Backtester
        </h1>
        <p style="color: rgba(255,255,255,0.8); margin: 0.5rem 0 0 0; font-size: 0.9rem;">
            Institutional-grade quantitative backtesting platform
        </p>
    </div>
    ''')