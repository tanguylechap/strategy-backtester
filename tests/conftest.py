"""Shared fixtures and state management for the test suite."""
import numpy as np
import pytest
from quant_research.core.plugin_base import PluginMeta
from quant_research.core.registry import get_registry


@pytest.fixture(autouse=True)
def seed_rng() -> None:
    """Seed numpy's RNG before each test for deterministic results."""
    np.random.seed(42)


@pytest.fixture(autouse=True)
def plugin_meta_state() -> None:
    """Save and restore plugin registries to prevent state leakage between tests."""
    saved = PluginMeta.plugins.copy()
    registry = get_registry()
    saved_lists = {
        "strategies": registry._strategies.copy(),
        "data_providers": registry._data_providers.copy(),
        "alpha_plugins": registry._alpha_plugins.copy(),
        "risk_plugins": registry._risk_plugins.copy(),
        "composers": registry._composers.copy(),
    }
    saved_discovered = getattr(registry, "_plugins_discovered", False)
    yield
    PluginMeta.plugins.clear()
    PluginMeta.plugins.update(saved)
    registry._strategies = saved_lists["strategies"]
    registry._data_providers = saved_lists["data_providers"]
    registry._alpha_plugins = saved_lists["alpha_plugins"]
    registry._risk_plugins = saved_lists["risk_plugins"]
    registry._composers = saved_lists["composers"]
    if saved_discovered:
        registry._plugins_discovered = True
    elif hasattr(registry, "_plugins_discovered"):
        delattr(registry, "_plugins_discovered")
