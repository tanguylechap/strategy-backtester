"""Shared fixtures and state management for the test suite."""
import numpy as np
import pytest
from quant_research.core.plugin_base import PluginMeta


@pytest.fixture(autouse=True)
def seed_rng() -> None:
    """Seed numpy's RNG before each test for deterministic results."""
    np.random.seed(42)


@pytest.fixture(autouse=True)
def plugin_meta_state() -> None:
    """Save and restore PluginMeta.plugins to prevent state leakage between tests."""
    saved = PluginMeta.plugins.copy()
    yield
    PluginMeta.plugins.clear()
    PluginMeta.plugins.update(saved)
