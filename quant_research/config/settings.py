"""Shared configuration, warning filters, and library-availability flags."""
import os
from copy import deepcopy
import logging
import warnings
import threading
import time
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

warnings.filterwarnings('once')

# Dummy scipy.stats replacement (used when scipy is missing)
class _DummyNorm:
    @staticmethod
    def ppf(p):
        return np.sqrt(2) * np.erfinv(2 * p - 1)

class DummyStats:
    norm = _DummyNorm()


# ---------- YAML config loader ----------
_CONFIG_DIR = os.path.join(os.path.dirname(__file__))
_CONFIG_CACHE: dict = {}
_CONFIG_CACHE_LOCK = threading.Lock()
_CONFIG_CACHE_TTL = 300  # 5 minutes
_CONFIG_CACHE_TIMESTAMPS: dict = {}

def load_config(name: str) -> dict:
    """Load a YAML config file from the config/ directory (cached with TTL)."""
    with _CONFIG_CACHE_LOCK:
        now = time.time()
        if name in _CONFIG_CACHE:
            if now - _CONFIG_CACHE_TIMESTAMPS.get(name, 0) < _CONFIG_CACHE_TTL:
                return deepcopy(_CONFIG_CACHE[name])
            # Expired — clear so we reload
            _CONFIG_CACHE.pop(name, None)
            _CONFIG_CACHE_TIMESTAMPS.pop(name, None)

        if yaml is None:
            return {}
        path = os.path.join(_CONFIG_DIR, name)
        if not os.path.exists(path):
            path = os.path.join(_CONFIG_DIR, f'{name}.yaml')
        if not os.path.exists(path):
            return {}
        try:
            with open(path) as f:
                cfg = yaml.safe_load(f) or {}
                _CONFIG_CACHE[name] = cfg
                _CONFIG_CACHE_TIMESTAMPS[name] = now
                return deepcopy(cfg)
        except Exception as e:
            logging.getLogger(__name__).warning("Failed to load config '%s': %s", name, e)
            return {}

def load_defaults() -> dict:
    return load_config('defaults.yaml')

def load_strategy_config(name: str) -> dict:
    name = name.removesuffix('.yaml').removesuffix('.yml')
    return load_config(os.path.join('strategies', f'{name}.yaml'))

def load_portfolio_config() -> dict:
    return load_config('portfolio.yaml')


def load_validation_config() -> dict:
    return load_config('validation.yaml')


def load_composer_config(name: str) -> dict:
    """Load a composer pipeline YAML config from config/composers/."""
    name = name.removesuffix('.yaml').removesuffix('.yml')
    return load_config(os.path.join('composers', f'{name}.yaml'))

def clear_config_cache() -> None:
    """Clear the config cache (for testing)."""
    with _CONFIG_CACHE_LOCK:
        _CONFIG_CACHE.clear()
        _CONFIG_CACHE_TIMESTAMPS.clear()