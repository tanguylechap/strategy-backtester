"""Quantitative research backtesting platform."""

__version__ = "0.1.0"

# Import submodules for easy access
from . import alpha
from . import analytics
from . import backtesting
from . import config
from . import data
from . import strategies
from . import validation
from . import risk
from . import utils
from . import fund
from . import execution

_LAZY_SUBMODULES = {"ui", "visualization"}


def __getattr__(name):
    if name in _LAZY_SUBMODULES:
        import importlib
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
