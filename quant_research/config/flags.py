"""Centralized dependency detection - single source of truth for library availability."""
import logging

logger = logging.getLogger(__name__)

_FLAGS_CACHE: dict = None


def check_dependencies() -> dict:
    """Check all optional dependencies once at startup.
    
    Returns:
        dict: Mapping of flag names to boolean availability.
    """
    flags = {}
    for name, module in [
        ('STATSMODELS_AVAILABLE', 'statsmodels'),
        ('HMM_AVAILABLE', 'hmmlearn'),
        ('XGB_AVAILABLE', 'xgboost'),
        ('LGB_AVAILABLE', 'lightgbm'),
        ('SKLEARN_AVAILABLE', 'sklearn'),
        ('SCIPY_AVAILABLE', 'scipy'),
        ('MOONSHOT_AVAILABLE', 'moonshot'),
        ('DOTENV_AVAILABLE', 'dotenv'),
    ]:
        try:
            __import__(module)
            flags[name] = True
        except ImportError:
            flags[name] = False
            logger.debug("Optional dependency '%s' not available", module)
    # pandas_ta or pandas_ta_classic
    flags['TA_AVAILABLE'] = False
    for mod in ('pandas_ta', 'pandas_ta_classic'):
        try:
            __import__(mod)
            flags['TA_AVAILABLE'] = True
            break
        except ImportError:
            pass
    if not flags['TA_AVAILABLE']:
        logger.debug("Optional dependency 'pandas_ta' not available")
    return flags


def get_flags() -> dict:
    """Get the cached dependency flags."""
    global _FLAGS_CACHE
    if _FLAGS_CACHE is None:
        _FLAGS_CACHE = check_dependencies()
    return _FLAGS_CACHE