import logging
import os
import stat
import warnings

from .flags import get_flags
from .settings import (
    _DummyNorm, DummyStats,
    load_config, load_defaults, load_strategy_config,
    load_composer_config,
    load_portfolio_config, load_validation_config,
)

# Initialize and expose dependency flags
_FLAGS = get_flags()

_self_path = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_self_path)
_test_file = os.path.join(_project_root, 'config', '__init__.py')
if os.path.isfile(_test_file):
    _file_stat = os.stat(_test_file)
    _is_world_writable = bool(_file_stat.st_mode & stat.S_IWOTH)
    # On NTFS/WSL mounts, os.stat always shows 0o777 — skip false positives
    _is_ntfs_mount = os.name == 'nt' or '/mnt/' in _test_file
    if _is_world_writable and not _is_ntfs_mount:
        if not _FLAGS.get('_SECURITY_WARNED'):
            _FLAGS['_SECURITY_WARNED'] = True
            warnings.warn(
                "Project source files are world-writable. This is a security risk: "
                "any user or process on this system can modify trading source code, "
                "config, and cache data.\n"
                "  Fix: chmod go-w on the project directory, or move to a non-world-writable path.",
                RuntimeWarning, stacklevel=2,
            )
for _name in ('_self_path', '_project_root', '_test_file', '_file_stat',
              '_is_world_writable', '_is_ntfs_mount'):
    globals().pop(_name, None)
TA_AVAILABLE = _FLAGS.get('TA_AVAILABLE', False)
SCIPY_AVAILABLE = _FLAGS.get('SCIPY_AVAILABLE', False)
HMM_AVAILABLE = _FLAGS.get('HMM_AVAILABLE', False)
STATSMODELS_AVAILABLE = _FLAGS.get('STATSMODELS_AVAILABLE', False)
XGB_AVAILABLE = _FLAGS.get('XGB_AVAILABLE', False)
LGB_AVAILABLE = _FLAGS.get('LGB_AVAILABLE', False)
SKLEARN_AVAILABLE = _FLAGS.get('SKLEARN_AVAILABLE', False)
DOTENV_AVAILABLE = _FLAGS.get('DOTENV_AVAILABLE', False)
MOONSHOT_AVAILABLE = _FLAGS.get('MOONSHOT_AVAILABLE', False)
