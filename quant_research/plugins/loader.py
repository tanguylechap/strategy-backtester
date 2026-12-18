from __future__ import annotations

import importlib
import importlib.util
import logging
import sys
from pathlib import Path
from typing import List, Optional

from quant_research.core.registry import PluginRegistry

logger = logging.getLogger(__name__)


def discover_plugins(
    registry: Optional[PluginRegistry] = None,
    paths: Optional[List[str]] = None,
) -> PluginRegistry:
    """Scan all plugin packages under quant_research/plugins/ and register them."""
    if registry is None:
        from quant_research.core.registry import get_registry
        registry = get_registry()

    if paths is None:
        paths = [
            str(Path(__file__).parent / "strategies"),
            str(Path(__file__).parent / "data_sources"),
            str(Path(__file__).parent / "composers"),
            str(Path(__file__).parent / "alpha"),
            str(Path(__file__).parent / "risk"),
        ]

    for path in paths:
        _import_plugins_from_path(path, registry)

    # Collect all BasePlugin subclasses discovered via PluginMeta
    from quant_research.core.plugin_base import PluginMeta
    for name, cls in list(PluginMeta.plugins.items()):
        if cls.__module__.startswith("quant_research.plugins"):
            try:
                registry.register(cls)
            except (ValueError, TypeError):
                pass

    return registry


def _register_module_plugins(module, registry):
    from quant_research.core.plugin_base import (
        AlphaPlugin, DataProviderPlugin, RiskPlugin,
        StrategyComposer, StrategyPlugin,
    )
    base_types = (StrategyPlugin, DataProviderPlugin, AlphaPlugin,
                  RiskPlugin, StrategyComposer)
    for obj in vars(module).values():
        if (isinstance(obj, type)
                and obj.__module__ == module.__name__
                and issubclass(obj, base_types)
                and obj not in base_types
                and not getattr(obj, '__abstractmethods__', None)):
            try:
                registry.register(obj)
            except (ValueError, TypeError):
                pass


def _import_plugins_from_path(path: str, registry=None):
    """Import every plugin module under *path* and register its classes."""
    p = Path(path)
    if not p.is_dir():
        return

    parent = Path(__file__).parent.parent  # quant_research
    try:
        rel = p.relative_to(parent)
        package_name = "quant_research." + ".".join(rel.parts)
        module_names = []
        for fpath in sorted(p.glob("*.py")):
            if fpath.name.startswith("_"):
                continue
            module_names.append(package_name + "." + fpath.stem)
    except ValueError:
        # External plugin directory: import by file path and register classes.
        if registry is None:
            return
        for fpath in sorted(p.glob("*.py")):
            if fpath.name.startswith("_"):
                continue
            mod_name = f"quant_research_external_{fpath.stem}"
            try:
                if mod_name in sys.modules:
                    module = sys.modules[mod_name]
                else:
                    spec = importlib.util.spec_from_file_location(mod_name, fpath)
                    if spec is None or spec.loader is None:
                        continue
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[mod_name] = module
                    spec.loader.exec_module(module)
                _register_module_plugins(module, registry)
            except Exception as e:
                logger.warning("Failed to import plugin module %s: %s", fpath, e)
        return

    for module_name in module_names:
        try:
            module = (sys.modules[module_name] if module_name in sys.modules
                      else importlib.import_module(module_name))
        except Exception as e:
            logger.warning("Failed to import plugin module %s: %s", module_name, e)
            continue
        if registry is not None:
            _register_module_plugins(module, registry)
