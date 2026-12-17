from __future__ import annotations

import importlib
import inspect
import logging
import pkgutil
import sys
from pathlib import Path
from typing import List, Optional, Type

from quant_research.core.plugin_base import BasePlugin
from quant_research.core.registry import PluginRegistry, register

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
        _import_plugins_from_path(path)

    # Collect all BasePlugin subclasses discovered via PluginMeta
    from quant_research.core.plugin_base import PluginMeta
    for name, cls in PluginMeta.plugins.items():
        if cls.__module__.startswith("quant_research.plugins"):
            try:
                registry.register(cls)
            except (ValueError, TypeError):
                pass

    return registry


def _import_plugins_from_path(path: str):
    """Import every .py file under *path* so PluginMeta picks them up."""
    p = Path(path)
    if not p.is_dir():
        return

    # compute the package prefix
    parent = Path(__file__).parent.parent  # quant_research
    try:
        rel = p.relative_to(parent)
    except ValueError:
        return

    parts = list(rel.parts)
    package_name = "quant_research." + ".".join(parts)

    for fpath in sorted(p.glob("*.py")):
        if fpath.name.startswith("_"):
            continue
        module_name = package_name + "." + fpath.stem
        if module_name not in sys.modules:
            try:
                importlib.import_module(module_name)
            except Exception:
                logger.warning("Failed to import plugin module: %s", module_name)
