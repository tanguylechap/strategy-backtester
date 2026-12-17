"""Schema-aware YAML configuration for plugins.

Loads strategy YAML configs and validates/merges them against ParamDef schemas,
then provides helpers to export a full backtest config back to YAML.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Type

import yaml

from ..core.schema_types import ParamDef


def validate_against_schema(
    params: Dict[str, Any],
    schema: List[ParamDef],
    strict: bool = False,
) -> Dict[str, Any]:
    """Validate and type-coerce a param dict against a ParamDef schema.

    Args:
        params: Raw values from YAML (or user input).
        schema: ParamDef list from the plugin.
        strict: If True, raise on unknown params; if False, warn and skip.

    Returns:
        Cleaned dict with all values coerced to the schema's dtype.
    """
    validated: Dict[str, Any] = {}
    schema_map = {p.name: p for p in schema}

    for name, val in params.items():
        p = schema_map.get(name)
        if p is None:
            if strict:
                raise ValueError(f"Unknown parameter '{name}' not in schema")
            validated[name] = val
            continue

        try:
            if p.dtype is int:
                validated[name] = int(val)
            elif p.dtype is float:
                validated[name] = float(val)
            elif p.dtype is bool:
                if isinstance(val, str):
                    validated[name] = val.lower() == 'true'
                else:
                    validated[name] = bool(val)
            elif p.dtype is str:
                validated[name] = str(val)
            elif p.dtype is list:
                validated[name] = list(val) if isinstance(val, (list, tuple)) else [val]
            else:
                validated[name] = val
        except (ValueError, TypeError) as e:
            raise ValueError(f"Param '{name}': cannot coerce {val!r} to {p.dtype.__name__}: {e}")

        # Range checks
        if p.min is not None and isinstance(validated[name], (int, float)):
            if validated[name] < p.min:
                raise ValueError(f"Param '{name}' value {validated[name]} < min {p.min}")
        if p.max is not None and isinstance(validated[name], (int, float)):
            if validated[name] > p.max:
                raise ValueError(f"Param '{name}' value {validated[name]} > max {p.max}")

    # Fill missing schema defaults (if not already in params)
    for p in schema:
        if p.name not in validated and p.default is not None:
            validated[p.name] = p.default

    return validated


def load_plugin_config(
    plugin_name: str,
    schema: Optional[List[ParamDef]] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """Load YAML config for a plugin and optionally validate against its schema.

    The config is loaded from ``config/strategies/<plugin_name>.yaml``
    (the internal name is used as the filename).

    Args:
        plugin_name: Internal plugin name (e.g. ``"ma_crossover"``).
        schema: ParamDef list for validation/coercion.
        strict: Passed through to ``validate_against_schema``.

    Returns:
        The ``params`` dict from the YAML file, optionally validated.
    """
    from .settings import load_strategy_config
    raw = load_strategy_config(plugin_name)
    yaml_params = raw.get("params", {})
    if schema:
        return validate_against_schema(yaml_params, schema, strict=strict)
    return yaml_params


def export_plugin_config(
    plugin_name: str,
    display_name: str,
    params: Dict[str, Any],
    schema: Optional[List[ParamDef]] = None,
) -> str:
    """Serialize a plugin's parameters to a YAML string.

    Args:
        plugin_name: Internal name (for filename suggestion).
        display_name: Human-readable name.
        params: The current param values.
        schema: Optional schema — only schema-defined params are included.

    Returns:
        YAML string ready to write to file.
    """
    if schema:
        schema_names = {p.name for p in schema}
        filtered = {k: v for k, v in params.items() if k in schema_names}
    else:
        filtered = dict(params)

    doc = {
        "name": display_name,
        "params": filtered,
    }
    return yaml.dump(doc, default_flow_style=False, sort_keys=False)


def schema_to_yaml(schema: List[ParamDef]) -> str:
    """Serialize a ParamDef schema to a YAML comment/example block."""
    lines = ["# Parameter schema — auto-generated from plugin"]
    for p in schema:
        d = p.to_dict()
        lines.append(f"#   {d['name']}: {d.get('default', '')}")
        if dtype := d.get("dtype"):
            lines.append(f"#     type={dtype}  range=[{d.get('min', '')}:{d.get('max', '')}]")
    return "\n".join(lines)


def write_plugin_config(
    plugin_name: str,
    params: Dict[str, Any],
    schema: Optional[List[ParamDef]] = None,
    display_name: Optional[str] = None,
    config_dir: Optional[str] = None,
) -> str:
    """Write a plugin's params to a YAML config file on disk.

    Returns the file path written to.
    """
    if config_dir is None:
        from .settings import _CONFIG_DIR
        config_dir = _CONFIG_DIR

    strategies_dir = os.path.join(config_dir, "strategies")
    os.makedirs(strategies_dir, exist_ok=True)

    path = os.path.join(strategies_dir, f"{plugin_name}.yaml")
    header = schema_to_yaml(schema) if schema else ""
    body = export_plugin_config(plugin_name, display_name or plugin_name, params, schema)

    with open(path, "w") as f:
        if header:
            f.write(header + "\n\n")
        f.write(body)

    return path
