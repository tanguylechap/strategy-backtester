"""User-editable live strategy selection and parameters.

This module is the single source of truth shared by the Live Paper Fund UI and
the paper trading runner. The config is intentionally explicit: enabled
strategies, capital weights, and every parameter are stored in one YAML file.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import yaml

CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "live_strategies.yaml"
TECHNICAL_NAMES: tuple[str, ...] = (
    "ma_crossover",
    "rsi_strategy",
    "mean_reversion",
    "momentum",
    "macd_crossover",
)
DEFAULT_COMPONENT_WEIGHTS: Dict[str, float] = {name: 1.0 for name in TECHNICAL_NAMES}
REGIME_DEFAULTS: Dict[str, Any] = {
    "enabled": False,
    "method": "hmm",
    "benchmark": "SPY",
    "n_states": 3,
    "train_window": 504,
    "test_window": 21,
    "smooth_window": 1,
    "sort_by": "volatility",
}
DEFAULT_REGIME_MULTIPLIERS: Dict[str, float] = {"State 0": 1.0, "State 1": 1.0, "State 2": 1.0}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    label: str
    dtype: str  # int, float, bool, str
    default: Any
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    step: Optional[float] = None
    options: Optional[tuple[Any, ...]] = None
    help: str = ""


@dataclass(frozen=True)
class StrategySpec:
    internal: str
    display: str
    description: str
    category: str
    params: tuple[ParamSpec, ...] = field(default_factory=tuple)
    default_weight: float = 0.125
    structured: Optional[str] = None  # "component_weights" for Composite Alpha


STRATEGY_SPECS: tuple[StrategySpec, ...] = (
    StrategySpec(
        internal="buy_hold",
        display="Buy & Hold",
        description="Long every universe member with equal weight.",
        category="Benchmark",
    ),
    StrategySpec(
        internal="ma_crossover",
        display="Moving Average Crossover",
        description="Long when the short moving average is above the long average; short when below (if enabled).",
        category="Trend",
        params=(
            ParamSpec("short_ma", "Short MA (bars)", "int", 20, 2, 1000, 1, help="Short moving-average window in bars."),
            ParamSpec("long_ma", "Long MA (bars)", "int", 50, 3, 2000, 1, help="Long moving-average window in bars."),
            ParamSpec("allow_short", "Allow short", "bool", True, help="Emit short signals when the short MA is below the long MA."),
        ),
    ),
    StrategySpec(
        internal="rsi_strategy",
        display="RSI Strategy",
        description="Long oversold RSI; short overbought RSI when shorting is enabled.",
        category="Mean reversion",
        params=(
            ParamSpec("rsi_period", "RSI period (bars)", "int", 14, 2, 500, 1, help="RSI lookback in bars."),
            ParamSpec("oversold", "Oversold level", "int", 30, 1, 49, 1, help="Long when RSI is below this level."),
            ParamSpec("overbought", "Overbought level", "int", 70, 51, 99, 1, help="Short when RSI is above this level."),
            ParamSpec("allow_short", "Allow short", "bool", True, help="Enable short signals above the overbought level."),
        ),
    ),
    StrategySpec(
        internal="mean_reversion",
        display="Mean Reversion (BB)",
        description="Long lower Bollinger Band, short upper Bollinger Band.",
        category="Mean reversion",
        params=(
            ParamSpec("bb_period", "BB period (bars)", "int", 20, 5, 1000, 1, help="Bollinger Band lookback."),
            ParamSpec("bb_std", "BB std dev", "float", 2.0, 0.1, 10.0, 0.1, help="Band width in standard deviations."),
            ParamSpec("bb_lower_thresh", "Lower threshold", "float", 0.2, 0.0, 0.5, 0.05, help="Long below this band position (0 = lower band)."),
            ParamSpec("bb_upper_thresh", "Upper threshold", "float", 0.8, 0.5, 1.0, 0.05, help="Short above this band position (1 = upper band)."),
            ParamSpec("allow_short", "Allow short", "bool", True, help="Enable short signals above the upper threshold."),
        ),
    ),
    StrategySpec(
        internal="momentum",
        display="Momentum",
        description="Volatility-adjusted momentum above or below a threshold.",
        category="Momentum",
        params=(
            ParamSpec("lookback", "Lookback (bars)", "int", 20, 2, 1000, 1, help="Momentum lookback in bars."),
            ParamSpec("threshold", "Threshold", "float", 0.05, 0.0, 5.0, 0.01, help="Signal threshold on normalized momentum."),
            ParamSpec("allow_short", "Allow short", "bool", True, help="Enable short signals for negative momentum."),
        ),
    ),
    StrategySpec(
        internal="macd_crossover",
        display="MACD Crossover",
        description="Long on MACD cross above signal line; short on cross below.",
        category="Trend",
        params=(
            ParamSpec("macd_fast", "Fast EMA", "int", 12, 2, 200, 1, help="Fast EMA period."),
            ParamSpec("macd_slow", "Slow EMA", "int", 26, 3, 400, 1, help="Slow EMA period."),
            ParamSpec("macd_signal", "Signal EMA", "int", 9, 1, 200, 1, help="MACD signal-line EMA period."),
            ParamSpec("allow_short", "Allow short", "bool", True, help="Enable short signals on bearish crosses."),
        ),
    ),
    StrategySpec(
        internal="composite",
        display="Composite Alpha",
        description="Weighted average of the configured technical signals. Component strategies use the parameters set in this live config.",
        category="Composite",
        structured="component_weights",
    ),
    StrategySpec(
        internal="long_short",
        display="Long-Short Portfolio",
        description="Cross-sectional long top / short bottom composite-signal names.",
        category="Long-short",
        params=(
            ParamSpec("top_pct", "Top / bottom fraction", "float", 0.1, 0.001, 0.5, 0.01, help="Fraction of ranked names per leg."),
            ParamSpec("weighting", "Weighting", "str", "equal", options=("equal", "rank", "vol_parity"), help="How leg weights are allocated."),
            ParamSpec("stability_filter", "Stability filter", "bool", False, help="Keep previous weights when the sign is unchanged."),
            ParamSpec("min_weight_change", "Min weight change", "float", 0.0, 0.0, 0.5, 0.005, help="Ignore smaller target changes."),
            ParamSpec("ls_max_weight", "Max position weight", "float", 0.2, 0.01, 1.0, 0.01, help="Per-name weight cap inside the strategy."),
            ParamSpec("beta_neutral", "Beta neutral", "bool", False, help="Apply the strategy's beta-neutral adjustment when benchmark returns are available."),
            ParamSpec("rebalance_freq", "Rebalance", "str", "D", options=("D", "W", "M", "Q", "Y"), help="Rebalance frequency; D is recommended for 1-minute live bars."),
        ),
    ),
)

SPEC_BY_NAME: Dict[str, StrategySpec] = {spec.internal: spec for spec in STRATEGY_SPECS}


def default_params(spec: StrategySpec) -> Dict[str, Any]:
    if spec.structured == "component_weights":
        return {"component_weights": deepcopy(DEFAULT_COMPONENT_WEIGHTS)}
    return {param.name: param.default for param in spec.params}


def default_regime_overlay(enabled: bool = False) -> Dict[str, Any]:
    return {
        **REGIME_DEFAULTS,
        "enabled": bool(enabled),
        "multipliers": dict(DEFAULT_REGIME_MULTIPLIERS),
    }


def default_live_config() -> Dict[str, Any]:
    """Default live setup: Buy & Hold only at 12.5% with a 3x HMM overlay.

    State 0 is the lowest-volatility state, State 1 middle, State 2 highest.
    The remaining 87.5% is cash until a 3x state raises Buy & Hold to 37.5%.
    """
    strategies: Dict[str, Any] = {}
    for spec in STRATEGY_SPECS:
        is_buy_hold = spec.internal == "buy_hold"
        overlay = default_regime_overlay(enabled=is_buy_hold)
        if is_buy_hold:
            overlay["multipliers"] = {"State 0": 1.0, "State 1": 3.0, "State 2": 3.0}
        strategies[spec.internal] = {
            "enabled": is_buy_hold,
            "capital_weight": 0.125 if is_buy_hold else 0.0,
            "params": default_params(spec),
            "regime_overlay": overlay,
        }
    return {"version": 1, "strategies": strategies}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    return bool(value)


def _coerce_param(spec: ParamSpec, value: Any) -> Any:
    if spec.dtype == "int":
        return int(value)
    if spec.dtype == "float":
        return float(value)
    if spec.dtype == "bool":
        return _as_bool(value)
    return str(value)


def _validate_strategy_params(name: str, params: Mapping[str, Any]) -> List[str]:
    spec = SPEC_BY_NAME[name]
    errors: List[str] = []
    if spec.structured == "component_weights":
        weights = params.get("component_weights")
        if not isinstance(weights, Mapping):
            return [f"{name}: component_weights must be a mapping"]
        unknown = set(weights) - set(TECHNICAL_NAMES)
        if unknown:
            errors.append(f"{name}: unknown component(s): {sorted(unknown)}")
        total = 0.0
        for comp in TECHNICAL_NAMES:
            try:
                value = float(weights.get(comp, 0.0))
            except (TypeError, ValueError):
                errors.append(f"{name}: component weight {comp} must be numeric")
                continue
            if value < 0:
                errors.append(f"{name}: component weight {comp} cannot be negative")
            total += value
        if total <= 0:
            errors.append(f"{name}: at least one component weight must be positive")
        return errors

    for p in spec.params:
        if p.name not in params:
            errors.append(f"{name}: missing parameter {p.name}")
            continue
        try:
            value = _coerce_param(p, params[p.name])
        except (TypeError, ValueError):
            errors.append(f"{name}: {p.name} must be {p.dtype}")
            continue
        if p.options is not None and value not in p.options:
            errors.append(f"{name}: {p.name} must be one of {list(p.options)}")
        if p.dtype in ("int", "float"):
            if p.minimum is not None and value < p.minimum:
                errors.append(f"{name}: {p.name} must be >= {p.minimum}")
            if p.maximum is not None and value > p.maximum:
                errors.append(f"{name}: {p.name} must be <= {p.maximum}")
    p = {item.name: _coerce_param(item, params[item.name]) for item in spec.params if item.name in params}
    if name == "ma_crossover" and p.get("short_ma", 0) >= p.get("long_ma", 0):
        errors.append("ma_crossover: short_ma must be < long_ma")
    if name == "rsi_strategy" and p.get("oversold", 0) >= p.get("overbought", 100):
        errors.append("rsi_strategy: oversold must be < overbought")
    if name == "mean_reversion" and p.get("bb_lower_thresh", 0) >= p.get("bb_upper_thresh", 1):
        errors.append("mean_reversion: bb_lower_thresh must be < bb_upper_thresh")
    if name == "macd_crossover" and p.get("macd_fast", 0) >= p.get("macd_slow", 0):
        errors.append("macd_crossover: macd_fast must be < macd_slow")
    return errors


def _validate_regime_overlay(name: str, overlay: Any) -> List[str]:
    if overlay is None:
        return []
    if not isinstance(overlay, Mapping):
        return [f"{name}: regime_overlay must be a mapping"]
    if not _as_bool(overlay.get("enabled", False)):
        return []
    errors: List[str] = []
    if str(overlay.get("method", "hmm")).lower() != "hmm":
        errors.append(f"{name}: regime_overlay.method must be 'hmm'")
    if str(overlay.get("sort_by", "volatility")).lower() != "volatility":
        errors.append(f"{name}: regime_overlay.sort_by must be 'volatility'")
    try:
        n_states = int(overlay.get("n_states", 3))
        train_window = int(overlay.get("train_window", 504))
        test_window = int(overlay.get("test_window", 21))
        smooth_window = int(overlay.get("smooth_window", 1))
    except (TypeError, ValueError):
        return errors + [f"{name}: regime_overlay numeric settings must be integers"]
    if not (2 <= n_states <= 5):
        errors.append(f"{name}: regime_overlay.n_states must be between 2 and 5")
    if train_window < 252:
        errors.append(f"{name}: regime_overlay.train_window must be >= 252")
    if test_window < 1:
        errors.append(f"{name}: regime_overlay.test_window must be >= 1")
    if smooth_window < 1:
        errors.append(f"{name}: regime_overlay.smooth_window must be >= 1")
    if not str(overlay.get("benchmark", "") or "").strip():
        errors.append(f"{name}: regime_overlay.benchmark is required")
    multipliers = overlay.get("multipliers")
    if not isinstance(multipliers, Mapping):
        return errors + [f"{name}: regime_overlay.multipliers must be a mapping"]
    expected = {f"State {i}" for i in range(n_states)}
    if set(multipliers) != expected:
        errors.append(f"{name}: regime_overlay.multipliers must have exactly {sorted(expected)}")
    for key, value in multipliers.items():
        try:
            val = float(value)
        except (TypeError, ValueError):
            errors.append(f"{name}: multiplier {key} must be numeric")
            continue
        if not (val >= 0 and val < float("inf")):
            errors.append(f"{name}: multiplier {key} must be finite and non-negative")
    return errors


def validate_live_config(config: Mapping[str, Any]) -> List[str]:
    """Return a list of human-readable validation errors (empty means valid)."""
    errors: List[str] = []
    strategies = config.get("strategies") if isinstance(config, Mapping) else None
    if not isinstance(strategies, Mapping):
        return ["config must contain a 'strategies' mapping"]
    unknown = set(strategies) - set(SPEC_BY_NAME)
    if unknown:
        errors.append(f"unknown strategies: {sorted(unknown)}")
    enabled_weight = 0.0
    enabled_count = 0
    for name, spec in SPEC_BY_NAME.items():
        entry = strategies.get(name)
        if entry is None:
            errors.append(f"missing strategy entry: {name}")
            continue
        if not isinstance(entry, Mapping):
            errors.append(f"{name}: entry must be a mapping")
            continue
        enabled = _as_bool(entry.get("enabled", False))
        weight = entry.get("capital_weight", 0.0)
        try:
            weight = float(weight)
        except (TypeError, ValueError):
            errors.append(f"{name}: capital_weight must be numeric")
            weight = 0.0
        if weight < 0:
            errors.append(f"{name}: capital_weight cannot be negative")
        if enabled and weight == 0:
            errors.append(f"{name}: enabled strategy must have positive capital_weight")
        if enabled:
            enabled_weight += weight
            enabled_count += 1
        params = entry.get("params", {})
        if not isinstance(params, Mapping):
            errors.append(f"{name}: params must be a mapping")
            continue
        errors.extend(_validate_strategy_params(name, params))
        errors.extend(_validate_regime_overlay(name, entry.get("regime_overlay")))
    if enabled_count == 0:
        errors.append("at least one strategy must be enabled")
    elif enabled_weight > 1.0 + 1e-4:
        errors.append(f"enabled capital weights must sum to <= 1.0 (currently {enabled_weight:.4f}); remainder is cash")
    return errors


def _normalize_regime_overlay(raw: Any, fallback_enabled: bool = False) -> Dict[str, Any]:
    source = raw if isinstance(raw, Mapping) else {}
    n_states = int(source.get("n_states", REGIME_DEFAULTS["n_states"])) if str(source.get("n_states", "")).lstrip("-").isdigit() else REGIME_DEFAULTS["n_states"]
    n_states = max(2, min(5, n_states))
    raw_mult = source.get("multipliers") if isinstance(source.get("multipliers"), Mapping) else {}
    multipliers = {}
    for i in range(n_states):
        key = f"State {i}"
        try:
            multipliers[key] = float(raw_mult.get(key, 1.0))
        except (TypeError, ValueError):
            multipliers[key] = 1.0
    def _int_field(name: str):
        try:
            return int(source.get(name, REGIME_DEFAULTS[name]))
        except (TypeError, ValueError):
            return int(REGIME_DEFAULTS[name])
    return {
        "enabled": _as_bool(source.get("enabled", fallback_enabled)),
        "method": str(source.get("method", "hmm")).lower(),
        "benchmark": str(source.get("benchmark", "SPY") or "SPY").upper(),
        "n_states": n_states,
        "train_window": _int_field("train_window"),
        "test_window": _int_field("test_window"),
        "smooth_window": _int_field("smooth_window"),
        "sort_by": str(source.get("sort_by", "volatility")).lower(),
        "multipliers": multipliers,
    }


def normalize_live_config(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Return a clean copy with defaults filled for missing params/strategies."""
    source = config.get("strategies", {}) if isinstance(config, Mapping) else {}
    result: Dict[str, Any] = {"version": 1, "strategies": {}}
    defaults = default_live_config()["strategies"]
    for spec in STRATEGY_SPECS:
        entry = source.get(spec.internal) if isinstance(source, Mapping) else None
        if not isinstance(entry, Mapping):
            entry = defaults[spec.internal]
        params = default_params(spec)
        entry_params = entry.get("params", {}) if isinstance(entry, Mapping) else {}
        if spec.structured == "component_weights":
            comp = dict(DEFAULT_COMPONENT_WEIGHTS)
            if isinstance(entry_params, Mapping) and isinstance(entry_params.get("component_weights"), Mapping):
                comp.update({k: v for k, v in entry_params["component_weights"].items() if k in TECHNICAL_NAMES})
            params = {"component_weights": comp}
        else:
            if isinstance(entry_params, Mapping):
                for p in spec.params:
                    if p.name in entry_params:
                        try:
                            params[p.name] = _coerce_param(p, entry_params[p.name])
                        except (TypeError, ValueError):
                            params[p.name] = entry_params[p.name]
        try:
            weight = float(entry.get("capital_weight", spec.default_weight)) if isinstance(entry, Mapping) else spec.default_weight
        except (TypeError, ValueError):
            weight = spec.default_weight
        result["strategies"][spec.internal] = {
            "enabled": _as_bool(entry.get("enabled", True)) if isinstance(entry, Mapping) else True,
            "capital_weight": weight,
            "params": params,
            "regime_overlay": _normalize_regime_overlay(
                entry.get("regime_overlay") if isinstance(entry, Mapping) else None,
            ),
        }
    return result


def normalize_enabled_weights(config: Mapping[str, Any]) -> Dict[str, Any]:
    """Clean the config while preserving absolute weights and implicit cash.

    Enabled strategy weights must sum to at most 1.0. Any remainder is cash and
    is never renormalized into the strategies.
    """
    return normalize_live_config(config)


def load_live_config(path: Optional[Path] = None, *, defaults_if_missing: bool = False) -> Dict[str, Any]:
    """Load and validate the live config.

    Raises FileNotFoundError when missing unless ``defaults_if_missing=True``.
    Raises ValueError when validation fails.
    """
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    if not cfg_path.exists():
        if defaults_if_missing:
            return default_live_config()
        raise FileNotFoundError(f"Live strategy config not found: {cfg_path}")
    raw = yaml.safe_load(cfg_path.read_text()) or {}
    config = normalize_live_config(raw)
    errors = validate_live_config(config)
    if errors:
        raise ValueError("Invalid live strategy config:\n- " + "\n- ".join(errors))
    return config


def save_live_config(config: Mapping[str, Any], path: Optional[Path] = None) -> Path:
    cfg_path = Path(path) if path is not None else CONFIG_PATH
    clean = normalize_live_config(config)
    errors = validate_live_config(clean)
    if errors:
        raise ValueError("Invalid live strategy config:\n- " + "\n- ".join(errors))
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    temp = cfg_path.with_suffix(cfg_path.suffix + ".tmp")
    temp.write_text(yaml.safe_dump(clean, sort_keys=False, default_flow_style=False))
    temp.replace(cfg_path)
    return cfg_path


def resolve_live_config(config: Mapping[str, Any]) -> tuple[List[str], Dict[str, float], Dict[str, Dict[str, Any]]]:
    """Return enabled strategy names, capital weights, and params for all strategies."""
    clean = normalize_live_config(config)
    enabled = [name for name, entry in clean["strategies"].items() if entry["enabled"]]
    capital = {name: float(clean["strategies"][name]["capital_weight"]) for name in enabled}
    params = {name: deepcopy(entry["params"]) for name, entry in clean["strategies"].items()}
    # The composite definition is shared by Composite Alpha and Long-Short.
    composite = params.get("composite", {})
    for name in ("composite", "long_short"):
        params.setdefault(name, {})
        params[name]["component_weights"] = deepcopy(composite.get("component_weights", DEFAULT_COMPONENT_WEIGHTS))
    return enabled, capital, params


def resolve_regime_overlays(config: Mapping[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Return enabled regime overlays keyed by enabled strategy internal name."""
    clean = normalize_live_config(config)
    overlays: Dict[str, Dict[str, Any]] = {}
    for name, entry in clean["strategies"].items():
        if not entry.get("enabled"):
            continue
        overlay = entry.get("regime_overlay") or {}
        if _as_bool(overlay.get("enabled", False)):
            overlays[name] = deepcopy(overlay)
    return overlays


def param_summary(name: str, params: Mapping[str, Any]) -> str:
    spec = SPEC_BY_NAME[name]
    if spec.structured == "component_weights":
        cw = params.get("component_weights", {})
        return "weights: " + ", ".join(f"{k}={float(v):g}" for k, v in cw.items())
    parts = []
    for p in spec.params:
        value = params.get(p.name, p.default)
        if isinstance(value, bool):
            value = "on" if value else "off"
        parts.append(f"{p.name}={value}")
    return ", ".join(parts)
