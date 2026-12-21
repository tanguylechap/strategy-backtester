"""Intraday target weights for the eight equity strategies.

Signals use the same formulas as the existing research strategies, expressed
on 1-minute bars. Each strategy is scaled to gross 1.0 per side (long leg +1,
short leg -1) and strategies receive equal capital unless explicit capital
weights are supplied.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from .. import config as config_module
from ..strategies.engine import StrategyEngine
from ..strategies.registry import StrategyType

DEFAULT_STRATEGIES: tuple[str, ...] = (
    "buy_hold",
    "ma_crossover",
    "rsi_strategy",
    "mean_reversion",
    "momentum",
    "macd_crossover",
    "composite",
    "long_short",
)
DROP_STRATEGIES = {"polymarket_arb", "polymarket_meanrev"}
TECHNICAL_STRATEGIES = (
    "ma_crossover",
    "rsi_strategy",
    "mean_reversion",
    "momentum",
    "macd_crossover",
)


@dataclass
class TargetPortfolio:
    weights: Dict[str, float] = field(default_factory=dict)
    strategy_weights: Dict[str, Dict[str, float]] = field(default_factory=dict)
    failures: Dict[str, str] = field(default_factory=dict)


def normalize_strategy(name: str) -> str:
    try:
        strategy = StrategyType.from_internal(name.strip().lower())
    except ValueError:
        strategy = StrategyType.from_display(name.strip())
    if strategy.internal in DROP_STRATEGIES:
        raise ValueError(f"{strategy.internal!r} is not an equity strategy")
    return strategy.internal


def _merged_params(strategy: str, overrides: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    defaults = config_module.load_defaults().get("strategy", {}) or {}
    strat = config_module.load_strategy_config(strategy).get("params", {}) or {}
    return {**defaults, **strat, **dict(overrides or {})}


def bars_to_wide(bars: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return close and bar-to-bar return matrices indexed by timestamp."""
    if bars is None or bars.empty:
        empty = pd.DataFrame()
        return empty, empty
    close = bars.pivot(index="timestamp", columns="symbol", values="close").sort_index()
    returns = close.pct_change()
    return close, returns


def _latest(signals: pd.DataFrame) -> pd.Series:
    if signals is None or signals.empty:
        return pd.Series(dtype=float)
    return signals.ffill().iloc[-1].dropna()


def _signals_ma(close: pd.DataFrame, returns: pd.DataFrame, params: dict, allow_short: bool) -> pd.DataFrame:
    short_ma = int(params.get("short_ma", 20))
    long_ma = int(params.get("long_ma", 50))
    if short_ma >= long_ma:
        raise ValueError(f"MA Crossover requires short_ma < long_ma ({short_ma}, {long_ma})")
    short = close.rolling(short_ma, min_periods=short_ma).mean()
    long = close.rolling(long_ma, min_periods=long_ma).mean()
    signal = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    signal = signal.mask(short > long, 1.0)
    if allow_short:
        signal = signal.mask(short < long, -1.0)
    return signal.where(short.notna() & long.notna())


def _signals_rsi(close: pd.DataFrame, returns: pd.DataFrame, params: dict, allow_short: bool) -> pd.DataFrame:
    period = int(params.get("rsi_period", 14))
    oversold = float(params.get("oversold", 30))
    overbought = float(params.get("overbought", 70))
    if oversold >= overbought:
        oversold, overbought = overbought, oversold
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = (100.0 - 100.0 / (1.0 + rs)).fillna(50.0)
    signal = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    signal = signal.mask(rsi < oversold, 1.0)
    if allow_short:
        signal = signal.mask(rsi > overbought, -1.0)
    return signal


def _signals_mean_reversion(close: pd.DataFrame, returns: pd.DataFrame, params: dict, allow_short: bool) -> pd.DataFrame:
    period = int(params.get("bb_period", 20))
    std_mult = float(params.get("bb_std", 2.0))
    lower_thresh = float(params.get("bb_lower_thresh", 0.2))
    upper_thresh = float(params.get("bb_upper_thresh", 0.8))
    middle = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std()
    upper = middle + std * std_mult
    lower = middle - std * std_mult
    width = (upper - lower).replace(0, np.nan)
    pos = ((close - lower) / width).fillna(0.5)
    signal = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    signal = signal.mask(pos < lower_thresh, 1.0)
    if allow_short:
        signal = signal.mask(pos > upper_thresh, -1.0)
    return signal.where(middle.notna())


def _signals_momentum(close: pd.DataFrame, returns: pd.DataFrame, params: dict, allow_short: bool) -> pd.DataFrame:
    lookback = int(params.get("lookback", 20))
    threshold = float(params.get("threshold", 0.05))
    if threshold <= 0:
        threshold = 0.05
    raw = close.pct_change(periods=lookback)
    roll_vol = (
        returns.rolling(lookback, min_periods=5).std().replace(0, np.nan).ffill().fillna(0.01)
    )
    momentum = raw / (roll_vol * np.sqrt(lookback))
    signal = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    signal = signal.mask(momentum > threshold, 1.0)
    if allow_short:
        signal = signal.mask(momentum < -threshold, -1.0)
    return signal.where(raw.notna())


def _signals_macd(close: pd.DataFrame, returns: pd.DataFrame, params: dict, allow_short: bool) -> pd.DataFrame:
    fast = int(params.get("macd_fast", 12))
    slow = int(params.get("macd_slow", 26))
    signal_span = int(params.get("macd_signal", 9))
    ema_fast = close.ewm(span=fast, adjust=False).mean()
    ema_slow = close.ewm(span=slow, adjust=False).mean()
    macd = ema_fast - ema_slow
    macd_signal = macd.ewm(span=signal_span, adjust=False).mean()
    above = (macd > macd_signal).astype(float)
    prev = above.shift(1)
    cross_up = (above == 1) & (prev == 0)
    cross_down = (above == 0) & (prev == 1)
    raw = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    raw = raw.mask(cross_up, 1.0)
    raw = raw.mask(cross_down, -1.0 if allow_short else 0.0)
    return raw.ffill().fillna(0.0)


def _technical_signal_frame(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    strategy: str,
    params: dict,
    allow_short: bool,
) -> pd.DataFrame:
    if strategy == "buy_hold":
        return pd.DataFrame(1.0, index=close.index, columns=close.columns)
    if strategy == "ma_crossover":
        return _signals_ma(close, returns, params, allow_short)
    if strategy == "rsi_strategy":
        return _signals_rsi(close, returns, params, allow_short)
    if strategy == "mean_reversion":
        return _signals_mean_reversion(close, returns, params, allow_short)
    if strategy == "momentum":
        return _signals_momentum(close, returns, params, allow_short)
    if strategy == "macd_crossover":
        return _signals_macd(close, returns, params, allow_short)
    if strategy == "composite":
        component_weights = params.get("component_weights") or {}
        component_params = params.get("component_params") or {}
        weighted: list[tuple[float, pd.DataFrame]] = []
        for name in TECHNICAL_STRATEGIES:
            weight = float(component_weights.get(name, 1.0))
            if weight == 0:
                continue
            merged = _merged_params(name, component_params.get(name))
            component_short = bool(merged.get("allow_short", allow_short)) and allow_short
            frame = _technical_signal_frame(close, returns, name, merged, component_short)
            weighted.append((weight, frame))
        if not weighted:
            raise ValueError("Composite Alpha requires at least one non-zero component weight")
        total_weight = sum(abs(weight) for weight, _ in weighted)
        combined = sum(weight * frame for weight, frame in weighted) / total_weight
        return combined.clip(-1.0, 1.0).reindex(close.index)
    raise ValueError(f"Unsupported signal strategy: {strategy}")


def _leg_weights(signals: pd.Series, allow_short: bool) -> Dict[str, float]:
    clean = pd.to_numeric(signals, errors="coerce").dropna()
    clean = clean[clean != 0.0]
    if not allow_short:
        clean = clean[clean > 0]
    if clean.empty:
        return {}
    weights: Dict[str, float] = {}
    long_leg = clean[clean > 0]
    short_leg = clean[clean < 0]
    if not long_leg.empty:
        weights.update((long_leg / long_leg.sum()).to_dict())
    if not short_leg.empty:
        weights.update((short_leg / short_leg.abs().sum()).to_dict())
    return weights


def _long_short_weights(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    composite: pd.DataFrame,
    params: dict,
    allow_short: bool,
) -> Dict[str, float]:
    data_dict: Dict[str, pd.DataFrame] = {}
    for symbol in composite.columns:
        comp = composite[symbol]
        if not comp.notna().any():
            continue
        frame = pd.DataFrame(
            {
                "Returns": returns[symbol],
                "composite_signal": comp,
                "Adj Close": close[symbol],
            }
        )
        frame = frame.dropna(subset=["composite_signal"])
        if not frame.empty:
            data_dict[symbol] = frame
    if len(data_dict) < 2:
        return {}
    result = StrategyEngine.run_strategy("long_short", data_dict, 1.0, **params)
    if not result:
        raise ValueError("Long-Short Portfolio strategy returned no result")
    signals = result.get("signals")
    if not isinstance(signals, pd.DataFrame) or signals.empty:
        raise ValueError("Long-Short Portfolio produced no weights")
    last = signals.ffill().iloc[-1].dropna()
    if not allow_short:
        last = last[last > 0]
    return {str(k): float(v) for k, v in last.items() if float(v) != 0.0}


def compute_signals(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    strategy: str,
    params: Optional[Mapping[str, Any]] = None,
    *,
    allow_short: bool = True,
) -> pd.DataFrame:
    """Compute the full signal history (timestamps x symbols) for one strategy."""
    internal = normalize_strategy(strategy)
    if internal == "long_short":
        raise ValueError("Long-Short Portfolio produces weights, not a per-symbol signal frame")
    merged = _merged_params(internal, params)
    short_ok = bool(merged.get("allow_short", allow_short)) and allow_short
    return _technical_signal_frame(close, returns, internal, merged, short_ok)


def compute_strategy_weights(
    close: pd.DataFrame,
    returns: pd.DataFrame,
    strategy: str,
    params: Optional[Mapping[str, Any]] = None,
    *,
    allow_short: bool = True,
) -> Dict[str, float]:
    """Latest target weights for one strategy, scaled to +1 long / -1 short."""
    internal = normalize_strategy(strategy)
    merged = _merged_params(internal, params)
    short_ok = bool(merged.get("allow_short", allow_short)) and allow_short
    if internal == "long_short":
        # Live 1-minute bars use the strategy's per-bar weights rather than
        # the daily-calendar weekly resample (which labels weeks after the
        # bars and would zero the current intraday row). A wide panel also
        # has per-name weights below the daily-era 0.01 min-change default.
        if params is None or "rebalance_freq" not in params:
            merged["rebalance_freq"] = "D"
        if params is None or "min_weight_change" not in params:
            merged["min_weight_change"] = 0.0
        composite_params = {
            "component_weights": merged.get("component_weights", {}),
            "component_params": merged.get("component_params", {}),
        }
        composite = _technical_signal_frame(close, returns, "composite", composite_params, short_ok)
        return _long_short_weights(close, returns, composite, merged, short_ok)
    signals = _technical_signal_frame(close, returns, internal, merged, short_ok)
    return _leg_weights(_latest(signals), short_ok)


def build_target_portfolio(
    bars: pd.DataFrame,
    strategies: Optional[Iterable[str]] = None,
    *,
    strategy_capital: Optional[Mapping[str, float]] = None,
    params_by_strategy: Optional[Mapping[str, Mapping[str, Any]]] = None,
    allow_short: bool = True,
    normalize_weights: bool = True,
    strategy_scale: Optional[Mapping[str, float]] = None,
) -> TargetPortfolio:
    """Combine selected strategies into one net target-weight portfolio."""
    names = [normalize_strategy(name) for name in (strategies or DEFAULT_STRATEGIES)]
    if not names:
        return TargetPortfolio()
    close, returns = bars_to_wide(bars)
    if close.empty:
        return TargetPortfolio(failures={name: "no bars" for name in names})

    if strategy_capital is None:
        raw_caps = {name: 1.0 for name in names}
    else:
        raw_caps = {name: float(strategy_capital.get(name, 0.0)) for name in names}
    cap_total = sum(abs(v) for v in raw_caps.values())
    if cap_total == 0:
        raise ValueError("strategy_capital sums to zero")
    if normalize_weights:
        caps = {name: raw_caps[name] / cap_total for name in names}
    else:
        if cap_total > 1.0 + 1e-6:
            raise ValueError(
                f"strategy_capital must sum to <= 1.0 when cash is preserved (got {cap_total:.6f})"
            )
        caps = raw_caps

    portfolio = TargetPortfolio()
    combined: Dict[str, float] = {}
    for name in names:
        try:
            strategy_params = dict((params_by_strategy or {}).get(name) or {})
            if name in ("composite", "long_short"):
                composite_cfg = (params_by_strategy or {}).get("composite") or {}
                strategy_params.setdefault(
                    "component_weights",
                    composite_cfg.get("component_weights", {}),
                )
                strategy_params["component_params"] = {
                    component: dict((params_by_strategy or {}).get(component) or {})
                    for component in TECHNICAL_STRATEGIES
                }
            weights = compute_strategy_weights(
                close,
                returns,
                name,
                strategy_params,
                allow_short=allow_short,
            )
        except Exception as exc:
            portfolio.failures[name] = str(exc)
            continue
        portfolio.strategy_weights[name] = weights
        scale = float((strategy_scale or {}).get(name, 1.0))
        for symbol, weight in weights.items():
            combined[symbol] = combined.get(symbol, 0.0) + caps[name] * scale * weight

    portfolio.weights = {s: w for s, w in combined.items() if w != 0.0}
    return portfolio
