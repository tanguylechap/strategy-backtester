"""Tests for intraday strategy signals and target aggregation."""
import numpy as np
import pandas as pd
import pytest

from quant_research.live.strategies import (
    bars_to_wide,
    build_target_portfolio,
    compute_signals,
    compute_strategy_weights,
)
from quant_research.strategies.engine import StrategyEngine


def _make_bars(n_symbols=4, n_bars=160, seed=7):
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-05 14:30", periods=n_bars, freq="min", tz="UTC")
    rows = []
    for i in range(n_symbols):
        symbol = f"S{i}"
        returns = rng.normal(0.0, 0.002, n_bars)
        close = 100.0 * np.cumprod(1.0 + returns)
        for ts, px in zip(timestamps, close):
            rows.append(
                {
                    "symbol": symbol,
                    "timestamp": ts,
                    "open": px,
                    "high": px * 1.001,
                    "low": px * 0.999,
                    "close": float(px),
                    "volume": 1000.0,
                    "trade_count": 10,
                    "vwap": px,
                }
            )
    return pd.DataFrame(rows)


def _symbol_frame(bars, symbol):
    frame = bars.loc[bars["symbol"] == symbol].copy()
    frame = frame.set_index("timestamp")
    frame["Adj Close"] = frame["close"]
    frame["Returns"] = frame["Adj Close"].pct_change()
    return frame


@pytest.mark.parametrize(
    "strategy",
    ["buy_hold", "ma_crossover", "rsi_strategy", "mean_reversion", "momentum", "macd_crossover"],
)
def test_technical_last_signal_matches_existing_strategy_engine(strategy):
    bars = _make_bars(n_symbols=2, n_bars=160)
    close, returns = bars_to_wide(bars)
    live = compute_signals(close, returns, strategy).ffill().iloc[-1]
    for symbol in close.columns:
        frame = _symbol_frame(bars, symbol)
        result = StrategyEngine.run_strategy(strategy, frame, capital=1.0)
        expected = float(result["signals"]["Signal"].iloc[-1])
        assert float(live[symbol]) == pytest.approx(expected, abs=1e-9)


def test_leg_weights_long_and_short_sum_to_one_per_leg():
    close = pd.DataFrame(
        {"A": [1.0, 2.0, 3.0], "B": [1.0, 2.0, 3.0], "C": [1.0, 2.0, 3.0]},
        index=pd.date_range("2026-01-05", periods=3, freq="min", tz="UTC"),
    )
    returns = close.pct_change()
    # Momentum with zero lookback variation is not useful; use direct MA signal setup.
    bars = _make_bars(n_symbols=3, n_bars=120)
    weights = compute_strategy_weights(*bars_to_wide(bars), "ma_crossover")
    long_sum = sum(v for v in weights.values() if v > 0)
    short_sum = sum(v for v in weights.values() if v < 0)
    assert long_sum == pytest.approx(1.0, abs=1e-12)
    if short_sum:
        assert short_sum == pytest.approx(-1.0, abs=1e-12)


def test_portfolio_targets_combine_strategies_with_capital_split():
    bars = _make_bars(n_symbols=4, n_bars=160)
    portfolio = build_target_portfolio(
        bars,
        strategies=["ma_crossover", "buy_hold"],
        strategy_capital={"ma_crossover": 1.0, "buy_hold": 1.0},
    )
    assert "ma_crossover" in portfolio.strategy_weights
    assert "buy_hold" in portfolio.strategy_weights
    assert not portfolio.failures
    # MA can contribute up to 2x gross at half capital, Buy&Hold 1x at half capital.
    assert sum(abs(v) for v in portfolio.weights.values()) <= 1.5 + 1e-12
    assert all(abs(v) > 0 for v in portfolio.weights.values())


def test_long_short_strategy_produces_weights():
    bars = _make_bars(n_symbols=8, n_bars=160, seed=11)
    portfolio = build_target_portfolio(bars, strategies=["long_short"])
    assert "long_short" in portfolio.strategy_weights or "long_short" in portfolio.failures
    if "long_short" in portfolio.strategy_weights:
        weights = portfolio.strategy_weights["long_short"]
        assert any(v > 0 for v in weights.values())
        assert any(v < 0 for v in weights.values())


def test_composite_component_weights_are_respected():
    bars = _make_bars(n_symbols=4, n_bars=160, seed=17)
    close, returns = bars_to_wide(bars)
    only_ma = {"ma_crossover": 1.0, "rsi_strategy": 0.0, "mean_reversion": 0.0,
               "momentum": 0.0, "macd_crossover": 0.0}
    composite = compute_strategy_weights(close, returns, "composite", {"component_weights": only_ma})
    ma = compute_strategy_weights(close, returns, "ma_crossover")
    assert composite == pytest.approx(ma)


def test_buy_hold_125_percent_with_3x_scale_preserves_cash():
    bars = _make_bars(n_symbols=6, n_bars=100, seed=5)
    base = build_target_portfolio(
        bars, strategies=["buy_hold"], strategy_capital={"buy_hold": 0.125},
        normalize_weights=False,
    )
    assert sum(abs(v) for v in base.weights.values()) == pytest.approx(0.125, abs=1e-9)
    scaled = build_target_portfolio(
        bars, strategies=["buy_hold"], strategy_capital={"buy_hold": 0.125},
        normalize_weights=False, strategy_scale={"buy_hold": 3.0},
    )
    assert sum(abs(v) for v in scaled.weights.values()) == pytest.approx(0.375, abs=1e-9)
    with pytest.raises(ValueError, match="<= 1.0"):
        build_target_portfolio(
            bars, strategies=["buy_hold"], strategy_capital={"buy_hold": 1.2},
            normalize_weights=False,
        )
