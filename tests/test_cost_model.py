"""CostModel is the single home for friction math (order + vectorized)."""
import numpy as np
import pandas as pd
import pytest

from quant_research.execution.costs import CostModel


def test_from_cost_pct_round_trip_rate():
    cm = CostModel.from_cost_pct(0.001)
    assert cm.commission_rate == pytest.approx(0.001)
    assert cm.net_returns(pd.Series([0.0]), pd.Series([1.0])).iloc[0] == pytest.approx(-0.001)
    assert cm.return_cost(pd.Series([0.0, 0.5])).tolist() == [0.0, pytest.approx(0.0005)]


def test_round_trip_return_matches_legacy_formulas():
    cm = CostModel.from_cost_pct(0.001)
    assert cm.round_trip_return(100.0, 110.0, 1, 0.001) == pytest.approx(
        (110.0 * (1 - 0.001)) / (100.0 * (1 + 0.001)) - 1)
    assert cm.round_trip_return(110.0, 100.0, -1, 0.001) == pytest.approx(
        (110.0 * (1 - 0.001)) / (100.0 * (1 + 0.001)) - 1)
    # Separate entry/exit costs (market impact can differ per trade).
    assert cm.round_trip_return(100.0, 110.0, 1, 0.001, 0.002) == pytest.approx(
        (110.0 * (1 - 0.002)) / (100.0 * (1 + 0.001)) - 1)


def test_trade_cost_rate_includes_impact_and_cap():
    dates = pd.date_range("2024-01-01", periods=30, freq="B")
    data = pd.DataFrame({
        "ADV_dollar": 1_000_000.0,
        "Dollar_Volume": 1_000_000.0,
    }, index=dates)
    cm = CostModel.from_cost_pct(0.001, impact_coef=0.1)

    assert cm.trade_cost_rate(data, dates[0], 1_000.0) == pytest.approx(0.001)
    # participation = 0.1 -> impact = 0.1 * sqrt(0.1) = 0.031622...
    assert cm.trade_cost_rate(data, dates[0], 100_000.0,
                              use_market_impact=True) == pytest.approx(
        0.001 + 0.1 * np.sqrt(0.1))
    # Participation capped at 0.20 -> impact = 0.1*sqrt(0.2) = 0.04472...
    assert cm.trade_cost_rate(data, dates[0], 10_000_000.0,
                              use_market_impact=True) == pytest.approx(
        0.001 + 0.1 * np.sqrt(0.2))
    # No ADV column -> base cost.
    assert cm.trade_cost_rate(pd.DataFrame({"Close": [1.0]}, index=dates[:1]),
                              dates[0], 100_000.0,
                              use_market_impact=True) == pytest.approx(0.001)


def test_trade_cost_rate_impact_floor_and_missing_date():
    dates = pd.date_range("2024-01-01", periods=5, freq="B")
    data = pd.DataFrame({"ADV_dollar": 1_000_000.0}, index=dates)
    # Tiny trade: commission + small impact remain additive.
    cm = CostModel.from_cost_pct(0.002, impact_coef=0.1)
    assert cm.trade_cost_rate(data, dates[0], 1.0,
                              use_market_impact=True) == pytest.approx(0.0021)
    # Missing date -> base cost.
    assert cm.trade_cost_rate(data, pd.Timestamp("2030-01-01"), 100_000.0,
                              use_market_impact=True) == pytest.approx(0.002)
