"""Phase 4: UnifiedPortfolio via constructor — bit-identical reporting."""
import numpy as np
import pandas as pd

from quant_research.backtesting.unified_portfolio import UnifiedPortfolio


def _ohlcv(n=120, seed=21):
    dates = pd.date_range("2024-01-01", periods=n, freq="B")
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, n)))
    rets = pd.Series(close, index=dates).pct_change().fillna(0)
    return pd.DataFrame({"Open": close, "High": close * 1.01,
                         "Low": close * 0.99, "Close": close,
                         "Adj Close": close,
                         "Volume": 1_000_000, "Returns": rets.values},
                        index=dates)


def _inputs():
    return [
        {"name": "Buy & Hold", "data": _ohlcv(seed=21), "params": {}},
        {"name": "Buy & Hold", "data": _ohlcv(seed=22), "params": {}},
    ]


def _unique_inputs():
    # Distinct display names keep both legs in strategy_results.
    a, b = _inputs()
    a["name"] = "Buy & Hold"
    b["name"] = "Moving Average Crossover"
    return [a, b]


def test_weights_match_legacy_risk_parity():
    up = UnifiedPortfolio(config={"portfolio_vol_target": 0.15})
    result = up.run(_unique_inputs(), capital=1_000_000)
    assert result.pre_trade is not None
    pivot = UnifiedPortfolio._build_pivot(result.strategy_results)
    expected = up.risk_model.risk_parity_weights(pivot)
    assert list(result.risk_parity_weights.index) == list(expected.index)
    assert np.allclose(result.risk_parity_weights.values, expected.values)


def test_gate_results_match_properly_indexed_check():
    # NOTE: the legacy call passed a 1-row weights frame whose RangeIndex
    # misaligns with the pivot's DatetimeIndex, so reindex+ffill produced an
    # all-zero stream and the gates silently checked zeros (VaR value 0.0).
    # The constructor indexes weights by date and evaluates the real stream.
    up = UnifiedPortfolio(config={"portfolio_vol_target": 0.15})
    result = up.run(_unique_inputs(), capital=1_000_000)
    pivot = UnifiedPortfolio._build_pivot(result.strategy_results)
    w = result.risk_parity_weights
    weights_df = pd.DataFrame(
        {name: pd.Series(w[name], index=result.portfolio_returns.index)
         for name in w.index})
    expected = up.risk_model.check_risk(
        result.portfolio_returns, weights=weights_df, returns_pivot=pivot)
    assert [g.gate for g in result.risk_gate_results] == [g.gate for g in expected]
    for got, want in zip(result.risk_gate_results, expected):
        assert got.passed == want.passed
        assert got.value == want.value
        assert got.threshold == want.threshold
    # And the real stream is actually evaluated (not the legacy zeros).
    var_got = next(g for g in result.risk_gate_results if g.gate == "VaR")
    assert var_got.value != 0.0


def test_metrics_keys_unchanged():
    up = UnifiedPortfolio()
    result = up.run(_unique_inputs(), capital=1_000_000)
    for key in ("sharpe_ratio", "cagr", "max_drawdown", "annual_volatility",
                "calmar_ratio", "win_rate"):
        assert key in result.portfolio_metrics
    assert len(result.risk_budgets) == 2
    assert abs(sum(b.risk_pct for b in result.risk_budgets) - 1.0) < 1e-6
