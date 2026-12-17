"""Honesty tests for PolymarketValidator: no vacuous passes, reproducible seeds.

These tests use monkeypatched/fake results only — no real duckdb data or
network access is required.
"""
import numpy as np
import pandas as pd
import pytest

from quant_research.validation.polymarket_validator import (
    PolymarketValidator,
    _market_seed,
)
from quant_research.validation.regime import RegimeResult
from quant_research.backtesting.polymarket_backtest import PolymarketBacktestResult


def _make_backtest_result(market_results=None, n_days=30):
    idx = pd.date_range('2024-01-01', periods=n_days, freq='D')
    port_rets = pd.Series(np.zeros(n_days), index=idx)
    return PolymarketBacktestResult(
        strategy='polymarket_meanrev',
        n_markets=len(market_results or {}),
        market_results=market_results or {},
        portfolio_returns=port_rets,
        portfolio_equity=1000 * (1 + port_rets).cumprod(),
    )


def _market_result(index, price=None, n_days=30):
    if price is None:
        rng = np.random.default_rng(0)
        price = pd.Series(1 + np.cumsum(rng.standard_normal(n_days) * 0.01),
                          index=index)
    signals = pd.DataFrame({'Signal': np.zeros(len(index)), 'Mid': price},
                           index=index)
    returns = pd.Series(np.zeros(len(index)), index=index)
    return {
        'signals': signals,
        'returns': returns,
        'equity_curve': pd.Series(1000.0, index=index),
        'trades': pd.DataFrame(),
    }


def test_missing_spot_data_is_not_a_pass():
    validator = PolymarketValidator()
    bt = _make_backtest_result()

    res = validator._validate_regimes(bt.portfolio_returns, None, bt)
    assert res['pass'] is False
    assert 'not_tested' in res['note']

    res = validator._validate_regimes(bt.portfolio_returns,
                                      pd.Series(dtype=float), bt)
    assert res['pass'] is False
    assert 'not_tested' in res['note']

    full = validator.validate('polymarket_meanrev', bt)
    assert full.overall_pass is False


def test_empty_regime_metrics_downgraded_to_not_tested(monkeypatch):
    validator = PolymarketValidator()
    spot = pd.Series(0.001, index=pd.date_range('2024-01-01', periods=200, freq='D'))
    bt = _make_backtest_result({'m1': _market_result(spot.index[:30])})

    fake_vacuous = RegimeResult(regime_metrics={}, overall_passes=True,
                                regime_distribution={})
    monkeypatch.setattr(validator._regime_analyzer, 'analyze',
                        lambda **kw: fake_vacuous)
    res = validator._validate_regimes(bt.portfolio_returns, spot, bt)
    assert res['pass'] is False
    assert 'not_tested' in res['note']

    fake_zero_count = RegimeResult(
        regime_metrics={'Bull': {'mean_sharpe': 2.0, 'count': 0}},
        overall_passes=True,
        regime_distribution={'Bull': 0},
    )
    monkeypatch.setattr(validator._regime_analyzer, 'analyze',
                        lambda **kw: fake_zero_count)
    res = validator._validate_regimes(bt.portfolio_returns, spot, bt)
    assert res['pass'] is False
    assert 'not_tested' in res['note']


def test_market_seed_is_stable_across_instantiations():
    v1, v2 = PolymarketValidator(), PolymarketValidator()
    s1 = _market_seed('0xabc123')
    s2 = _market_seed('0xabc123')
    assert s1 == s2
    assert 0 <= s1 < 2 ** 31
    assert v1.spot_symbols == v2.spot_symbols

    r1 = np.random.default_rng(_market_seed('0xabc123'))
    r2 = np.random.default_rng(_market_seed('0xabc123'))
    assert np.array_equal(r1.standard_normal(5), r2.standard_normal(5))

    assert _market_seed('0xabc123') != _market_seed('0xdef456')


def test_stress_all_markets_without_trades_is_not_a_pass(monkeypatch):
    validator = PolymarketValidator()

    class FakeStrat:
        def run(self, data, capital, **kw):
            return {'returns': pd.Series(np.zeros(len(data)), index=data.index),
                    'trades': pd.DataFrame()}

    monkeypatch.setattr(validator, '_get_strategy', lambda name: FakeStrat())

    idx = pd.date_range('2024-01-01', periods=60, freq='D')
    bt = _make_backtest_result({'m1': _market_result(idx, n_days=60)})
    res = validator._stress_test(bt.portfolio_returns, bt, n_sims=10)
    assert res['pass'] is False
    assert 'not_tested' in res['note']
    assert res['n_simulations'] == 0


def test_stress_without_markets_is_not_a_pass():
    validator = PolymarketValidator()
    bt = _make_backtest_result()
    res = validator._stress_test(bt.portfolio_returns, bt, n_sims=10)
    assert res['pass'] is False
    assert 'not_tested' in res['note']
