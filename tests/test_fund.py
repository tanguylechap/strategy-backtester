"""Tests for the multi-strategy fund layer — single-run semantics, equity
rescaling, portfolio-level rebalancing, failed-book handling and market-impact
warnings."""

import logging
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from quant_research.fund import MultiStrategyFund
from quant_research.fund.book import StrategyBook
from quant_research.strategies.engine import BaseStrategy
from quant_research.risk import book_risk as book_risk_module


class _CountingStrategy(BaseStrategy):
    """Deterministic strategy that logs every instance that ran."""
    instances_called = []

    def run(self, data, capital, **params):
        _CountingStrategy.instances_called.append(self)
        daily = params.get('daily_return', 0.001)
        if isinstance(data, pd.DataFrame):
            index = data.index
        else:
            index = pd.date_range('2025-01-01', periods=20, freq='B')
        returns = pd.Series(daily, index=index, dtype=float)
        return {
            'returns': returns,
            'equity_curve': capital * (1 + returns).cumprod(),
        }


class _RaisingStrategy(BaseStrategy):
    """Strategy whose run always raises."""

    def run(self, data, capital, **params):
        raise RuntimeError('intentional strategy failure')


def _make_fund(initial_capital=1_000_000, book_b_strategy=None):
    fund = MultiStrategyFund(initial_capital=initial_capital)
    book_a = StrategyBook('book_a')
    book_a.add_strategy('strat_1', _CountingStrategy, weight=0.5,
                        params={'daily_return': 0.002})
    book_a.add_strategy('strat_2', _CountingStrategy, weight=0.5,
                        params={'daily_return': -0.001})
    fund.add_book('book_a', book_a)
    book_b = StrategyBook('book_b')
    book_b.add_strategy('strat_1', book_b_strategy or _CountingStrategy, weight=0.5,
                        params={'daily_return': 0.001})
    book_b.add_strategy('strat_2', _CountingStrategy, weight=0.5,
                        params={'daily_return': 0.003})
    fund.add_book('book_b', book_b)
    return fund


def _synthetic_data():
    dates_a = pd.date_range('2025-01-01', periods=20, freq='B')
    dates_b = pd.date_range('2025-01-02', periods=20, freq='B')
    return {
        'book_a': {'AA': pd.DataFrame({'Close': 100.0, 'Returns': 0.0}, index=dates_a)},
        'book_b': {'BB': pd.DataFrame({'Close': 100.0, 'Returns': 0.0}, index=dates_b)},
    }


@pytest.fixture(autouse=True)
def _reset_counting_strategy():
    _CountingStrategy.instances_called = []
    yield
    _CountingStrategy.instances_called = []


def test_books_execute_once():
    fund = _make_fund()
    data = _synthetic_data()

    result = fund.run(data)

    assert len(_CountingStrategy.instances_called) == 4
    assert set(Counter(_CountingStrategy.instances_called).values()) == {1}
    assert set(result.book_results) == {'book_a', 'book_b'}
    for book_result in result.book_results.values():
        assert len(book_result.strategy_results) == 2


def test_book_equity_scaled_to_allocated_capital():
    fund = _make_fund()
    data = _synthetic_data()

    result = fund.run(data)

    for name, book_result in result.book_results.items():
        weight = result.allocation.weights[name]
        expected = 1_000_000 * weight * (1 + book_result.book_returns).prod()
        assert np.isclose(book_result.book_equity.iloc[-1], expected)


def test_fund_equity_matches_nav():
    fund = _make_fund()
    data = _synthetic_data()

    result = fund.run(data)

    assert np.isclose(result.fund_equity.iloc[-1], 1_000_000 * result.nav_result.final_nav)


def test_rebalance_signal_is_portfolio_level(monkeypatch):
    fund = _make_fund()
    data = _synthetic_data()
    real = fund._rebalancer.should_rebalance
    calls = []

    def spy(current_weights, target_weights, current_date=None):
        calls.append((current_weights, target_weights, current_date))
        return real(current_weights, target_weights, current_date)

    monkeypatch.setattr(fund._rebalancer, 'should_rebalance', spy)

    result = fund.run(data)

    assert len(calls) == 1
    assert len(calls[0][0]) == 2
    assert len(calls[0][1]) == 2
    assert len(result.rebalance_signals) == 2
    signals = list(result.rebalance_signals.values())
    assert all(s is signals[0] for s in signals)
    assert set(signals[0].deviations) == {'book_a', 'book_b'}


def test_rebalance_calendar_with_current_date():
    fund = _make_fund()
    data = _synthetic_data()
    current_date = datetime(2026, 1, 15)

    result = fund.run(data, current_date=current_date)

    assert result.rebalance_signals['book_a'].should_rebalance is True
    assert fund._rebalancer._last_rebalance_date == current_date


def test_failed_book_handled(monkeypatch):
    fund = _make_fund(book_b_strategy=_RaisingStrategy)
    data = _synthetic_data()
    orig_aggregate = book_risk_module.BookRiskAggregator.aggregate

    def _aggregate(self, book_name, strategy_returns, strategy_weights):
        # book.run swallows per-strategy exceptions, so fail the book at
        # aggregation to exercise fund-level failed-book handling.
        if book_name == 'book_b':
            raise RuntimeError('intentional book failure')
        return orig_aggregate(self, book_name, strategy_returns, strategy_weights)

    monkeypatch.setattr(book_risk_module.BookRiskAggregator, 'aggregate', _aggregate)

    result = fund.run(data)

    assert 'book_b' in result.failed_books
    assert result.failed_books['book_b'] == 'intentional book failure'
    assert result.allocation.weights.get('book_b', 0.0) == 0.0
    assert 'book_a' in result.book_results
    assert result.nav_result.final_nav > 1.0


def test_fund_returns_match_weighted_alignment():
    fund = _make_fund()
    data = _synthetic_data()

    result = fund.run(data)

    book_returns = {name: res.book_returns for name, res in result.book_results.items()}
    aligned = pd.concat(book_returns, axis=1).fillna(0)
    weight_series = pd.Series(result.allocation.weights).reindex(aligned.columns, fill_value=0)
    expected = (aligned * weight_series).sum(axis=1)
    assert np.allclose(result.fund_returns, expected)


def test_market_impact_warning(caplog):
    fund = _make_fund()
    data = _synthetic_data()

    with caplog.at_level(logging.WARNING, logger='quant_research.fund.fund'):
        fund.run(data, use_market_impact=True)

    assert any('reference capital' in record.message for record in caplog.records)
