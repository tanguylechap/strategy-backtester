"""Tests for risk monitors — FundRiskManager, BookRiskAggregator, StrategyRiskMonitor."""

import pytest
import numpy as np
import pandas as pd

import quant_research.risk.fund_risk as fund_risk_module
import quant_research.risk.book_risk as book_risk_module
import quant_research.risk.strategy_risk as strategy_risk_module

from quant_research.risk.fund_risk import FundRiskManager, FundRisk
from quant_research.risk.book_risk import BookRiskAggregator
from quant_research.risk.strategy_risk import StrategyRiskMonitor
from quant_research.risk.limits import FundLimits, BookLimits, StrategyLimits


def _returns(n=60, mean=0.0005, std=0.005, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(rng.normal(mean, std, n), index=dates)


def _book(n=60, seed=42):
    return {"a": _returns(n, seed=seed), "b": _returns(n, seed=seed + 1)}


class TestFundRiskManager:
    def test_long_short_gross_net_breakdown(self):
        manager = FundRiskManager()
        result = manager.check(_book(), {"a": 1.2, "b": -0.3})
        assert result.long_exposure == pytest.approx(1.2)
        assert result.short_exposure == pytest.approx(0.3)
        assert result.gross_exposure == pytest.approx(1.5)
        assert result.total_exposure == pytest.approx(1.5)
        assert result.net_exposure == pytest.approx(0.9)
        assert result.leverage == pytest.approx(1.5)

    def test_single_breach_when_gross_exceeds_effective_limit(self):
        manager = FundRiskManager(limits=FundLimits(max_leverage=1.0))
        result = manager.check(_book(), {"a": 1.2, "b": -0.3})
        assert len(result.breaches) == 1
        assert result.breaches[0].metric == 'total_exposure'
        assert result.breaches[0].severity == 'critical'

    def test_effective_limit_is_max_leverage(self):
        manager = FundRiskManager(limits=FundLimits(max_leverage=1.5))
        result = manager.check(_book(), {"a": 1.4, "b": -0.3})
        gross_breaches = [b for b in result.breaches
                          if b.metric in ('total_exposure', 'leverage')]
        assert len(gross_breaches) == 1
        assert gross_breaches[0].limit == pytest.approx(1.5)
        assert gross_breaches[0].value == pytest.approx(1.7)

    def test_no_false_breach_when_gross_below_limits(self):
        manager = FundRiskManager()
        result = manager.check(_book(), {"a": 0.6, "b": 0.4})
        assert result.breaches == []

    def test_empty_book_returns_zeroed(self):
        manager = FundRiskManager()
        result = manager.check({}, {})
        assert result.total_exposure == 0
        assert result.net_exposure == 0
        assert result.long_exposure == 0
        assert result.short_exposure == 0
        assert result.gross_exposure == 0
        assert result.volatility == 0
        assert result.var_95 == 0
        assert result.breaches == []

    def test_trading_days_scales_volatility(self, monkeypatch):
        manager = FundRiskManager()
        returns = _book(60)
        weights = {"a": 1.0, "b": 1.0}
        vol_252 = manager.check(returns, weights).volatility
        monkeypatch.setattr("quant_research.config.constants.TRADING_DAYS", 63)
        monkeypatch.setattr(fund_risk_module, "TRADING_DAYS", 63)
        vol_63 = manager.check(returns, weights).volatility
        assert np.allclose(vol_63, vol_252 * np.sqrt(63 / 252), rtol=1e-6)

    def test_benchmark_correlation_breach(self):
        manager = FundRiskManager(limits=FundLimits(max_correlation_with_benchmark=0.50))
        rng = np.random.default_rng(7)
        dates = pd.date_range("2020-01-01", periods=60, freq="B")
        portfolio_returns = pd.Series(rng.normal(0.001, 0.01, 60), index=dates)
        benchmark = portfolio_returns + pd.Series(rng.normal(0, 0.0005, 60), index=dates)
        book = {"a": portfolio_returns, "b": portfolio_returns * 0.5}
        result = manager.check(book, {"a": 1.0, "b": 0.5}, benchmark_returns=benchmark)
        assert any(b.metric == 'correlation_with_benchmark' for b in result.breaches)


class TestBookRiskAggregator:
    def test_no_total_exposure_breach_for_balanced_book(self):
        aggregator = BookRiskAggregator()
        result = aggregator.aggregate("book1", _book(), {"a": 0.4, "b": 0.3})
        assert result.total_exposure == pytest.approx(0.7)
        assert [b for b in result.breaches if b.metric == 'total_exposure'] == []

    def test_concentration_uses_max_concentration_limit(self):
        aggregator = BookRiskAggregator(limits=BookLimits(max_concentration=0.3))
        book = {"a": _returns(60, seed=1), "b": _returns(60, seed=2), "c": _returns(60, seed=3)}
        result = aggregator.aggregate("book1", book, {"a": 0.5, "b": 0.3, "c": 0.2})
        conc_breaches = [b for b in result.breaches if b.metric == 'concentration' and b.book_name == 'book1']
        assert len(conc_breaches) == 1
        assert conc_breaches[0].limit == pytest.approx(0.3)
        assert conc_breaches[0].value == pytest.approx(0.5)

    def test_var95_breach_fires_for_bad_tail(self):
        aggregator = BookRiskAggregator()
        tail = pd.Series([-0.10, -0.08] + [0.005] * 18)
        result = aggregator.aggregate("book1", {"a": tail}, {"a": 1.0})
        assert result.var_95 == pytest.approx(np.percentile(tail, 5))
        assert any(b.metric == 'var_95' for b in result.breaches)

    def test_gross_exposure_breach_uses_max_leverage(self):
        aggregator = BookRiskAggregator(limits=BookLimits(max_leverage=1.2))
        result = aggregator.aggregate("book1", _book(), {"a": 1.5})
        te_breaches = [b for b in result.breaches if b.metric == 'total_exposure']
        assert len(te_breaches) == 1
        assert te_breaches[0].limit == pytest.approx(1.2)
        assert te_breaches[0].value == pytest.approx(1.5)

    def test_trading_days_scales_volatility(self, monkeypatch):
        aggregator = BookRiskAggregator()
        book = _book(60)
        weights = {"a": 1.0, "b": 1.0}
        vol_252 = aggregator.aggregate("book1", book, weights).volatility
        monkeypatch.setattr("quant_research.config.constants.TRADING_DAYS", 63)
        monkeypatch.setattr(book_risk_module, "TRADING_DAYS", 63)
        vol_63 = aggregator.aggregate("book1", book, weights).volatility
        assert np.allclose(vol_63, vol_252 * np.sqrt(63 / 252), rtol=1e-6)


class TestStrategyRiskMonitor:
    def test_get_metrics_volatility_uses_trading_days(self, monkeypatch):
        monitor = StrategyRiskMonitor()
        r = _returns(60, std=0.02, seed=3)
        vol_252 = monitor.get_metrics(r)['volatility']
        monkeypatch.setattr("quant_research.config.constants.TRADING_DAYS", 63)
        monkeypatch.setattr(strategy_risk_module, "TRADING_DAYS", 63)
        vol_63 = monitor.get_metrics(r)['volatility']
        assert np.allclose(vol_63, vol_252 * np.sqrt(63 / 252), rtol=1e-6)

    def test_drawdown_critical_breach(self):
        monitor = StrategyRiskMonitor()
        r = pd.Series([0.005] * 59 + [-0.30])
        breaches = monitor.check("strat1", r)
        dd = [b for b in breaches if b.metric == 'max_drawdown']
        assert len(dd) == 1
        assert dd[0].severity == 'critical'

    def test_var95_breach_only_with_sufficient_data(self):
        monitor = StrategyRiskMonitor()
        short = pd.Series([-0.12, -0.10] + [0.005] * 17)
        assert len(short) < 20
        breaches = monitor.check("strat1", short)
        assert [b for b in breaches if b.metric == 'var_95'] == []

        long_series = pd.Series([-0.12, -0.10] + [0.005] * 18)
        breaches = monitor.check("strat1", long_series)
        var_breaches = [b for b in breaches if b.metric == 'var_95']
        assert len(var_breaches) == 1
