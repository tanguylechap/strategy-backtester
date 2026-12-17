"""Phase 3a: StrategyResult must interoperate with every legacy
consumer pattern (book gate, _shared writes, UI .get chains)."""
import pandas as pd

from quant_research.core.signals import (
    RESULT_REQUIRED_KEYS, Signal, StrategyResult, TargetPosition,
)


def _legacy():
    idx = pd.date_range("2024-01-01", periods=10, freq="B")
    return {
        'returns': pd.Series(0.001, index=idx),
        'gross_returns': pd.Series(0.001, index=idx),
        'equity_curve': pd.Series(100.0, index=idx),
        'trades': pd.DataFrame(),
        'signals': pd.DataFrame({'Signal': 1.0}, index=idx),
        'avg_trade_return': 0.002,  # long-short-style extra
    }


def test_from_legacy_round_trip():
    legacy = _legacy()
    res = StrategyResult.from_legacy(legacy)
    assert res['returns'].equals(legacy['returns'])
    assert res.get('signals') is legacy['signals']
    assert res.get('missing') is None
    assert 'avg_trade_return' in res
    assert res.to_legacy_dict()['avg_trade_return'] == 0.002
    # Input never mutated.
    assert set(legacy) == {'returns', 'gross_returns', 'equity_curve',
                           'trades', 'signals', 'avg_trade_return'}


def test_book_gate_pattern():
    # fund/book.py: `if result and 'returns' in result:`
    res = StrategyResult.from_legacy(_legacy())
    assert bool(res) and 'returns' in res
    assert RESULT_REQUIRED_KEYS == ('returns', 'equity_curve')


def test_shared_write_pattern():
    # backtesting/_shared.py: `res['raw_returns'] = res['returns'].copy()`
    res = StrategyResult.from_legacy(_legacy())
    res['raw_returns'] = res['returns'].copy()
    assert res['raw_returns'].equals(res['returns'])
    assert 'raw_returns' in res


def test_attribute_access_for_new_code():
    idx = pd.date_range("2024-01-01", periods=5, freq="B")
    res = StrategyResult(returns=pd.Series(0.0, index=idx),
                         equity_curve=pd.Series(1.0, index=idx))
    assert res.returns is not None and res.equity_curve is not None
    assert res.trades.empty  # default, never None
    assert len(res) == 3  # returns + equity_curve + trades
    assert sorted(res.keys()) == ['equity_curve', 'returns', 'trades']


def test_signal_and_target_value_objects():
    from datetime import datetime
    s = Signal(timestamp=datetime(2024, 1, 1), symbol="AAA", score=0.5)
    assert (s.confidence, s.horizon_days) == (1.0, 21)
    t = TargetPosition(symbol="AAA", weight=0.25)
    assert (t.weight, t.timestamp) == (0.25, None)
