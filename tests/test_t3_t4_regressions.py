"""Regression tests for the T3/T4 fix tranches:

T3 backtesting fixes:
- T3-1: trade costs never below cost_pct; entry cost aligned to the shifted
        return day (entry + 1 business day)
- T3-2: RSI stays neutral (50) during warm-up instead of forcing shorts
- T3-3: momentum threshold applied to a volatility-adjusted t-statistic,
        not to raw lookback returns
- T3-4: long-short costs charged on the position-change day and turnover
        reported per-side (not double-counted)
- T3-5: long-short trade metrics only over active days (no phantom days);
        beta-neutralization tolerates a benchmark with missing dates
- T3-6: trailing stop blocks same-side re-entry after a stop-out
- T3-7: scale_signal_by_confidence zeroes signal rows beyond the returns
        index instead of truncating or keeping them
- T3-8: event-driven strategy tightens exit near expiry (time decay) and
        blocks entries when volume is below the liquidity threshold
- T3-9: rebalancer enforces min_days_between before the deviation test
- T3-10: state machine excludes the current bar from the entry window and
        enforces min-hold before exiting (fixes off-by-one that made it
        never fire)
- T3-11: BacktestRunner stays stateless across runs
- T3-12: orchestrator degradation monitor zeroes only the recent window of
        a degrading strategy, not the whole column

T4 data/portfolio fixes:
- T4-1: unified portfolio pivot keeps NaN for dates a strategy is not
        trading (no fabricated zero-return days)
- T4-2: PolymarketLoader parses prices/orderbook timestamps as seconds /
        milliseconds and ffill's bid/ask into the price grid
- T4-3: orderbook merge is skipped when the market has no up/down token
- T4-4: estimate_fees uses 0.0 when fee_rate_bps is missing (not a crash)
- T4-5: stream_orderbook pushes market/token filters into SQL when the
        DuckDB HF extension is available
"""

import logging
import re
import sys
import types

import numpy as np
import pandas as pd
import pytest


# ── Fakes for third-party modules missing from the test environment ──
# The loader imports datasets/duckdb/polars at module import time.  We
# provide minimal stand-ins for that import, then REMOVE them from
# sys.modules so runtime lazy imports (e.g. narwhals -> polars) are not
# polluted by the fakes.
def _install_third_party_fakes():
    installed = []
    for name in ('datasets', 'duckdb', 'polars'):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            installed.append(name)
    sys.modules['polars'].DataFrame = type('FakePlDataFrame', (), {})
    return installed


_FAKE_INSTALLED = _install_third_party_fakes()


class _FakePlResult:
    def __init__(self, rows=None):
        self._rows = rows or []

    def iter_rows(self, named=False):
        for r in self._rows:
            yield dict(r) if named else r


class _FakeDuckResult:
    def __init__(self, rows=None):
        self.rows = rows or []

    def fetchone(self):
        return self.rows[0] if self.rows else None

    def fetchall(self):
        return self.rows

    def pl(self):
        return _FakePlResult(self.rows)


_MARKET_COLS = ['market_id', 'question', 'crypto', 'timeframe', 'volume',
                'resolution', 'start_ts', 'end_ts', 'closed_ts',
                'condition_id', 'up_token_id', 'down_token_id', 'slug',
                'fee_rate_bps']


class FakeConnection:
    def __init__(self):
        self.markets = []
        self.orderbook_rows = None
        self.sql_log = []

    def execute(self, sql, params=None):
        self.sql_log.append(sql)
        s = sql.strip()
        if s.startswith(('CREATE', 'INSTALL', 'LOAD')):
            return _FakeDuckResult()
        if 'COUNT(*)' in s and 'markets' in s:
            return _FakeDuckResult([(len(self.markets),)])
        if 'v_orderbook' in s:
            return _FakeDuckResult(self.orderbook_rows or [])
        m = re.search(r'SELECT\s+(.+?)\s+FROM markets WHERE market_id = \?', s)
        if m:
            mid = (params or [None])[0]
            row = next((r for r in self.markets if r[0] == mid), None)
            cols = [c.strip() for c in m.group(1).split(',')]
            if row is None:
                return _FakeDuckResult([])
            return _FakeDuckResult([
                tuple(row[_MARKET_COLS.index(c)] for c in cols)
            ])
        if 'FROM markets' in s:
            return _FakeDuckResult(self.markets)
        return _FakeDuckResult()

    def executemany(self, sql, rows):
        if 'INSERT INTO markets' in sql:
            self.markets.extend(tuple(r) for r in rows)

    def close(self):
        pass


def _fake_duckdb_connect(path=None):
    return FakeConnection()


sys.modules['duckdb'].connect = _fake_duckdb_connect

_DATASET_CONTENT = {'markets': [], 'prices': [], 'orderbook': [], 'spot_prices': []}


class _FakeStream:
    """Minimal stand-in for a HF streaming dataset (supports .filter)."""

    def __init__(self, rows):
        self._rows = list(rows)

    def filter(self, fn, *a, **k):
        return _FakeStream([r for r in self._rows if fn(r)])

    def __iter__(self):
        return iter(self._rows)


def _fake_load_dataset(dataset_id, config, split=None, streaming=None):
    return _FakeStream(_DATASET_CONTENT.get(config, []))


sys.modules['datasets'].load_dataset = _fake_load_dataset

from quant_research.data.polymarket_loader import PolymarketLoader  # noqa: E402
from quant_research.data import polymarket_loader as _pl_module  # noqa: E402

# The fake modules are only needed for the import above; drop them so lazy
# third-party imports at runtime (narwhals -> polars, etc.) stay unaffected.
for _name in _FAKE_INSTALLED:
    sys.modules.pop(_name, None)

# The fake duckdb "installs" the hf extension without error; the real test
# environment has no such extension, so the streaming fallback is the norm.
# The pushdown test flips this flag explicitly.
_pl_module._HF_EXT_LOADED = False


def _mk_market(market_id, up_token='t1', volume=12345.0):
    return {'market_id': market_id, 'question': 'Q', 'crypto': 'BTC',
            'timeframe': '24h', 'volume': volume, 'resolution': -1,
            'start_ts': 1773270000, 'end_ts': 1773270000, 'closed_ts': 0,
            'condition_id': 'c', 'up_token_id': up_token,
            'down_token_id': 't2', 'slug': market_id, 'fee_rate_bps': 100}


def _make_loader(markets):
    """Build a loader whose streaming views are faked."""
    _DATASET_CONTENT['markets'] = markets
    _DATASET_CONTENT['prices'] = []
    _DATASET_CONTENT['orderbook'] = []
    _DATASET_CONTENT['spot_prices'] = []
    return PolymarketLoader(cache_dir='/tmp/opencode/pm_cache_test')


# ── T3-1: trade cost floor + entry-day alignment ────────────────────

class TestTradeCostFloor:
    def test_market_impact_never_below_cost_pct(self):
        from quant_research.strategies.engine import StrategyEngine
        dates = pd.date_range('2024-01-01', periods=10, freq='B')
        data = pd.DataFrame({'ADV_dollar': 1e9, 'Dollar_Volume': 1e9},
                            index=dates)
        params = {'cost_pct': 0.002, 'use_market_impact': True}
        cost = StrategyEngine._compute_trade_cost(data, dates[3], 100_000, params)
        assert cost >= 0.002

    def test_unknown_date_returns_cost_pct(self):
        from quant_research.strategies.engine import StrategyEngine
        dates = pd.date_range('2024-01-01', periods=10, freq='B')
        data = pd.DataFrame({'ADV_dollar': 1e9}, index=dates)
        params = {'cost_pct': 0.003, 'use_market_impact': True}
        assert (StrategyEngine._compute_trade_cost(
            data, pd.Timestamp('2099-01-01'), 1, params) == 0.003)

    def test_entry_cost_aligned_to_shifted_return_day(self):
        from quant_research.strategies.engine import StrategyEngine
        dates = pd.date_range('2024-01-02', periods=4, freq='B')
        gross = pd.Series([0.0, 0.01, 0.01, 0.0], index=dates)
        trades = pd.DataFrame({'Entry_Date': [dates[0]], 'Exit_Date': [dates[2]]})
        net = StrategyEngine._apply_trade_costs(
            gross, trades, pd.DataFrame(), 100_000, {'cost_pct': 0.002})
        # entry cost lands on entry+1 BDay (where the shifted return lives)
        assert abs(net.iloc[1] - (0.01 - 0.002)) < 1e-12
        # exit cost lands on the exit bar
        assert abs(net.iloc[2] - (0.01 - 0.002)) < 1e-12
        assert abs(net.iloc[0] - 0.0) < 1e-12


# ── T3-2: RSI warm-up neutrality ────────────────────────────────────

class TestRSIWarmupNeutral:
    def test_flat_prices_stay_neutral(self):
        from quant_research.strategies.engine import RSIStrategy
        data = pd.DataFrame({'Adj Close': [100.0] * 15,
                             'Returns': [0.0] * 15},
                            index=pd.date_range('2024-01-01', periods=15, freq='B'))
        res = RSIStrategy().run(data, 100_000, rsi_period=14)
        rsi = res['signals']['RSI']
        sig = res['signals']['Signal']
        assert (rsi == 50).all()
        assert (sig == 0).all()


# ── T3-3: momentum threshold in t-stat units ────────────────────────

class TestMomentumTstatThreshold:
    def test_slow_drift_generates_signal(self):
        from quant_research.strategies.engine import MomentumStrategy
        dates = pd.date_range('2024-01-01', periods=120, freq='B')
        rng = np.random.default_rng(5)
        p = 100 * np.exp(np.cumsum(rng.normal(0.002, 0.001, 120)))
        df = pd.DataFrame({'Adj Close': p, 'Returns': np.diff(np.log(p), prepend=0)},
                          index=dates)
        res = MomentumStrategy().run(df, 1_000_000, lookback=20, threshold=0.05)
        sig = res['signals']['Signal']
        # raw lookback return is ~4% < the 5% threshold, so a raw-returns
        # implementation would stay flat; the t-stat version fires.
        assert (sig == 1).sum() > 30

    def test_flat_prices_never_trade(self):
        from quant_research.strategies.engine import MomentumStrategy
        dates = pd.date_range('2024-01-01', periods=120, freq='B')
        df = pd.DataFrame({'Adj Close': [100.0] * 120,
                           'Returns': [0.0] * 120}, index=dates)
        res = MomentumStrategy().run(df, 1_000_000, lookback=20, threshold=0.05)
        assert (res['signals']['Signal'] == 0).all()


# ── T3-4: long-short cost timing + per-side turnover ────────────────

class TestLongShortCosts:
    @staticmethod
    def _make_flip_scenario():
        dates = pd.date_range('2024-01-01', periods=60, freq='B')

        def mk(sig):
            df = pd.DataFrame({'Returns': np.zeros(60),
                               'composite_signal': float(sig)}, index=dates)
            return df

        data_dict = {'A': mk(2.0), 'B': mk(-2.0)}
        data_dict['A'].loc[data_dict['A'].index[30:], 'composite_signal'] = -2.0
        data_dict['B'].loc[data_dict['B'].index[30:], 'composite_signal'] = 2.0
        return data_dict, dates

    def test_cost_charged_on_position_change_day(self):
        from quant_research.strategies.engine import LongShortPortfolioStrategy
        data_dict, dates = self._make_flip_scenario()
        res = LongShortPortfolioStrategy().run(
            data_dict, 1.0, rebalance_freq='D', top_pct=0.5,
            weighting='equal', cost_pct=0.001, beta_neutral=False)
        diff = res['gross_returns'] - res['returns']
        # Signal flips on day 30; position (signal.shift(1)) changes on day
        # 31 -> 0.8 total weight change -> 0.0008 cost charged on day 31.
        assert abs(diff.loc[dates[31]] - 0.0008) < 1e-12
        assert abs(diff.loc[dates[30]]) < 1e-12
        assert abs(diff.loc[dates[32]]) < 1e-12

    def test_turnover_reported_per_side(self, caplog):
        from quant_research.strategies.engine import LongShortPortfolioStrategy
        data_dict, dates = self._make_flip_scenario()
        with caplog.at_level(logging.INFO, logger='quant_research.strategies.engine'):
            res = LongShortPortfolioStrategy().run(
                data_dict, 1.0, rebalance_freq='D', top_pct=0.5,
                weighting='equal', cost_pct=0.001, beta_neutral=False)
        msgs = [r.getMessage() for r in caplog.records
                if 'per-side' in r.getMessage() and 'turnover' in r.getMessage()]
        assert len(msgs) == 1
        m = re.search(r'([0-9.]+)x', msgs[0])
        assert m is not None
        expected = (res['signals'].diff().abs().sum(axis=1).mean() / 2) * 252
        assert abs(float(m.group(1)) - expected) < 0.05


# ── T3-5: no phantom days in trade metrics + beta-neutral guard ─────

class TestLongShortPhantomDays:
    def test_trade_metrics_only_over_active_days(self):
        from quant_research.strategies.engine import LongShortPortfolioStrategy
        dates = pd.date_range('2024-01-01', periods=40, freq='B')

        def mk(sig):
            return pd.DataFrame({'Returns': 0.0, 'composite_signal': float(sig)},
                                index=dates)

        data_dict = {'A': mk(2.0), 'B': mk(-2.0)}
        # returns ONLY on the days where no stock has a signal (no position)
        data_dict['A'].loc[dates[10:15], 'Returns'] = 0.01
        data_dict['B'].loc[dates[10:15], 'Returns'] = 0.01
        data_dict['A'].loc[dates[10:15], 'composite_signal'] = np.nan
        data_dict['B'].loc[dates[10:15], 'composite_signal'] = np.nan

        res = LongShortPortfolioStrategy().run(
            data_dict, 1.0, rebalance_freq='D', top_pct=0.5,
            weighting='equal', cost_pct=0.001, beta_neutral=False)
        # the 5 no-signal days must be excluded from trade stats
        assert res['n_trade_days'] == 35
        assert abs(res['avg_trade_return']) < 1e-4

    def test_beta_neutral_tolerates_short_benchmark(self):
        from quant_research.strategies.engine import LongShortPortfolioStrategy
        dates = pd.date_range('2024-01-01', periods=100, freq='B')
        rng = np.random.default_rng(1)

        def mk(sig):
            return pd.DataFrame({'Returns': rng.normal(0, 0.01, 100),
                                 'composite_signal': float(sig)}, index=dates)

        data_dict = {'A': mk(2.0), 'B': mk(-2.0)}
        # benchmark only covers the last 30 days
        bench = pd.Series(rng.normal(0, 0.01, 30), index=dates[70:])
        res = LongShortPortfolioStrategy().run(
            data_dict, 1.0, rebalance_freq='D', top_pct=0.5,
            weighting='equal', cost_pct=0.001, beta_neutral=True,
            benchmark_returns=bench)
        assert len(res['returns']) == 100


# ── T3-6: trailing stop blocks same-side re-entry ───────────────────

class TestTrailingStopReentry:
    def test_no_reentry_after_stop_out(self):
        from quant_research.strategies.engine import RiskManager
        dates = pd.date_range('2024-01-01', periods=60, freq='B')
        rets = pd.Series(np.zeros(60), index=dates)
        rets.iloc[10:19] = -0.03
        sig = pd.Series(0.0, index=dates)
        sig.iloc[10:] = 1.0
        out = RiskManager.apply_trailing_stop(sig, rets, stop_pct=0.20)
        # entry on day 10; 0.97^8 => -21.6% drawdown -> stopped on day 18
        assert out.iloc[10] == 1.0
        assert out.iloc[17] == 1.0
        assert out.iloc[18] == 0.0
        # same-side signal afterwards must NOT re-enter
        assert (out.iloc[19:] == 0).all()


# ── T3-7: scale_signal zeroes out-of-range rows ─────────────────────

class TestScaleSignalRange:
    def test_beyond_index_rows_zeroed_not_truncated(self):
        from quant_research.strategies.engine import RiskManager
        idx = pd.date_range('2024-01-01', periods=60, freq='B')
        sig = pd.Series(1.0, index=pd.date_range('2024-01-01', periods=65, freq='B'))
        rets = pd.Series(0.001, index=idx)
        out = RiskManager.scale_signal_by_confidence(sig, rets)
        assert len(out) == 65
        assert (out.iloc[60:] == 0).all()
        assert (out.iloc[:60] != 0).all()


# ── T3-8: event-driven expiry decay + volume filter ─────────────────

class TestEventDriven:
    @staticmethod
    def _make_data(volume=50000, drop_at=8):
        idx = pd.date_range('2024-01-01', periods=40, freq='B')
        prob = pd.Series([0.5] * drop_at + [0.35] + [0.35] * (39 - drop_at), index=idx)
        return pd.DataFrame({'price': prob,
                             'expiry': pd.Timestamp(idx[0] + pd.Timedelta(days=30)),
                             'volume': volume}, index=idx)

    def test_decay_tightens_near_expiry(self):
        from quant_research.strategies.polymarket.event_driven import EventDrivenPMStrategy
        data = self._make_data()
        res = EventDrivenPMStrategy().run(
            data, 100_000, event_sensitivity=1.0, time_decay=0.1,
            liquidity_threshold=10000, lookback=7, max_holding_days=40)
        sig = res['signals']['Signal']
        assert sig.iloc[8] == 1.0
        assert int(sig.sum()) == 9
        # dte <= 7 -> |z| < 0.5 * exp(-0.1*dte) -> forced exit
        assert (sig.iloc[17:] == 0).all()

    def test_volume_filter_blocks_entries(self):
        from quant_research.strategies.polymarket.event_driven import EventDrivenPMStrategy
        data = self._make_data(volume=100)
        res = EventDrivenPMStrategy().run(
            data, 100_000, event_sensitivity=1.0, time_decay=0.1,
            liquidity_threshold=10000, lookback=7, max_holding_days=40)
        assert (res['signals']['Signal'] == 0).all()


# ── T3-9: rebalancer min_days gate ──────────────────────────────────

class TestRebalancerMinDays:
    def test_min_days_gates_deviation(self):
        from datetime import date
        from quant_research.strategies.multi_strategy.rebalancer import Rebalancer
        rb = Rebalancer(threshold=0.05, min_days_between=5)
        rb.record_rebalance(date(2024, 1, 10))
        # huge deviation, but only 2 days after the last rebalance
        sig = rb.should_rebalance({'A': 0.5}, {'A': 0.1}, date(2024, 1, 12))
        assert sig.should_rebalance is False
        assert 'min' in sig.reason
        # after min_days has elapsed the same deviation triggers
        sig2 = rb.should_rebalance({'A': 0.5}, {'A': 0.1}, date(2024, 1, 16))
        assert sig2.should_rebalance is True


# ── T3-10: state machine min-hold + current-bar exclusion ───────────

class TestStateMachine:
    def test_entry_after_hold_window_and_min_hold_exit(self):
        from quant_research.backtesting.runner import BacktestRunner
        idx = pd.date_range('2024-01-01', periods=15, freq='B')
        sig = pd.Series([1.0] * 6 + [-0.4] * 9, index=idx)
        out = BacktestRunner._apply_state_machine(sig, 5, 0.3, 0.3)
        # current bar excluded: entry only once 5 prior bars qualify
        assert out.iloc[4] == 0
        assert out.iloc[5] == 1.0
        # min-hold blocks the exit on the first negative bar
        assert out.iloc[7] == 1.0
        # exit fires only after min_hold bars and a breach
        assert out.iloc[10] == 0.0


# ── T3-11: runner statelessness ─────────────────────────────────────

class TestRunnerStateless:
    def test_runner_holds_no_per_run_state(self):
        from quant_research.backtesting.runner import BacktestRunner
        dates = pd.date_range('2024-01-01', periods=30, freq='B')
        data = {'A': pd.DataFrame({'Returns': np.zeros(30), 'Adj Close': 100.0},
                                  index=dates)}
        r = BacktestRunner()
        r.run('Buy & Hold', ['A'], data, 100_000)
        assert not hasattr(r, 'composite_signal')
        assert r._config is None


# ── T3-12: orchestrator degradation monitor ─────────────────────────

class TestOrchestratorDegradation:
    class _FakeRunner:
        pass

    def test_zeroes_recent_rows_not_whole_column(self, caplog):
        from quant_research.backtesting.runner import BacktestRunner

        class FakeRunner(BacktestRunner):
            def _run_strategy_portfolio(self, strategy_name, data_dict, capital,
                                        params, composite_signal=None):
                return self._rets[strategy_name]

        dates = pd.date_range('2023-01-02', periods=300, freq='B')
        rng = np.random.default_rng(0)
        healthy = pd.Series(rng.normal(0.0005, 0.001, 300), index=dates)
        d_early = pd.Series(rng.normal(0.005, 0.005, 174), index=dates[:174])
        d_tail = pd.Series(rng.normal(-0.005, 0.001, 126), index=dates[174:])
        degrading = pd.concat([d_early, d_tail])

        r = FakeRunner()
        r._rets = {'H': healthy, 'D': degrading}
        with caplog.at_level(logging.INFO, logger='quant_research.backtesting.runner'):
            res = r._run_orchestrator_walk_forward(
                ['A'], {'A': pd.DataFrame()}, 1_000_000, {}, {}, None, None,
                ['H', 'D'], lookback=200, max_weight=0.5, rebalance_freq=21,
                window_type='expanding', mc_checkbox=False, rf_rate=0.0,
                leverage_cost=0.0, regime_multipliers=None)
        comp = res['results_dict']['COMPOSITE']['results']['returns']
        zero_msgs = [rec.getMessage() for rec in caplog.records
                     if 'Zeroing test window' in rec.getMessage()]
        # D's bad tail starts at day 174; only the last window's TRAIN tail
        # has gone bad, so the (causal) kill fires exactly once — on that
        # window only.
        assert len(zero_msgs) == 1 and 'D' in zero_msgs[0]
        win = 16
        early_mean = comp.iloc[:win].mean()   # D unkilled in its bad period
        late_mean = comp.iloc[-win:].mean()   # D zeroed -> H only
        assert early_mean < -0.001            # D's losses still present early
        assert late_mean > early_mean         # kill raised the late composite


# ── T4-1: unified portfolio NaN pivot ───────────────────────────────

class TestUnifiedPortfolioPivot:
    @staticmethod
    def _make_data(n=120, offset=0):
        dates = pd.date_range('2024-01-01', periods=n, freq='B')
        rng = np.random.default_rng(9)
        close = 100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, n)))
        df = pd.DataFrame({'Adj Close': close, 'Close': close,
                           'Returns': np.diff(np.log(close), prepend=0)},
                          index=dates)
        return df.iloc[offset:].copy() if offset else df

    def test_pivot_keeps_nan_not_zero(self):
        from quant_research.backtesting.unified_portfolio import UnifiedPortfolio
        dfA = self._make_data()
        dfB = self._make_data(offset=60)
        res = UnifiedPortfolio().run([
            {'name': 'Buy & Hold', 'data': dfA},
            {'name': 'Moving Average Crossover', 'data': dfB,
             'params': {'short_ma': 5, 'long_ma': 10}},
        ], capital=1_000_000)
        pivot = res.returns_pivot
        b_col = pivot['Moving Average Crossover']
        assert b_col.iloc[:60].isna().sum() == 60
        assert (b_col.iloc[:60] == 0).sum() == 0
        assert len(res.portfolio_returns) == 120

    def test_build_pivot_no_phantom_days(self):
        from quant_research.backtesting.unified_portfolio import UnifiedPortfolio
        dates = pd.date_range('2024-01-01', periods=10, freq='B')
        r_a = pd.Series(0.01, index=dates)
        r_b = pd.Series(0.01, index=dates[3:])
        pivot = UnifiedPortfolio._build_pivot({'A': {'returns': r_a},
                                               'B': {'returns': r_b}})
        assert pivot['B'].isna().sum() == 3
        assert (pivot['B'].iloc[:3] == 0).sum() == 0


# ── T4-2/3/4/5: Polymarket loader ───────────────────────────────────

@pytest.fixture
def pm_loader():
    """Create a loader backed by fake dataset streams."""
    loader = _make_loader([_mk_market('m1')])
    yield loader
    loader.close()


class TestPolymarketTimestamps:
    def test_prices_timestamp_in_seconds(self, pm_loader, monkeypatch):
        rows = [{'market_id': 'm1', 'timestamp': 1773270000,
                 'up_price': 0.55, 'down_price': 0.45}]
        monkeypatch.setattr(_pl_module, 'load_dataset',
                            lambda *a, **k: _FakeStream(rows))
        df = pm_loader.build_market_data('m1', 'Up', include_orderbook=False)
        assert df.index[0] == pd.Timestamp('2026-03-11 23:00:00')
        assert df['price'].iloc[0] == 0.55

    def test_orderbook_bid_ask_ffilled_into_price_grid(self, pm_loader, monkeypatch):
        price_rows = [{'market_id': 'm1', 'timestamp': 1773270023,
                       'up_price': 0.55, 'down_price': 0.45}]
        ob_rows = [{'ts_ms': 1773270000000, 'market_id': 'm1', 'token_id': 't1',
                    'outcome': 'Up', 'best_bid': 0.54, 'best_ask': 0.56}]

        def fake_load_dataset(dataset_id, config, split=None, streaming=None):
            return _FakeStream(ob_rows if config == 'orderbook' else price_rows)

        monkeypatch.setattr(_pl_module, 'load_dataset', fake_load_dataset)
        df = pm_loader.build_market_data('m1', 'Up', include_orderbook=True)
        row = df.loc[pd.Timestamp('2026-03-11 23:00:23')]
        assert row['best_bid'] == 0.54
        assert row['best_ask'] == 0.56


class TestPolymarketOrderbookSkip:
    def test_skipped_when_no_token_id(self, monkeypatch):
        loader = _make_loader([_mk_market('m1', up_token=None)])
        rows = [{'market_id': 'm1', 'timestamp': 1773270000,
                 'up_price': 0.55, 'down_price': 0.45}]
        monkeypatch.setattr(_pl_module, 'load_dataset',
                            lambda *a, **k: _FakeStream(rows))

        def boom(*a, **k):
            raise AssertionError('stream_orderbook must not be called')

        monkeypatch.setattr(loader, 'stream_orderbook', boom)
        df = loader.build_market_data('m1', 'Up', include_orderbook=True)
        loader.close()
        assert 'best_bid' not in df.columns
        assert 'volume' in df.columns


class TestPolymarketFees:
    def test_missing_bps_means_zero(self):
        assert PolymarketLoader.estimate_fees({'fee_rate_bps': None}) == 0.0
        assert PolymarketLoader.estimate_fees({}) == 0.0
        assert PolymarketLoader.estimate_fees({'fee_rate_bps': 0}) == 0.0
        assert PolymarketLoader.estimate_fees({'fee_rate_bps': 100}) == 0.01


class TestStreamOrderbookPushdown:
    def test_filters_pushed_into_sql(self, pm_loader, monkeypatch):
        monkeypatch.setattr(_pl_module, '_HF_EXT_LOADED', True)
        monkeypatch.setattr(_pl_module, 'load_dataset', lambda *a, **k: (_ for _ in ()).throw(AssertionError('load_dataset must not be called')))
        ob_rows = [{'ts_ms': 1773270000000, 'market_id': 'm1', 'token_id': 't1',
                    'outcome': 'Up', 'best_bid': 0.54, 'best_ask': 0.56}]
        pm_loader.con.orderbook_rows = ob_rows
        batches = list(pm_loader.stream_orderbook(
            market_ids=['m1'], token_ids=['t1'], batch_size=100))
        assert len(batches) == 1 and len(batches[0]) == 1
        sql = ' '.join(pm_loader.con.sql_log)
        assert 'v_orderbook' in sql
        assert 'market_id IN (?)' in sql
        assert 'token_id IN (?)' in sql
