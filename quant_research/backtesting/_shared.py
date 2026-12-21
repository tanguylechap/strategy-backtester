"""Shared helper functions used by both BacktestRunner and PluginBacktestRunner."""
import logging
from typing import Callable, Dict

import pandas as pd

from ..analytics.engine import AnalyticsEngine
from ..config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)


def extract_benchmark_returns(benchmark_data):
    """Extract returns Series from benchmark_data which may be Series, DataFrame, or dict."""
    if benchmark_data is None:
        return None
    if isinstance(benchmark_data, pd.Series):
        return benchmark_data
    if isinstance(benchmark_data, pd.DataFrame):
        if benchmark_data.empty:
            return None
        if 'Returns' in benchmark_data.columns:
            return benchmark_data['Returns']
        return benchmark_data.iloc[:, 0]
    if isinstance(benchmark_data, dict):
        return benchmark_data.get('Returns')
    return None


def aggregate_regimes(regimes_dict):
    """Aggregate per-ticker regime series into a single portfolio-level series."""
    if not regimes_dict:
        return None
    series_list = list(regimes_dict.values())
    if len(series_list) == 1:
        return series_list[0]
    regimes_df = pd.concat(series_list, axis=1, join='outer')
    mode_series = regimes_df.mode(axis=1).iloc[:, 0]
    mode_series.name = None
    return mode_series.fillna('Unknown')


def apply_drawdown_kill(returns: pd.Series, threshold: float) -> pd.Series:
    if threshold <= 0:
        return returns
    cumulative = (1 + returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    kill_idx = drawdown < -threshold
    if kill_idx.any():
        first_kill = kill_idx.idxmax()
        returns = returns.copy()
        returns.loc[first_kill:] = 0.0
    return returns


def apply_regime_multipliers(raw_returns: pd.Series,
                              regimes: pd.Series,
                              multipliers: Dict[str, float]) -> pd.Series:
    """Scale returns by regime multipliers known at the previous close.

    A regime label dated t is computed from data through t; it therefore
    scales the return/target exposure for t+1, not t.
    """
    regimes_aligned = regimes.reindex(raw_returns.index, fill_value='Unknown').shift(1).fillna('Unknown')
    mult_ser = pd.Series(1.0, index=raw_returns.index)
    for state, mult in multipliers.items():
        mult_ser[regimes_aligned == state] = mult
    return raw_returns * mult_ser


def inject_composite_signal(df: pd.DataFrame, ticker: str,
                             composite_signal: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with a ``composite_signal`` column filled
    from the ticker's row in the composite signal DataFrame, or the
    original DataFrame if injection fails."""
    try:
        sig = composite_signal.xs(ticker, level='ticker').reindex(df.index, fill_value=0)
        df = df.copy()
        df['composite_signal'] = sig
    except Exception as e:
        logger.warning("inject_composite_signal failed for %s: %s", ticker, e)
    return df


def process_single_ticker(ticker, data, capital, strategy, params,
                          regimes_dict, benchmark_data, factor_data,
                          run_strategy_fn: Callable,
                          regime_multipliers=None, leverage_cost=0.0):
    """Run a single ticker through a strategy and compute metrics.

    Parameters
    ----------
    run_strategy_fn : callable
        A callable ``fn(strategy, data, capital, **params) -> dict`` that
        executes the strategy and returns a result dict with at least
        ``'returns'`` and ``'equity_curve'`` keys.  Both runners pass their
        own dispatch callable so the same function works for legacy
        (StrategyEngine) and plugin-backed dispatch.
    """
    data = data.copy()
    drop = [c for c in ['Signal', 'Strategy_Returns', 'SMA_Short', 'SMA_Long',
                         'RSI', 'Momentum', 'BB_Middle', 'BB_Upper', 'BB_Lower', 'BB_Position']
            if c in data.columns]
    if drop:
        data = data.drop(columns=drop)
    data = data.loc[:, ~data.columns.duplicated()]

    res = run_strategy_fn(strategy, data, capital, **params)
    if not res:
        logger.warning("Strategy failed for %s.", ticker)
        return None

    effective_leverage_cost = float(
        leverage_cost if leverage_cost not in (None, 0, 0.0)
        else params.get('leverage_cost', 0.0) or 0.0)
    if effective_leverage_cost > 0:
        signals = res.get('signals')
        gross = None
        if isinstance(signals, pd.DataFrame) and not signals.empty:
            if 'Signal' in signals.columns:
                gross = signals['Signal'].astype(float).abs()
            else:
                gross = signals.select_dtypes(include='number').abs().sum(axis=1)
        elif isinstance(signals, pd.Series):
            gross = signals.astype(float).abs()
        if gross is not None:
            gross = gross.reindex(res['returns'].index).fillna(0.0)
            charge = (effective_leverage_cost / TRADING_DAYS) * (gross - 1.0).clip(lower=0.0)
            res['returns'] = res['returns'] - charge
            res['equity_curve'] = capital * (1 + res['returns']).cumprod()

    res['raw_returns'] = res['returns'].copy()

    if regime_multipliers and ticker in regimes_dict:
        res['returns'] = apply_regime_multipliers(
            res['raw_returns'], regimes_dict[ticker], regime_multipliers)
        res['equity_curve'] = capital * (1 + res['returns']).cumprod()

    bench_ret = extract_benchmark_returns(benchmark_data)
    n_trials = params.get('n_trials', 1)
    metrics = AnalyticsEngine.calculate_metrics(
        res['returns'], res['equity_curve'], bench_ret,
        signals=res.get('signals'), trades=res.get('trades'),
        risk_free_rate=params.get('risk_free_rate', 0.0),
        cost_pct=params.get('cost_pct', 0.0),
        n_trials=n_trials)

    if factor_data is not None and not factor_data.empty:
        req = ['mkt_rf', 'smb', 'hml']
        if all(c in factor_data.columns for c in req):
            fe = AnalyticsEngine.factor_exposure(res['returns'], factor_data[req])
            if fe:
                metrics.update(fe)

    logger.info("%s: total return %.2f%%  Sharpe %.2f",
                ticker, metrics.get('total_return', 0) * 100,
                metrics.get('sharpe_ratio', 0))
    return {'results': res, 'metrics': metrics}
