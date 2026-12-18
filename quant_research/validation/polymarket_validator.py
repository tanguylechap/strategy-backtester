"""Polymarket-specific validation.

Event-driven prediction market strategies do not fit the
CPCV+PBO+DSR paradigm used for parametric time-series strategies.
Instead we use:

1. **Regime-based validation** — classify each market's trading
   period into bull/bear/chop/high-vol regimes using the
   underlying spot returns.  Strategy must achieve a
   positive Sharpe in *every* regime.
2. **Drawdown & risk gates** — standard max-drawdown and
   volatility limits.
3. **Synthetic stress test** — re-run the strategy on shocked
   price paths and verify strategy survival.

Validation is honest: whenever a component cannot actually be
evaluated (no spot data, no regimes overlapping, no trades under
stress) it returns ``{'pass': False, 'note': 'not_tested: ...'}`` —
never a vacuous pass.
"""
import hashlib
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field

from .regime import RegimeAnalyzer
from ..analytics.engine import AnalyticsEngine
from ..strategies.polymarket_strategies import (
    PolymarketArbStrategy,
    PolymarketMeanRevStrategy,
)

logger = logging.getLogger(__name__)

# ── Default regime thresholds (positive Sharpe required in ALL regimes) ─
_DEFAULT_REGIME_THRESHOLDS = {
    'Bull': 0.0,
    'Bear': 0.0,
    'Neutral': 0.0,
    'High Vol': 0.0,
    'Low Vol': 0.0,
}

# Dataset symbols are 'btc/usd' / 'btcusdt' — a bare 'btc' matches nothing.
_DEFAULT_SPOT_SYMBOLS = ['btc/usd', 'btcusdt']
_STRESS_DD_LIMIT = -0.50


def _as_list(value) -> List[str]:
    """Normalize a symbol or list of symbols to a list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _market_seed(market_id: str) -> int:
    """Stable per-market seed derived from the market id.

    Python's built-in ``hash()`` is salted per process, so it cannot be
    used for reproducible seeds.  SHA-256 of the id is deterministic.
    """
    digest = hashlib.sha256(str(market_id).encode('utf-8')).digest()
    return int.from_bytes(digest[:4], 'big') % (2 ** 31)


def _extract_market_price(result: Dict[str, Any]) -> Optional[pd.Series]:
    """Recover a market's price path from the stored strategy signals.

    ``PolymarketArbStrategy`` stores the price as ``Mid``; the mean-rev
    strategy stores ``Peak``/``DD`` from which price = Peak * (1 + DD).
    """
    signals = result.get('signals')
    if signals is None or not isinstance(signals, pd.DataFrame) or signals.empty:
        return None
    if 'Mid' in signals.columns:
        return pd.to_numeric(signals['Mid'], errors='coerce')
    if 'DD' in signals.columns and 'Peak' in signals.columns:
        peak = pd.to_numeric(signals['Peak'], errors='coerce')
        dd = pd.to_numeric(signals['DD'], errors='coerce')
        return (peak * (1 + dd)).replace([np.inf, -np.inf], np.nan)
    return None


@dataclass
class PolymarketValidationResult:
    """Validation result for a Polymarket strategy."""
    strategy: str
    n_markets: int
    regime_result: Dict[str, Any] = field(default_factory=dict)
    risk_result: Dict[str, Any] = field(default_factory=dict)
    stress_result: Dict[str, Any] = field(default_factory=dict)
    overall_pass: bool = False


class PolymarketValidator:
    """Validate Polymarket strategies using regime analysis + risk gates.

    Does NOT use CPCV (Combinatorial Purged Cross-Validation) because
    prediction market strategies are event-driven rather than
    time-series parametric.
    """

    def __init__(self, regime_thresholds: Optional[Dict[str, float]] = None,
                 max_drawdown: float = -0.35,
                 max_vol: float = 0.50,
                 annualization_factor: float = 288.0 * 365.0,
                 spot_symbols: Optional[Union[str, List[str]]] = None):
        """Validate a Polymarket strategy.

        Parameters
        ----------
        spot_symbols : str or list of str, optional
            Spot symbols used by :meth:`load_spot_returns` for regime
            classification.  Must match the dataset conventions
            (``'btc/usd'``, ``'btcusdt'``) — a bare ``'btc'`` matches
            nothing because ``stream_spot`` filters by exact symbol.
            Defaults to ``['btc/usd', 'btcusdt']``.
        """
        self.regime_thresholds = regime_thresholds or _DEFAULT_REGIME_THRESHOLDS
        self.max_drawdown = max_drawdown
        self.max_vol = max_vol
        self.annualization_factor = annualization_factor
        self.spot_symbols = _as_list(spot_symbols) or _DEFAULT_SPOT_SYMBOLS
        self._regime_analyzer = RegimeAnalyzer({
            'min_sharpe_per_regime': self.regime_thresholds,
        })
        self._strategy_map = {}
        for _strat in (PolymarketArbStrategy(), PolymarketMeanRevStrategy()):
            self._strategy_map[type(_strat).__name__] = _strat
        self._strategy_map['polymarket_arb'] = self._strategy_map['PolymarketArbStrategy']
        self._strategy_map['polymarket_meanrev'] = self._strategy_map['PolymarketMeanRevStrategy']

    def _get_strategy(self, strategy_name: Optional[str]):
        if not strategy_name:
            return None
        strat = self._strategy_map.get(strategy_name)
        if strat is not None:
            return strat
        low = strategy_name.lower()
        for key, s in self._strategy_map.items():
            if key.lower() == low:
                return s
        return None

    def load_spot_returns(self,
                          symbols: Optional[Union[str, List[str]]] = None) -> pd.Series:
        """Load underlying spot returns for regime classification.

        Callers must pass the correct dataset symbol(s): ``'btc/usd'`` or
        ``'btcusdt'`` — a bare ``'btc'`` matches nothing.  Accepts a single
        symbol or a list; defaults to ``self.spot_symbols``.  Returns an
        empty Series when the loader is unavailable or no rows match.
        """
        try:
            from ..data.polymarket_loader import PolymarketLoader
        except Exception as e:
            logger.warning("PolymarketLoader unavailable: %s", e)
            return pd.Series(dtype=float)

        syms = _as_list(symbols) or self.spot_symbols
        try:
            with PolymarketLoader() as loader:
                for sym in syms:
                    rows = []
                    for batch in loader.stream_spot(symbol=str(sym).lower(),
                                                    batch_size=5000):
                        rows.extend(batch)
                    if rows:
                        break
        except Exception as e:
            logger.warning("Failed to load spot data for %s: %s", syms, e)
            return pd.Series(dtype=float)

        if not rows:
            return pd.Series(dtype=float)

        df = pd.DataFrame(rows)
        ts_col = 'timestamp' if 'timestamp' in df.columns else 'ts_ms'
        if ts_col in df.columns:
            raw_ts = df[ts_col]
            if pd.api.types.is_numeric_dtype(raw_ts):
                unit = 'ms' if raw_ts.iloc[0] > 1e11 else 's'
                df[ts_col] = pd.to_datetime(raw_ts, unit=unit)
            else:
                df[ts_col] = pd.to_datetime(raw_ts)
            df = df.sort_values(ts_col).set_index(ts_col)
        price_col = next((c for c in ('close', 'price', 'mid', 'last_price')
                          if c in df.columns), None)
        if price_col is None:
            logger.warning("No price column in spot data: %s", list(df.columns))
            return pd.Series(dtype=float)
        prices = pd.to_numeric(df[price_col], errors='coerce').dropna()
        prices = prices[~prices.index.duplicated(keep='first')].sort_index()
        return prices.pct_change().dropna()

    def validate(self,
                 strategy_name: str,
                 backtest_result,
                 spot_returns: Optional[pd.Series] = None,
                 n_stress_sims: int = 100) -> PolymarketValidationResult:
        """Run full validation on a backtest result.

        Parameters
        ----------
        strategy_name : str
            Strategy display or internal name.
        backtest_result : PolymarketBacktestResult
            Result from ``PolymarketBacktest.run()``.
        spot_returns : pd.Series, optional
            Underlying returns for regime classification.  Callers may use
            :meth:`load_spot_returns` with the correct dataset symbol
            (e.g. ``'btc/usd'``), not a bare ``'btc'``.  When no spot data
            is provided the regime gate returns ``not_tested`` (never a
            pass).
        n_stress_sims : int
            Number of synthetic stress simulations.

        Returns
        -------
        PolymarketValidationResult
        """
        port_rets = backtest_result.portfolio_returns
        port_eq = backtest_result.portfolio_equity

        if port_rets.empty:
            return PolymarketValidationResult(
                strategy=strategy_name,
                n_markets=backtest_result.n_markets,
                overall_pass=False,
            )

        # ── 1. Regime-based validation ──────────────────────────────
        regime_result = self._validate_regimes(
            port_rets, spot_returns, backtest_result
        )

        # ── 2. Risk gates ───────────────────────────────────────────
        risk_result = self._check_risk_gates(port_rets, port_eq)

        # ── 3. Synthetic stress test ────────────────────────────────
        stress_result = self._stress_test(
            port_rets, backtest_result, n_stress_sims
        )

        overall = (
            regime_result.get('pass', False)
            and risk_result.get('pass', False)
            and stress_result.get('pass', False)
        )

        return PolymarketValidationResult(
            strategy=strategy_name,
            n_markets=backtest_result.n_markets,
            regime_result=regime_result,
            risk_result=risk_result,
            stress_result=stress_result,
            overall_pass=overall,
        )

    # ── Regime validation ───────────────────────────────────────────

    def _validate_regimes(self, returns: pd.Series,
                          spot_returns: Optional[pd.Series],
                          backtest_result) -> Dict[str, Any]:
        """Check that the strategy performs positively in all regimes.

        Never passes vacuously: missing spot data or zero regimes actually
        evaluated (e.g. market/spot date ranges that do not overlap) yield
        ``{'pass': False, 'note': 'not_tested: ...'}``.
        """
        if spot_returns is None or spot_returns.empty:
            logger.warning("No spot returns provided — regime validation not_tested")
            return {'pass': False, 'note': 'not_tested: spot data unavailable'}

        # Create synthetic CPCV-style paths for regime analysis
        paths = self._build_regime_paths(backtest_result)

        try:
            regime_out = self._regime_analyzer.analyze(
                cpcv_paths=paths,
                benchmark_returns=spot_returns,
                regime_method='volatility',
            )
        except Exception as e:
            logger.warning("Regime analysis failed: %s", e)
            return {'pass': False, 'error': str(e)}

        regime_metrics = regime_out.regime_metrics
        all_pass = regime_out.overall_passes
        distribution = regime_out.regime_distribution or {}
        n_evaluated = sum(distribution.values())

        # Vacuous-pass guard: no regimes were actually evaluated (e.g. the
        # market windows and spot dates never overlap), so the analyzer's
        # all_pass=True is meaningless.
        if not regime_metrics or n_evaluated == 0:
            logger.warning("Regime validation: no regimes evaluated")
            return {
                'pass': False,
                'note': 'not_tested: no regimes evaluated '
                        '(market/spot date ranges do not overlap)',
            }

        details = {}
        for regime, m in regime_metrics.items():
            passes = m['mean_sharpe'] >= self.regime_thresholds.get(regime, 0.0)
            details[regime] = {
                'mean_sharpe': m['mean_sharpe'],
                'threshold': self.regime_thresholds.get(regime, 0.0),
                'count': m['count'],
                'passes': passes,
            }
            if not passes:
                all_pass = False

        logger.info("Regime validation: pass=%s, regimes=%s",
                    all_pass, list(details.keys()))
        return {
            'pass': all_pass,
            'regime_details': details,
            'distribution': distribution,
        }

    def _build_regime_paths(self, backtest_result) -> List[Dict]:
        """Convert market-level results into pseudo-CPCV paths for regime analysis.

        Each market's trading period is treated as one 'path' with its
        entry/exit dates and realized metrics.
        """
        paths = []
        for mid, result in backtest_result.market_results.items():
            rets = result.get('returns')
            if rets is None or rets.empty:
                continue
            metrics = AnalyticsEngine.calculate_metrics(
                returns=rets,
                equity_curve=result.get('equity_curve', (1 + rets).cumprod()),
            )
            paths.append({
                'test_start': rets.index[0],
                'test_end': rets.index[-1],
                'metrics': {
                    'sharpe_ratio': metrics.get('sharpe_ratio', 0),
                    'total_return': metrics.get('total_return', 0),
                },
            })
        return paths

    # ── Risk gates ──────────────────────────────────────────────────

    def _check_risk_gates(self, returns: pd.Series,
                          equity: pd.Series) -> Dict[str, Any]:
        """Check max drawdown and volatility limits."""
        cumulative = (1 + returns).cumprod()
        peak = cumulative.cummax()
        dd = ((cumulative - peak) / peak)
        max_dd = dd.min()

        ann_vol = returns.std() * np.sqrt(self.annualization_factor)
        vol_ok = ann_vol <= self.max_vol
        dd_ok = max_dd >= self.max_drawdown

        result = {
            'pass': vol_ok and dd_ok,
            'max_drawdown': float(max_dd),
            'max_drawdown_limit': self.max_drawdown,
            'drawdown_pass': dd_ok,
            'annualized_vol': float(ann_vol),
            'vol_limit': self.max_vol,
            'vol_pass': vol_ok,
        }
        logger.info("Risk gates: pass=%s (dd=%.2f, vol=%.2f)",
                    result['pass'], max_dd, ann_vol)
        return result

    # ── Synthetic stress test ───────────────────────────────────────

    def _stress_test(self, returns: pd.Series,
                     backtest_result,
                     n_sims: int = 100) -> Dict[str, Any]:
        """Re-run the strategy on shocked price paths and check survival.

        For each market, the price path is multiplied by a geometric
        2-sigma gaussian shock and the strategy is re-run on the shocked
        data (``_stress_test`` no longer just adds noise to realized
        returns).  Markets whose re-run produces no trades are excluded
        from the statistic but do NOT count as a pass; if no market
        trades, the result is ``not_tested`` and never a pass.  The p5
        of the per-simulation worst drawdowns must stay above -50 %.
        """
        if not backtest_result.market_results:
            return {'pass': False, 'note': 'not_tested: no markets to stress',
                    'n_simulations': 0}

        strat = self._get_strategy(backtest_result.strategy)
        if strat is None:
            return {'pass': False, 'note': 'not_tested: strategy unavailable',
                    'n_simulations': 0}

        n_markets = len(backtest_result.market_results)
        n_market_sims = max(1, n_sims // n_markets)
        worst_drawdowns = []
        markets_tested = 0
        for mid, result in backtest_result.market_results.items():
            price = _extract_market_price(result)
            if price is None:
                logger.warning("  Stress: market %s has no recoverable price path", mid)
                continue
            price = price.dropna()
            if len(price) < 10:
                logger.warning("  Stress: market %s has <10 price points", mid)
                continue
            sigma = float(price.pct_change().std())
            if not np.isfinite(sigma) or sigma <= 0:
                logger.warning("  Stress: market %s has zero price volatility", mid)
                continue

            base_df = result.get('input_data')
            if base_df is None:
                base_df = result.get('signals')
            if base_df is None or len(base_df) == 0:
                logger.warning("  Stress: market %s has no data to rebuild", mid)
                continue
            base_df = base_df.copy()
            if 'price' not in base_df.columns and 'Adj Close' not in base_df.columns:
                base_df['price'] = price.reindex(base_df.index).ffill()

            equity = result.get('equity_curve')
            capital = float(equity.iloc[0]) if equity is not None and len(equity) > 0 else 1_000_000

            rng = np.random.default_rng(_market_seed(mid))
            n_before = len(worst_drawdowns)
            shock_scale = sigma * 2.0
            drift = 0.5 * shock_scale ** 2
            strat_params = getattr(backtest_result, 'strategy_params', {}) or {}
            price_in_unit = price.min() >= 0 and price.max() <= 1.0
            for _ in range(n_market_sims):
                shocks = rng.standard_normal(len(price)) * shock_scale
                shock_mult = np.exp(np.cumsum(shocks - drift))
                shocked_price = pd.Series(price.values * shock_mult, index=price.index)
                if price_in_unit:
                    shocked_price = shocked_price.clip(0.0, 1.0)
                else:
                    shocked_price = shocked_price.clip(lower=0.0)

                shocked_df = base_df.copy()
                shocked_df['Adj Close'] = shocked_price.reindex(shocked_df.index).ffill()
                shocked_df['price'] = shocked_price.reindex(shocked_df.index).ffill()
                try:
                    out = strat.run(shocked_df, capital, **strat_params)
                except Exception as e:
                    logger.warning("  Stress: market %s sim failed: %s", mid, e)
                    continue
                trades = out.get('trades') if out else None
                if trades is None or trades.empty:
                    continue  # no trades -> excluded from the statistic
                sim_ret = out.get('returns')
                if sim_ret is None or sim_ret.empty:
                    continue
                cum = (1 + sim_ret).cumprod()
                peak = cum.cummax()
                dd = ((cum - peak) / peak).min()
                worst_drawdowns.append(float(dd))

            if len(worst_drawdowns) > n_before:
                markets_tested += 1
            else:
                logger.warning("  Stress: market %s produced no trades under shock — excluded", mid)

        if not worst_drawdowns:
            return {'pass': False, 'note': 'not_tested: no trade data',
                    'n_simulations': 0}

        max_worst_dd = float(min(worst_drawdowns))
        p5_worst_dd = float(np.percentile(worst_drawdowns, 5))
        p95_worst_dd = float(np.percentile(worst_drawdowns, 95))
        passes = p5_worst_dd > _STRESS_DD_LIMIT  # p5 must survive the limit

        result = {
            'pass': passes,
            'worst_case_drawdown': max_worst_dd,
            'p5_worst_drawdown': p5_worst_dd,
            'p95_worst_drawdown': p95_worst_dd,
            'n_simulations': len(worst_drawdowns),
            'n_markets_tested': markets_tested,
        }
        logger.info("Stress test: pass=%s (worst dd=%.2f, p5=%.2f, markets=%d)",
                    passes, max_worst_dd, p5_worst_dd, markets_tested)
        return result
