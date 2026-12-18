"""Unified portfolio runner — combines traditional and Polymarket strategies.

Applies risk-parity allocation across all strategy return streams,
enforces risk gates (VaR, CVaR, concentration, correlation, leverage,
drawdown, volatility), and produces a consolidated portfolio result.
"""
import logging
import pandas as pd
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field

from ..risk.portfolio import PortfolioRiskModel, RiskBudget
from ..risk.gates import PreTradeResult, RiskGateResult
from ..analytics.engine import AnalyticsEngine
from ..strategies.engine import StrategyEngine
from ..fund.portfolio_constructor import ConstructionInput, PortfolioConstructor

logger = logging.getLogger(__name__)


@dataclass
class UnifiedPortfolioResult:
    """Consolidated result from running multiple strategies."""
    strategy_results: Dict[str, Any] = field(default_factory=dict)
    returns_pivot: pd.DataFrame = field(default_factory=pd.DataFrame)
    correlation_matrix: pd.DataFrame = field(default_factory=pd.DataFrame)
    risk_parity_weights: pd.Series = field(default_factory=pd.Series)
    risk_budgets: List[RiskBudget] = field(default_factory=list)
    risk_gate_results: List[RiskGateResult] = field(default_factory=list)
    portfolio_returns: pd.Series = field(default_factory=pd.Series)
    portfolio_equity: pd.Series = field(default_factory=pd.Series)
    portfolio_metrics: Dict[str, Any] = field(default_factory=dict)
    config: Dict[str, Any] = field(default_factory=dict)
    pre_trade: Optional[PreTradeResult] = None
    report_only: bool = True
    enforced: bool = False


class UnifiedPortfolio:
    """Run multiple strategies (traditional + Polymarket) and combine them
    into a single risk-parity-weighted portfolio. Risk gates are computed
    as report-only diagnostics (``enforced=False``); weights use the full
    supplied history (in-sample).

    Typical usage::

        up = UnifiedPortfolio(config={'portfolio_vol_target': 0.15})
        result = up.run(strategy_inputs, capital=1_000_000)
        print(result.portfolio_metrics['sharpe_ratio'])
        print(result.risk_budgets)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.risk_model = PortfolioRiskModel(self.config)
        # Report-only legacy gate set: construction computes weights and
        # budgets through one pipeline but neither overlays nor scales —
        # portfolio math below stays bit-identical to the legacy path.
        self._constructor = PortfolioConstructor(
            risk_model=self.risk_model,
            pipeline=self.risk_model.gates)

    # ── Public API ──────────────────────────────────────────────────

    def run(self, strategy_inputs: List[Dict[str, Any]],
            capital: float = 1_000_000) -> UnifiedPortfolioResult:
        """Run multiple strategies and combine into a risk-parity portfolio.

        Parameters
        ----------
        strategy_inputs : list of dict
            Each dict must contain:
            - ``'name'``: strategy identifier (internal or display name)
            - ``'data'``: pd.DataFrame or dict of DataFrames
            - ``'params'``: dict of strategy parameters (optional)
            - ``'capital_share'``: float (optional, default ``capital / N``)
            - ``'type'``: ``'traditional'`` or ``'polymarket'`` (optional)
        capital : float
            Total capital to allocate.

        Returns
        -------
        UnifiedPortfolioResult
        """
        strategy_results = {}

        for inp in strategy_inputs:
            name = inp['name']
            data = inp['data']
            params = inp.get('params', {})
            alloc = inp.get('capital_share', capital / max(len(strategy_inputs), 1))
            strat_type = inp.get('type', 'traditional')

            try:
                if strat_type == 'polymarket':
                    result = self._run_polymarket(name, data, alloc, params)
                else:
                    result = self._run_traditional(name, data, alloc, params)
                if result is not None:
                    strategy_results[name] = result
                    logger.info("  %s: ret=%.4f", name,
                                result.get('returns', pd.Series(dtype=float)).sum())
            except Exception as e:
                logger.error("  %s failed: %s", name, e)

        if not strategy_results:
            logger.error("No strategies produced valid results")
            return UnifiedPortfolioResult(config=self.config)

        # ── Build returns pivot ─────────────────────────────────────
        returns_pivot = self._build_pivot(strategy_results)

        # ── Correlation analysis ────────────────────────────────────
        corr = returns_pivot.corr()

        # ── Weights + budgets + pre-trade via the shared constructor ──
        # (risk_parity_pivot + report-only: no overlay, no scaling, so the
        # math below matches the legacy path exactly.)
        construction = self._constructor.construct(ConstructionInput(
            pod_returns={name: r['returns'] for name, r in strategy_results.items()
                         if r.get('returns') is not None and len(r['returns']) > 0},
            capital=capital,
            method='risk_parity_pivot',
            apply_overlay=False,
            apply_pre_trade_scaling=False,
            check_rebalance=False,
            nan_policy='propagate',
        ))
        rp_weights = pd.Series(construction.raw_weights)
        risk_budgets = construction.risk_budgets

        # ── Weighted portfolio returns ──────────────────────────────
        weighted = returns_pivot.multiply(rp_weights, axis=1)
        port_returns = weighted.sum(axis=1, min_count=1).dropna()
        port_equity = capital * (1 + port_returns).cumprod()

        # ── Risk gates ──────────────────────────────────────────────
        gate_results = construction.pre_trade.gate_results

        # ── Final metrics ───────────────────────────────────────────
        benchmark_returns = None
        for sr in strategy_results.values():
            bm = sr.get('benchmark_returns')
            if bm is not None:
                if isinstance(bm, pd.DataFrame):
                    bm = bm['Returns'] if 'Returns' in bm.columns else bm.iloc[:, 0]
                benchmark_returns = bm
                break
        metrics = AnalyticsEngine.calculate_metrics(
            returns=port_returns,
            equity_curve=port_equity,
            benchmark_returns=benchmark_returns,
        )

        return UnifiedPortfolioResult(
            strategy_results=strategy_results,
            returns_pivot=returns_pivot,
            correlation_matrix=corr,
            risk_parity_weights=rp_weights,
            risk_budgets=risk_budgets,
            risk_gate_results=gate_results,
            portfolio_returns=port_returns,
            portfolio_equity=port_equity,
            portfolio_metrics=metrics,
            config=self.config,
            pre_trade=construction.pre_trade,
        )

    # ── Internal runners ────────────────────────────────────────────

    def _run_traditional(self, name: str, data: pd.DataFrame,
                         capital: float, params: dict) -> Optional[Dict]:
        """Run a traditional time-series strategy via StrategyEngine."""
        result = StrategyEngine.run_strategy(name, data, capital, **params)
        if not result or 'returns' not in result:
            return None
        return result

    def _run_polymarket(self, name: str, market_data: Dict[str, pd.DataFrame],
                        capital: float, params: dict) -> Optional[Dict]:
        """Run a Polymarket strategy via PolymarketBacktest."""
        from .polymarket_backtest import PolymarketBacktest
        p = dict(params)  # copy to avoid mutating caller's dict
        kelly = p.pop('kelly_fraction', 0.5)
        vt = p.pop('vol_target', 0.15)
        bt = PolymarketBacktest(kelly_fraction=kelly, vol_target=vt)
        bt_result = bt.run(name, market_data, capital=capital, strategy_params=p)
        if bt_result.n_markets == 0:
            return None
        return {
            'returns': bt_result.portfolio_returns,
            'equity_curve': bt_result.portfolio_equity,
            'metrics': bt_result.portfolio_metrics,
            'n_markets': bt_result.n_markets,
            'trades': bt_result.trades_aggregate,
            '_backtest': bt_result,
        }

    @staticmethod
    def _build_pivot(results: Dict[str, Dict]) -> pd.DataFrame:
        """Align all strategy returns into a date x strategy DataFrame.

        Missing dates stay NaN (strategy not yet trading / no data) instead
        of being fabricated as zero-return days.
        """
        series = {}
        for name, r in results.items():
            rets = r.get('returns')
            if rets is not None and len(rets) > 0:
                series[name] = rets
        if not series:
            return pd.DataFrame()
        return pd.DataFrame(series)

    # ── Reporting helper ────────────────────────────────────────────

    def print_summary(self, result: UnifiedPortfolioResult):
        """Pretty-print portfolio summary."""
        print("=" * 60)
        print("UNIFIED PORTFOLIO SUMMARY")
        print("=" * 60)
        m = result.portfolio_metrics
        print(f"Strategies: {list(result.strategy_results.keys())}")
        print(f"Sharpe:     {m.get('sharpe_ratio', 0):.2f}")
        print(f"CAGR:       {m.get('cagr', 0):.2%}")
        print(f"Max DD:     {m.get('max_drawdown', 0):.2%}")
        print(f"Vol:        {m.get('annual_volatility', 0):.2%}")
        print(f"Calmar:     {m.get('calmar_ratio', 0):.2f}")
        print(f"Win Rate:   {m.get('win_rate', 0):.2%}")
        print()
        print("Risk Parity Weights:")
        for s, w in result.risk_parity_weights.items():
            print(f"  {s:30s} {w:.2%}")
        print()
        print("Risk Budgets:")
        for rb in result.risk_budgets:
            print(f"  {rb.ticker:30s} w={rb.weight:.2%} vol_contrib={rb.vol_contrib:.4f} risk%={rb.risk_pct:.1%}")
        print()
        print("Risk Gates (REPORT-ONLY — not enforced on portfolio returns):")
        for g in result.risk_gate_results:
            status = "PASS" if g.passed else "FAIL"
            print(f"  {g.gate:25s} {status}  ({g.message})")
        print()
        print("Correlation Matrix:")
        print(result.correlation_matrix.to_string())
        print("=" * 60)
