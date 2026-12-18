"""Single portfolio-construction pipeline (Phase 4).

Canonical order, previously scattered across ``fund/fund.py``,
``backtesting/unified_portfolio.py``, ``CapitalAllocator``,
``RiskOverlay``, ``Rebalancer``, ``StrategyOrchestrator`` and
``PortfolioRiskModel``:

1. allocate raw weights (explicit method),
2. apply the risk overlay (optional),
3. central-desk pre-trade veto/scale (optional scaling),
4. risk decomposition into budgets,
5. single portfolio-level rebalance check (optional).

Weight formulas are selected explicitly, never silently merged:

- ``risk_parity`` / ``equal_weight`` / ``kelly_criterion`` /
  ``inverse_volatility`` -> ``CapitalAllocator`` (fund semantics:
  full-series inverse-vol, optional ``target_vol`` scaling).
- ``risk_parity_pivot`` -> ``PortfolioRiskModel.risk_parity_weights``
  (lookback-window inverse-vol; the legacy unified-portfolio formula,
  preserved exactly for that path).
- ``kelly_opt`` -> ``StrategyOrchestrator.fit_from_returns`` on the
  trailing pivot supplied by the caller (zero-variance pods get weight 0).
  Callers doing historical backtests must pass only as-of history for a
  causal result; ``construct`` itself is a snapshot operation.
"""
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ..config.constants import TRADING_DAYS
from ..risk.gates import PreTradeDecision, PreTradeResult, RiskGatePipeline
from ..risk.limits import LimitConfig
from ..risk.policy import RiskPolicy
from ..risk.portfolio import PortfolioRiskModel, RiskBudget
from ..strategies.multi_strategy.allocator import (
    AllocationResult, CapitalAllocator,
)
from ..strategies.multi_strategy.rebalancer import Rebalancer, RebalanceSignal
from ..strategies.multi_strategy.risk_overlay import OverlayResult, RiskOverlay

logger = logging.getLogger(__name__)


@dataclass
class ConstructionInput:
    """Inputs to ``PortfolioConstructor.construct``."""
    pod_returns: Dict[str, pd.Series]
    capital: float = 1_000_000.0
    method: str = 'risk_parity'
    method_kwargs: Dict = field(default_factory=dict)
    current_weights: Optional[Dict[str, float]] = None
    current_date: Optional[datetime] = None
    target_vol: Optional[float] = None
    pivot_lookback: Optional[int] = None
    apply_overlay: bool = True
    apply_pre_trade_scaling: bool = True
    check_rebalance: bool = True
    nan_policy: str = 'fill_zero'  # or 'propagate' (unified legacy)
    overlay_kwargs: Dict = field(default_factory=dict)


@dataclass
class ConstructionResult:
    """Outcome of ``PortfolioConstructor.construct``."""
    weights: Dict[str, float]  # final (scaled) weights
    raw_weights: Dict[str, float]  # allocator output
    adjusted_weights: Dict[str, float]  # post-overlay
    method: str
    allocation: AllocationResult
    pre_trade: PreTradeResult
    overlay: Optional[OverlayResult] = None
    rebalance: Optional[RebalanceSignal] = None
    risk_budgets: List[RiskBudget] = field(default_factory=list)
    portfolio_returns: pd.Series = field(default_factory=pd.Series)
    metadata: Dict = field(default_factory=dict)


class PortfolioConstructor:
    """One consolidation point for weight logic + central risk.

    Inject existing component instances (fund.py passes its own
    ``Rebalancer`` so rebalance spies/state keep working); defaults are
    constructed when omitted. ``pipeline`` overrides the
    ``LimitConfig``-derived fund pipeline (the unified path passes its
    legacy gate pipeline for bit-identical reporting).
    """

    def __init__(self, limits: Optional[LimitConfig] = None,
                 policy: Optional[RiskPolicy] = None,
                 allocator: Optional[CapitalAllocator] = None,
                 overlay: Optional[RiskOverlay] = None,
                 rebalancer: Optional[Rebalancer] = None,
                 risk_model: Optional[PortfolioRiskModel] = None,
                 pipeline: Optional[RiskGatePipeline] = None,
                 kelly_lookback: int = 63,
                 kelly_max_weight: float = 0.4):
        self.policy = RiskPolicy.from_any(
            policy if policy is not None else limits)
        self.limits = self.policy.limits
        self.allocator = allocator or CapitalAllocator()
        self.overlay = overlay or RiskOverlay()
        self.rebalancer = rebalancer or Rebalancer()
        if risk_model is None:
            from ..config.settings import load_portfolio_config
            cfg = load_portfolio_config().get('portfolio', {}) or {}
            risk_cfg = {
                'portfolio_vol_target': cfg.get('vol_target', 0.15),
                'max_leverage': cfg.get('max_leverage', 1.0),
                'max_concentration': cfg.get('max_concentration', 0.25),
                'max_correlation': cfg.get('max_correlation', 0.7),
            }
            risk_model = PortfolioRiskModel(risk_cfg)
        self.risk_model = risk_model
        self.pipeline = pipeline or self.policy.pipeline(level="fund")
        self.kelly_lookback = kelly_lookback
        self.kelly_max_weight = kelly_max_weight

    # ------------------------------------------------------------------
    def construct(self, inp: ConstructionInput) -> ConstructionResult:
        """Run allocate -> overlay -> pre-trade -> budgets -> rebalance."""
        if not inp.pod_returns:
            rebalance = None
            if inp.check_rebalance:
                rebalance = self.rebalancer.should_rebalance(
                    inp.current_weights or {}, {},
                    inp.current_date)
            return ConstructionResult(
                weights={}, raw_weights={}, adjusted_weights={},
                method=inp.method,
                allocation=AllocationResult(weights={}, method=inp.method),
                pre_trade=PreTradeResult(
                    decision=PreTradeDecision.PASS, scale=1.0,
                    gate_results=[], action="PASS: no pods"),
                overlay=None, rebalance=rebalance, risk_budgets=[],
                portfolio_returns=pd.Series(dtype=float),
                metadata={'method': inp.method})

        names = list(inp.pod_returns.keys())
        pivot = pd.DataFrame(inp.pod_returns)

        if inp.nan_policy not in ('fill_zero', 'propagate'):
            raise ValueError(f"Unknown nan_policy: {inp.nan_policy!r}")
        raw, allocation = self._allocate(inp, names, pivot)
        portfolio_returns = self._portfolio_returns(pivot, raw, inp.nan_policy)

        if inp.apply_overlay:
            overlay = self.overlay.apply(
                portfolio_returns, raw, dict(inp.pod_returns),
                **inp.overlay_kwargs)
            adjusted = dict(overlay.adjusted_weights)
        else:
            overlay = None
            adjusted = dict(raw)

        weights_df = self._constant_weights_frame(
            adjusted, portfolio_returns.index)
        evaluated_returns = self._portfolio_returns(
            pivot, adjusted, inp.nan_policy)
        pre_trade = self.pipeline.pre_trade(
            evaluated_returns, weights=weights_df, returns_pivot=pivot)

        if inp.apply_pre_trade_scaling:
            scaled = {k: v * pre_trade.scale for k, v in adjusted.items()}
        else:
            scaled = dict(adjusted)

        budgets: List[RiskBudget] = []
        if not pivot.empty and any(v != 0 for v in scaled.values()):
            budgets = self.risk_model.risk_decomposition(
                pivot, pd.Series(scaled))

        rebalance = None
        if inp.check_rebalance:
            rebalance = self.rebalancer.should_rebalance(
                inp.current_weights if inp.current_weights is not None else raw,
                scaled, inp.current_date)

        return ConstructionResult(
            weights=scaled, raw_weights=dict(raw),
            adjusted_weights=dict(adjusted), method=inp.method,
            allocation=allocation, pre_trade=pre_trade, overlay=overlay,
            rebalance=rebalance, risk_budgets=budgets,
            portfolio_returns=portfolio_returns,
            metadata={'method': inp.method,
                      'target_vol': inp.target_vol,
                      'pivot_lookback': inp.pivot_lookback})

    # ------------------------------------------------------------------
    def _allocate(self, inp: ConstructionInput, names: List[str],
                  pivot: pd.DataFrame):
        """Raw weights by explicit method. Returns (weights, allocation)."""
        if inp.method == 'risk_parity_pivot':
            lookback = inp.pivot_lookback or TRADING_DAYS
            series = self.risk_model.risk_parity_weights(pivot, lookback=lookback)
            raw = {name: float(series.get(name, 0.0)) for name in names}
            allocation = AllocationResult(
                weights=dict(raw), method=inp.method,
                metadata={'pivot_lookback': lookback})
            return raw, allocation
        if inp.method == 'kelly_opt':
            raw = self._kelly_opt_weights(inp, names, pivot)
            allocation = AllocationResult(
                weights=dict(raw), method=inp.method, metadata={})
            return raw, allocation
        kwargs = dict(inp.method_kwargs)
        if inp.target_vol is not None and 'target_vol' not in kwargs:
            kwargs['target_vol'] = inp.target_vol
        allocation = self.allocator.allocate(
            {n: {'returns': inp.pod_returns[n]} for n in names},
            inp.capital, inp.method, **kwargs)
        return dict(allocation.weights), allocation

    def _kelly_opt_weights(self, inp: ConstructionInput, names: List[str],
                           pivot: pd.DataFrame) -> Dict[str, float]:
        """Point-in-time Kelly weights; zero-variance pods get 0."""
        from ..strategies.orchestrator import StrategyOrchestrator
        filled = pivot.fillna(0)
        if filled.empty or len(filled) < 2:
            return {n: 1.0 / len(names) for n in names}
        variances = filled.var()
        active = [n for n in names
                  if n in variances.index and np.isfinite(variances[n])
                  and variances[n] > 0]
        if not active:
            return {n: 0.0 for n in names}
        try:
            orch = StrategyOrchestrator(
                strategies=list(names), lookback=self.kelly_lookback,
                max_weight=self.kelly_max_weight)
            weights = np.asarray(orch.fit_from_returns(
                filled, inp.capital, {}), dtype=float)
            survivors = list(orch.strategies)
        except Exception as e:
            logger.warning("kelly_opt failed (%s); using equal weights over active pods", e)
            if not active:
                return {n: 0.0 for n in names}
            return {n: (1.0 / len(active) if n in active else 0.0) for n in names}
        raw = {n: 0.0 for n in names}
        for name, w in zip(survivors, weights):
            if name in active:
                raw[name] = float(w)
        return raw

    @staticmethod
    def _portfolio_returns(pivot: pd.DataFrame, weights: Dict[str, float],
                           nan_policy: str) -> pd.Series:
        """Weighted pod returns.

        ``fill_zero`` replicates ``fund/fund.py`` (concat + fillna(0));
        ``propagate`` replicates ``UnifiedPortfolio`` (multiply +
        ``sum(min_count=1)`` + dropna, no fabricated zero days).
        """
        if pivot.empty or not weights:
            return pd.Series(dtype=float)
        w = pd.Series(weights).reindex(pivot.columns, fill_value=0)
        if nan_policy == 'propagate':
            return pivot.multiply(w, axis=1).sum(axis=1, min_count=1).dropna()
        return (pivot.fillna(0) * w).sum(axis=1)

    @staticmethod
    def _constant_weights_frame(weights: Dict[str, float],
                                index: pd.Index):
        """Constant book weights as a frame for concentration/leverage gates."""
        if not weights or len(index) == 0:
            return None
        return pd.DataFrame(
            {name: pd.Series(w, index=index) for name, w in weights.items()})
