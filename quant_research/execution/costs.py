"""Execution cost model (Phase 3a, additive).

``CostModel`` consolidates every trading friction in one place. All
frictions default to values that reproduce the legacy
``ExecutionSimulator(commission_rate=0.001)`` exactly
(``commission_bps=10``, everything else zero, ``allow_short=False``);
see ``tests/test_ledger_parity.py``.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    """Frictions applied by ``Ledger.execute``.

    commission_bps : per-trade commission in basis points of notional.
    spread_bps : half-spread paid on market orders, in bps of mid.
    slippage_bps_per_adv : slippage in bps of mid per unit participation.
    impact_coef : sqrt-participation impact coefficient (capped at 5%).
    borrow_rate_ann : annualized borrow rate charged on short market value.
    allow_short : when False, SELL is capped at the long position
        (legacy simulator semantics); when True, excess SELL opens a short.
    max_adv_fraction : participation above this logs a warning only.
    cash_borrow_rate_ann : annualized rate on negative cash (unused in 3a).
    """
    commission_bps: float = 10.0
    spread_bps: float = 0.0
    slippage_bps_per_adv: float = 0.0
    impact_coef: float = 0.0
    borrow_rate_ann: float = 0.0
    allow_short: bool = False
    max_adv_fraction: float = 0.1
    cash_borrow_rate_ann: float = 0.0

    @classmethod
    def legacy_simulator(cls, commission_rate: float = 0.001) -> "CostModel":
        """CostModel exactly matching ``ExecutionSimulator`` semantics."""
        return cls(commission_bps=commission_rate * 1e4,
                   spread_bps=0.0, slippage_bps_per_adv=0.0,
                   impact_coef=0.0, borrow_rate_ann=0.0,
                   allow_short=False)
