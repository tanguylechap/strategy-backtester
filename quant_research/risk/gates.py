"""Individual risk gates – each is a composable check on strategy returns/weights."""
import logging
from enum import Enum

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from ..config.constants import TRADING_DAYS
from .limits import LimitConfig

logger = logging.getLogger(__name__)


@dataclass
class RiskGateResult:
    gate: str
    passed: bool
    value: float
    threshold: float
    message: str = ""
    severity: str = "warning"
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'gate': self.gate,
            'passed': self.passed,
            'value': self.value,
            'threshold': self.threshold,
            'message': self.message,
            'severity': self.severity,
            'details': self.details,
        }


class RiskGate:
    """Base class for a composable risk gate."""

    def __init__(self, name: str, threshold: float, enabled: bool = True,
                 critical: bool = False):
        self.name = name
        self.threshold = threshold
        self.enabled = enabled
        self.critical = critical

    def check(self, returns: pd.Series, weights: Optional[pd.DataFrame] = None,
              **kwargs) -> RiskGateResult:
        raise NotImplementedError

    def _resolve_portfolio_returns(self, returns: Optional[pd.Series],
                                   weights: Optional[pd.DataFrame],
                                   returns_pivot: Optional[pd.DataFrame]) -> Optional[pd.Series]:
        """Resolve the return stream a gate should evaluate.

        When per-asset weights and an asset returns pivot are both provided,
        the true portfolio returns are the weighted sum of asset returns.
        Evaluating the gate on a different (e.g. unit-weighted) series would
        silently approve the wrong portfolio, so the weighted stream takes
        precedence whenever it can be computed with >= 10 observations.
        """
        if (weights is not None and isinstance(weights, pd.DataFrame)
                and not weights.empty
                and returns_pivot is not None and not returns_pivot.empty):
            cols = [c for c in weights.columns if c in returns_pivot.columns]
            if cols:
                w = weights[cols].reindex(returns_pivot.index).ffill().fillna(0)
                port = (returns_pivot[cols] * w).sum(axis=1, min_count=1).dropna()
                if len(port) >= 10:
                    return port
        return returns

    def __call__(self, returns: Optional[pd.Series] = None, weights: Optional[pd.DataFrame] = None,
                 **kwargs) -> RiskGateResult:
        if not self.enabled:
            return RiskGateResult(
                gate=self.name, passed=True, value=0.0,
                threshold=self.threshold, message="Gate disabled")
        result = self.check(returns, weights=weights, **kwargs)
        if not result.passed and "fail closed" in result.message.lower():
            result.severity = "critical"
        elif not result.passed and self.critical:
            result.severity = "critical"
        return result


class VaRGate(RiskGate):
    """Value-at-Risk at the given confidence level (e.g. 0.05 for 95% VaR)."""

    def __init__(self, confidence: float = 0.05, threshold: float = -0.05, enabled: bool = True):
        super().__init__(name='VaR', threshold=threshold, enabled=enabled, critical=True)
        self.confidence = confidence

    def check(self, returns: pd.Series, weights: Optional[pd.DataFrame] = None,
              **kwargs) -> RiskGateResult:
        ret = self._resolve_portfolio_returns(
            returns, weights, kwargs.get('returns_pivot')).dropna()
        if len(ret) < 10:
            # Cannot verify safety: fail closed instead of approving blindly.
            return RiskGateResult(
                gate=self.name, passed=False, value=0.0,
                threshold=self.threshold, message="Insufficient data — fail closed")

        var = float(np.percentile(ret, self.confidence * 100))
        passed = var >= self.threshold
        return RiskGateResult(
            gate=self.name, passed=passed, value=var,
            threshold=self.threshold,
            message=f"VaR({self.confidence*100:.0f}%) = {var:.4f} vs threshold {self.threshold}")


class CVaRGate(RiskGate):
    """Conditional VaR (expected shortfall) at given confidence level."""

    def __init__(self, confidence: float = 0.05, threshold: float = -0.10, enabled: bool = True):
        super().__init__(name='CVaR', threshold=threshold, enabled=enabled, critical=True)
        self.confidence = confidence

    def check(self, returns: pd.Series, weights: Optional[pd.DataFrame] = None,
              **kwargs) -> RiskGateResult:
        ret = self._resolve_portfolio_returns(
            returns, weights, kwargs.get('returns_pivot')).dropna()
        if len(ret) < 10:
            # Cannot verify safety: fail closed instead of approving blindly.
            return RiskGateResult(
                gate=self.name, passed=False, value=0.0,
                threshold=self.threshold, message="Insufficient data — fail closed")

        var = float(np.percentile(ret, self.confidence * 100))
        tail = ret[ret <= var]
        cvar = float(tail.mean()) if len(tail) > 0 else var
        passed = cvar >= self.threshold
        return RiskGateResult(
            gate=self.name, passed=passed, value=cvar,
            threshold=self.threshold,
            message=f"CVaR({self.confidence*100:.0f}%) = {cvar:.4f} vs threshold {self.threshold}")


class ConcentrationGate(RiskGate):
    """Maximum single-position concentration limit."""

    def __init__(self, max_weight: float = 0.25, enabled: bool = True):
        super().__init__(name='Concentration', threshold=max_weight, enabled=enabled)
        self.max_weight = max_weight

    def check(self, returns: pd.Series = None,
              weights: Optional[pd.DataFrame] = None, **kwargs) -> RiskGateResult:
        if weights is None or weights.empty:
            return RiskGateResult(
                gate=self.name, passed=True, value=0.0,
                threshold=self.threshold, message="No weights provided")

        max_conc = float(weights.abs().max(axis=1).max())
        passed = max_conc <= self.max_weight
        return RiskGateResult(
            gate=self.name, passed=passed, value=max_conc,
            threshold=self.max_weight,
            message=f"Max concentration = {max_conc:.4f} vs limit {self.max_weight}")


class CorrelationGate(RiskGate):
    """Maximum average correlation between positions."""

    def __init__(self, max_correlation: float = 0.70, window: int = 63,
                 min_periods: int = 20, enabled: bool = True):
        super().__init__(name='Correlation', threshold=max_correlation, enabled=enabled)
        self.window = window
        self.min_periods = min_periods

    def check(self, returns: pd.Series = None,
              weights: Optional[pd.DataFrame] = None, **kwargs) -> RiskGateResult:
        ret_pivot = kwargs.get('returns_pivot')
        if ret_pivot is None or ret_pivot.empty or ret_pivot.shape[1] < 2:
            return RiskGateResult(
                gate=self.name, passed=True, value=0.0,
                threshold=self.threshold, message="Insufficient data for correlation")

        corr = ret_pivot.rolling(self.window, min_periods=self.min_periods).corr()
        if corr.empty:
            return RiskGateResult(
                gate=self.name, passed=True, value=0.0,
                threshold=self.threshold, message="Empty correlation matrix")

        if not isinstance(corr.index, pd.MultiIndex):
            return RiskGateResult(
                gate=self.name, passed=True, value=0.0,
                threshold=self.threshold, message="Correlation result has unexpected structure")

        last_date = corr.index.get_level_values(0)[-1]
        last_corr = corr.loc[last_date]
        triu = np.triu(np.ones(last_corr.shape), k=1).astype(bool)
        vals = last_corr.values[triu]
        avg_corr = float(np.nanmean(vals)) if len(vals) > 0 else 0.0
        if np.isnan(avg_corr):
            # Correlation could not be computed: fail closed rather than
            # reporting 0.0 (which silently approves any portfolio).
            return RiskGateResult(
                gate=self.name, passed=False, value=np.nan,
                threshold=self.threshold,
                message="Correlation not computable — fail closed")

        passed = avg_corr <= self.threshold
        return RiskGateResult(
            gate=self.name, passed=passed, value=avg_corr,
            threshold=self.threshold,
            message=f"Avg correlation = {avg_corr:.4f} vs limit {self.threshold}")


class LeverageGate(RiskGate):
    """Maximum gross leverage (sum of abs weights)."""

    def __init__(self, max_leverage: float = 1.0, enabled: bool = True):
        super().__init__(name='Leverage', threshold=max_leverage, enabled=enabled)

    def check(self, returns: pd.Series = None,
              weights: Optional[pd.DataFrame] = None, **kwargs) -> RiskGateResult:
        if weights is None or weights.empty:
            return RiskGateResult(
                gate=self.name, passed=True, value=0.0,
                threshold=self.threshold, message="No weights provided")

        gross_lev = float(weights.abs().sum(axis=1).max())
        passed = gross_lev <= self.threshold
        return RiskGateResult(
            gate=self.name, passed=passed, value=gross_lev,
            threshold=self.threshold,
            message=f"Max gross leverage = {gross_lev:.2f}x vs limit {self.threshold}x")


class DrawdownGate(RiskGate):
    """Maximum drawdown threshold."""

    def __init__(self, max_drawdown: float = -0.25, enabled: bool = True):
        super().__init__(name='Drawdown', threshold=max_drawdown, enabled=enabled, critical=True)

    def check(self, returns: pd.Series, weights: Optional[pd.DataFrame] = None,
              **kwargs) -> RiskGateResult:
        ret = self._resolve_portfolio_returns(
            returns, weights, kwargs.get('returns_pivot'))
        if len(ret) < 5:
            return RiskGateResult(
                gate=self.name, passed=False, value=0.0,
                threshold=self.threshold, message="Insufficient data — fail closed")

        cum = (1 + ret).cumprod()
        peak = cum.cummax()
        dd = float((cum / peak - 1).min())
        passed = dd >= self.threshold
        return RiskGateResult(
            gate=self.name, passed=passed, value=dd,
            threshold=self.threshold,
            message=f"Max drawdown = {dd:.4f} vs threshold {self.threshold}")


class VolatilityGate(RiskGate):
    """Maximum annualized volatility."""

    def __init__(self, max_vol: float = 0.40, enabled: bool = True):
        super().__init__(name='Volatility', threshold=max_vol, enabled=enabled)

    def check(self, returns: pd.Series, weights: Optional[pd.DataFrame] = None,
              **kwargs) -> RiskGateResult:
        ret = self._resolve_portfolio_returns(
            returns, weights, kwargs.get('returns_pivot'))
        if ret is None or len(ret.dropna()) < 10:
            # Cannot verify safety: fail closed instead of approving blindly.
            return RiskGateResult(
                gate=self.name, passed=False, value=0.0,
                threshold=self.threshold, message="Insufficient data — fail closed")

        ret = ret.dropna()
        vol = float(ret.std() * np.sqrt(TRADING_DAYS))
        passed = vol <= self.threshold
        return RiskGateResult(
            gate=self.name, passed=passed, value=vol,
            threshold=self.threshold,
            message=f"Annualized vol = {vol:.4f} vs limit {self.threshold:.4f}")


class RiskGatePipeline:
    """Runs a list of risk gates sequentially, short-circuiting on failure."""

    def __init__(self, gates: List[RiskGate], fail_fast: bool = True):
        self.gates = gates
        self.fail_fast = fail_fast

    def check_all(self, returns: pd.Series,
                  weights: Optional[pd.DataFrame] = None,
                  **kwargs) -> List[RiskGateResult]:
        results = []
        for gate in self.gates:
            result = gate(returns, weights=weights, **kwargs)
            results.append(result)
            if self.fail_fast and not result.passed:
                logger.warning("Gate '%s' FAILED: %s", gate.name, result.message)
                break
        return results

    def all_passed(self, returns: pd.Series,
                   weights: Optional[pd.DataFrame] = None,
                   **kwargs) -> bool:
        return all(r.passed for r in self.check_all(returns, weights, **kwargs))

    @classmethod
    def from_limits(cls, limits: LimitConfig,
                    level: str = "fund") -> "RiskGatePipeline":
        """Build a pipeline whose thresholds come from a ``LimitConfig``.

        Only fields that exist at the requested level are mapped (there is
        e.g. no fund-level concentration field, so the fund pipeline has no
        concentration gate — documented, not defaulted):

        - strategy: VaR / CVaR (1.5x VaR) / Volatility / Drawdown /
          Leverage (``max_leverage``) / Concentration (``max_position_size``).
        - book: VaR / CVaR / Concentration (``max_concentration``) /
          Correlation (``max_correlation``) / Leverage / Drawdown / Volatility.
        - fund: VaR / CVaR / Leverage / Drawdown / Volatility.
        """
        if level == "strategy":
            lim = limits.strategy
            gates: List[RiskGate] = [
                VaRGate(threshold=lim.max_var_95),
                CVaRGate(threshold=lim.max_var_95 * 1.5),
                VolatilityGate(max_vol=lim.max_volatility),
                DrawdownGate(max_drawdown=lim.max_drawdown),
                LeverageGate(max_leverage=lim.max_leverage),
                ConcentrationGate(max_weight=lim.max_position_size),
            ]
            return cls(gates, fail_fast=True)
        if level == "book":
            lim = limits.book
            gates = [
                VaRGate(threshold=lim.max_var_95),
                CVaRGate(threshold=lim.max_var_95 * 1.5),
                ConcentrationGate(max_weight=lim.max_concentration),
                CorrelationGate(max_correlation=lim.max_correlation),
                LeverageGate(max_leverage=lim.max_leverage),
                DrawdownGate(max_drawdown=lim.max_drawdown),
                VolatilityGate(max_vol=lim.max_volatility),
            ]
            return cls(gates, fail_fast=True)
        if level == "fund":
            lim = limits.fund
            gates = [
                VaRGate(threshold=lim.max_var_95),
                CVaRGate(threshold=lim.max_var_95 * 1.5),
                LeverageGate(max_leverage=lim.max_leverage),
                DrawdownGate(max_drawdown=lim.max_drawdown),
                VolatilityGate(max_vol=lim.max_volatility),
            ]
            return cls(gates, fail_fast=False)
        raise ValueError(f"Unknown limit level: {level!r}")

    def pre_trade(self, returns: Optional[pd.Series],
                  weights: Optional[pd.DataFrame] = None,
                  returns_pivot: Optional[pd.DataFrame] = None,
                  min_scale: float = 0.2,
                  **kwargs) -> "PreTradeResult":
        """Central-desk decision: PASS (scale 1), SCALE (0,1) or REJECT (0).

        - Any Drawdown / VaR / CVaR failure, or any fail-closed gate
          (insufficient data), vetoes the trade -> REJECT.
        - Warning-gate failures (volatility / leverage / concentration /
          correlation) scale exposure by the most conservative
          ``threshold / value`` factor, floored at ``min_scale``.
        - Empty or missing return streams fail closed -> REJECT.
        """
        results = []
        if returns is None or len(returns) == 0:
            results.append(RiskGateResult(
                gate="DataAvailability", passed=False, value=0.0,
                threshold=1.0, message="No returns — fail closed",
                severity="critical"))
        else:
            for gate in self.gates:
                results.append(gate(returns, weights=weights,
                                    returns_pivot=returns_pivot, **kwargs))

        failed = [r for r in results if not r.passed]
        critical = [r for r in failed if r.severity == "critical"]
        if critical:
            names = ", ".join(r.gate for r in critical)
            return PreTradeResult(
                decision=PreTradeDecision.REJECT, scale=0.0,
                gate_results=results,
                action=f"REJECT: {names} — hold cash")
        if not failed:
            return PreTradeResult(
                decision=PreTradeDecision.PASS, scale=1.0,
                gate_results=results,
                action=f"PASS: all {len(results)} gates")
        scale = 1.0
        for r in failed:
            try:
                value = float(r.value)
            except (TypeError, ValueError):
                value = 0.0
            if value > 0 and r.threshold > 0:
                scale = min(scale, r.threshold / value)
        scale = max(min_scale, min(1.0, scale))
        names = ", ".join(r.gate for r in failed)
        return PreTradeResult(
            decision=PreTradeDecision.SCALE, scale=scale,
            gate_results=results,
            action=f"SCALE {scale:.2f}: {names}")


class PreTradeDecision(Enum):
    """Central-desk verdict."""
    PASS = "PASS"
    SCALE = "SCALE"
    REJECT = "REJECT"


@dataclass
class PreTradeResult:
    """Outcome of ``RiskGatePipeline.pre_trade``.

    scale : 1.0 for PASS, (0, 1) for SCALE, 0.0 for REJECT.
    """
    decision: PreTradeDecision
    scale: float
    gate_results: List[RiskGateResult] = field(default_factory=list)
    action: str = ""

    @property
    def proceed(self) -> bool:
        """True unless the desk vetoed the trade."""
        return self.decision in (PreTradeDecision.PASS, PreTradeDecision.SCALE)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'decision': self.decision.value,
            'scale': self.scale,
            'action': self.action,
            'gate_results': [r.to_dict() for r in self.gate_results],
        }
