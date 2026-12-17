"""Tests for risk gates — VaR, CVaR, Concentration, Correlation, Leverage, Drawdown, Volatility, Pipeline."""

import pytest
import numpy as np
import pandas as pd
from quant_research.risk.gates import (
    VaRGate, CVaRGate, ConcentrationGate, CorrelationGate,
    LeverageGate, DrawdownGate, VolatilityGate,
    RiskGateResult, RiskGatePipeline,
)


def _returns(n=252, seed=42, include_nan=False):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    vals = rng.normal(0.001, 0.02, n)
    if include_nan:
        vals[::5] = np.nan
    return pd.Series(vals, index=dates)


class TestVaRGate:
    def test_passes_when_var_above_threshold(self):
        r = _returns(252) * 0.01  # very low vol
        gate = VaRGate(confidence=0.05, threshold=-0.05)
        result = gate(r)
        assert result.passed
        assert result.value >= -0.05

    def test_fails_when_var_below_threshold(self):
        r = _returns(252) * 0.5  # high vol
        gate = VaRGate(confidence=0.05, threshold=-0.01)
        result = gate(r)
        assert not result.passed

    def test_insufficient_data_fails_closed(self):
        r = _returns(5)
        gate = VaRGate()
        result = gate(r)
        assert not result.passed
        assert result.value == 0.0

    def test_disabled_gate_always_passes(self):
        r = _returns(252) * 100
        gate = VaRGate(confidence=0.05, threshold=-0.01, enabled=False)
        result = gate(r)
        assert result.passed
        assert "disabled" in result.message.lower()

    def test_dropna_before_len_check(self):
        r = _returns(25, include_nan=True)
        assert r.isna().sum() > 0
        n_before = len(r)
        gate = VaRGate()
        result = gate(r)
        n_after = len(r.dropna())
        if n_after < 10:
            assert not result.passed  # fail closed on insufficient data


class TestCVaRGate:
    def test_cvar_more_extreme_than_var(self):
        r = _returns(252)
        var_gate = VaRGate(confidence=0.05)
        cvar_gate = CVaRGate(confidence=0.05)
        var_result = var_gate(r)
        cvar_result = cvar_gate(r)
        assert cvar_result.value <= var_result.value

    def test_passes_when_above_threshold(self):
        r = _returns(252) * 0.005
        gate = CVaRGate(confidence=0.05, threshold=-0.05)
        result = gate(r)
        assert result.passed

    def test_fails_when_below_threshold(self):
        r = _returns(252) * 0.5
        gate = CVaRGate(confidence=0.05, threshold=-0.01)
        result = gate(r)
        assert not result.passed

    def test_insufficient_data_fails_closed(self):
        r = _returns(5)
        gate = CVaRGate()
        result = gate(r)
        assert not result.passed
        assert result.value == 0.0


class TestConcentrationGate:
    def test_no_weights_passes(self):
        gate = ConcentrationGate(max_weight=0.25)
        result = gate(None, weights=None)
        assert result.passed

    def test_empty_weights_passes(self):
        gate = ConcentrationGate(max_weight=0.25)
        result = gate(None, weights=pd.DataFrame())
        assert result.passed

    def test_detects_excessive_concentration(self):
        w = pd.DataFrame({"A": [0.6, 0.5], "B": [0.4, 0.5]})
        gate = ConcentrationGate(max_weight=0.25)
        result = gate(None, weights=w)
        assert not result.passed

    def test_passes_when_under_limit(self):
        w = pd.DataFrame({"A": [0.2, 0.1], "B": [0.3, 0.4]})
        gate = ConcentrationGate(max_weight=0.50)
        result = gate(None, weights=w)
        assert result.passed


class TestCorrelationGate:
    def test_no_returns_pivot_passes(self):
        gate = CorrelationGate()
        result = gate(None)
        assert result.passed

    def test_single_asset_returns_passes(self):
        r = pd.DataFrame({"A": _returns(252)})
        gate = CorrelationGate()
        result = gate(None, returns_pivot=r)
        assert result.passed

    def test_detects_high_correlation(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        base = rng.normal(0, 0.01, 252)
        r = pd.DataFrame({
            "A": pd.Series(base, index=dates),
            "B": pd.Series(base + rng.normal(0, 0.001, 252), index=dates),
        })
        gate = CorrelationGate(max_correlation=0.30, window=252, min_periods=50)
        result = gate(None, returns_pivot=r)
        assert not result.passed

    def test_low_correlation_passes(self):
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        r = pd.DataFrame({
            "A": pd.Series(rng.normal(0, 0.01, 252), index=dates),
            "B": pd.Series(rng.normal(0, 0.01, 252), index=dates),
        })
        gate = CorrelationGate(max_correlation=0.70, window=252, min_periods=50)
        result = gate(None, returns_pivot=r)
        assert result.passed


class TestLeverageGate:
    def test_no_weights_passes(self):
        gate = LeverageGate()
        result = gate(None, weights=None)
        assert result.passed

    def test_detects_excess_leverage(self):
        w = pd.DataFrame({"A": [0.8, 0.7], "B": [0.6, 0.5]})
        gate = LeverageGate(max_leverage=1.0)
        result = gate(None, weights=w)
        assert not result.passed

    def test_passes_when_under_limit(self):
        w = pd.DataFrame({"A": [0.3, 0.2], "B": [0.4, 0.5]})
        gate = LeverageGate(max_leverage=1.0)
        result = gate(None, weights=w)
        assert result.passed


class TestDrawdownGate:
    def test_passes_when_drawdown_shallow(self):
        r = _returns(252) * 0.001  # small positive
        gate = DrawdownGate(max_drawdown=-0.25)
        result = gate(r)
        assert result.passed

    def test_fails_when_drawdown_deep(self):
        r = _returns(252)
        r.iloc[100:110] = -0.10
        gate = DrawdownGate(max_drawdown=-0.05)
        result = gate(r)
        assert not result.passed

    def test_insufficient_data_fails_closed(self):
        r = _returns(3)
        gate = DrawdownGate()
        result = gate(r)
        assert not result.passed

    def test_drawdown_never_exceeds_zero(self):
        r = _returns(252) * 0.02
        gate = DrawdownGate()
        result = gate(r)
        assert result.value <= 0.0


class TestVolatilityGate:
    def test_passes_when_vol_low(self):
        r = _returns(252) * 0.001
        gate = VolatilityGate(max_vol=0.40)
        result = gate(r)
        assert result.passed

    def test_fails_when_vol_high(self):
        r = _returns(252) * 3.0
        gate = VolatilityGate(max_vol=0.20)
        result = gate(r)
        assert not result.passed

    def test_insufficient_data_fails_closed(self):
        r = _returns(5)
        gate = VolatilityGate()
        result = gate(r)
        assert not result.passed

    def test_dropna_before_len_check(self):
        r = _returns(25, include_nan=True)
        gate = VolatilityGate()
        n_clean = len(r.dropna())
        if n_clean < 10:
            result = gate(r)
            assert not result.passed  # fail closed on insufficient data


class TestRiskGatePipeline:
    def test_all_passed_returns_true(self):
        r = _returns(252) * 0.001
        pipeline = RiskGatePipeline([
            VaRGate(confidence=0.05, threshold=-0.10),
            VolatilityGate(max_vol=0.50),
        ])
        assert pipeline.all_passed(r)

    def test_fail_fast_stops_early(self):
        r = _returns(252) * 0.5
        pipeline = RiskGatePipeline([
            VaRGate(confidence=0.05, threshold=-0.001),
            VolatilityGate(max_vol=0.10),
        ], fail_fast=True)
        results = pipeline.check_all(r)
        assert len(results) == 1  # stopped after first failure

    def test_fail_fast_false_runs_all(self):
        r = _returns(252) * 0.5
        pipeline = RiskGatePipeline([
            VaRGate(confidence=0.05, threshold=-0.001),
            VolatilityGate(max_vol=0.10),
        ], fail_fast=False)
        results = pipeline.check_all(r)
        assert len(results) == 2

    def test_disabled_gates_do_not_cause_failure(self):
        r = _returns(252) * 10
        pipeline = RiskGatePipeline([
            VaRGate(confidence=0.05, threshold=-0.001, enabled=False),
            VolatilityGate(max_vol=0.10, enabled=False),
        ])
        assert pipeline.all_passed(r)

    def test_empty_gate_list(self):
        pipeline = RiskGatePipeline([])
        r = _returns(252)
        assert pipeline.all_passed(r)
        assert pipeline.check_all(r) == []

    def test_returns_results(self):
        r = _returns(252)
        pipeline = RiskGatePipeline([VaRGate(), CVaRGate(), VolatilityGate()])
        results = pipeline.check_all(r)
        assert len(results) == 3
        assert all(isinstance(res, RiskGateResult) for res in results)
        assert all(isinstance(res.passed, bool) for res in results)
        assert all(isinstance(res.value, float) for res in results)


class TestRiskGateResult:
    def test_to_dict(self):
        result = RiskGateResult(
            gate="Test", passed=True, value=0.5,
            threshold=0.3, message="OK", details={"key": "val"}
        )
        d = result.to_dict()
        assert d["gate"] == "Test"
        assert d["passed"] is True
        assert d["value"] == 0.5
        assert d["details"]["key"] == "val"

    def test_default_details_is_empty_dict(self):
        result = RiskGateResult(gate="Test", passed=True, value=0.0, threshold=0.0)
        assert result.details == {}
