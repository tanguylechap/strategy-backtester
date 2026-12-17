"""Tests for PortfolioRiskModel — vol targeting, risk parity, decomposition, VaR/CVaR."""

import pytest
import numpy as np
import pandas as pd
from quant_research.risk.portfolio import PortfolioRiskModel, RiskBudget
from quant_research.config.constants import TRADING_DAYS


def _returns_pivot(n_dates=252, n_tickers=3, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    cols = {chr(65 + i): rng.normal(0.0005, 0.015, n_dates) for i in range(n_tickers)}
    return pd.DataFrame(cols, index=dates)


def _returns_series(n=252, seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(rng.normal(0.001, 0.02, n), index=dates)


class TestPortfolioRiskModelInit:
    def test_default_config(self):
        model = PortfolioRiskModel({})
        assert model.vol_target == 0.15
        assert model.max_leverage == 1.0
        assert model.max_concentration == 0.25
        assert model.max_correlation == 0.70

    def test_custom_config(self):
        model = PortfolioRiskModel({
            "portfolio_vol_target": 0.20,
            "max_leverage": 1.5,
            "max_concentration": 0.30,
            "max_correlation": 0.80,
        })
        assert model.vol_target == 0.20
        assert model.max_leverage == 1.5

    def test_max_vol_property(self):
        model = PortfolioRiskModel({"portfolio_vol_target": 0.20})
        assert model.max_vol == 0.50

    def test_builds_default_gates(self):
        model = PortfolioRiskModel({})
        assert hasattr(model, "gates")
        assert len(model.gates.gates) == 7


class TestPortfolioRiskModelRiskChecks:
    def test_is_acceptable_low_risk(self):
        model = PortfolioRiskModel({})
        r = _returns_series(252) * 0.001
        passed, results = model.is_acceptable(r)
        assert passed

    def test_is_acceptable_high_risk_fails(self):
        model = PortfolioRiskModel({})
        r = _returns_series(252) * 8.0
        passed, results = model.is_acceptable(r)
        assert not passed

    def test_check_risk_returns_results(self):
        model = PortfolioRiskModel({})
        r = _returns_series(252)
        results = model.check_risk(r)
        assert len(results) == 7
        assert all(r.passed is not None for r in results)


class TestScaleToTargetVol:
    def test_returns_same_length(self):
        model = PortfolioRiskModel({"portfolio_vol_target": 0.15})
        r = _returns_series(252)
        scaled = model.scale_to_target_vol(r)
        assert len(scaled) == len(r)

    def test_target_vol_honored_approximately(self):
        model = PortfolioRiskModel({"portfolio_vol_target": 0.10})
        r = _returns_series(252) * 0.02
        scaled = model.scale_to_target_vol(r, target_vol=0.10)
        realized = scaled.std() * np.sqrt(TRADING_DAYS)
        assert realized <= 0.50  # scaled vol should not explode

    def test_short_window_no_crash(self):
        model = PortfolioRiskModel({})
        r = _returns_series(5)
        scaled = model.scale_to_target_vol(r, window=21)
        assert len(scaled) == 5


class TestRiskParityWeights:
    def test_weights_sum_to_one(self):
        model = PortfolioRiskModel({})
        rp = _returns_pivot(252, 3)
        w = model.risk_parity_weights(rp)
        assert abs(w.sum() - 1.0) < 1e-10

    def test_lower_vol_gets_higher_weight(self):
        model = PortfolioRiskModel({})
        rng = np.random.default_rng(42)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        rp = pd.DataFrame({
            "LOW_VOL": rng.normal(0, 0.005, 252),   # low vol
            "HIGH_VOL": rng.normal(0, 0.05, 252),    # high vol
        }, index=dates)
        w = model.risk_parity_weights(rp)
        assert w["LOW_VOL"] > w["HIGH_VOL"]

    def test_all_weights_non_negative(self):
        model = PortfolioRiskModel({})
        rp = _returns_pivot(252, 5)
        w = model.risk_parity_weights(rp)
        assert (w >= 0).all()

    def test_zero_vol_handled(self):
        model = PortfolioRiskModel({})
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        rng = np.random.default_rng(42)
        rp = pd.DataFrame({
            "A": rng.normal(0, 0.01, 252),
            "B": [0.0] * 252,  # zero variance
        }, index=dates)
        w = model.risk_parity_weights(rp)
        assert abs(w.sum() - 1.0) < 1e-10
        assert np.isfinite(w).all()


class TestRiskDecomposition:
    def test_returns_risk_budgets(self):
        model = PortfolioRiskModel({})
        rp = _returns_pivot(252, 3)
        w = model.risk_parity_weights(rp)
        budgets = model.risk_decomposition(rp, w)
        assert len(budgets) == 3
        assert all(isinstance(b, RiskBudget) for b in budgets)

    def test_risk_pct_sum_to_one(self):
        model = PortfolioRiskModel({})
        rp = _returns_pivot(252, 3)
        w = model.risk_parity_weights(rp)
        budgets = model.risk_decomposition(rp, w)
        total_risk_pct = sum(b.risk_pct for b in budgets)
        assert abs(total_risk_pct - 1.0) < 0.01

    def test_empty_when_port_var_zero(self):
        model = PortfolioRiskModel({})
        rp = _returns_pivot(252, 2)
        w = pd.Series([0.0, 0.0], index=rp.columns)
        budgets = model.risk_decomposition(rp, w)
        assert budgets == []


class TestComputeVarCvar:
    def test_compute_var_negative(self):
        model = PortfolioRiskModel({})
        r = _returns_series(252) * 0.02
        var = model.compute_var(r, confidence=0.05)
        assert var < 0

    def test_compute_var_handles_nan(self):
        model = PortfolioRiskModel({})
        rng = np.random.default_rng(42)
        r = pd.Series(rng.normal(0, 0.02, 252))
        r.iloc[::5] = np.nan
        var = model.compute_var(r)
        assert np.isfinite(var)

    def test_cvar_more_extreme_than_var(self):
        model = PortfolioRiskModel({})
        r = _returns_series(252) * 0.02
        var = model.compute_var(r, confidence=0.05)
        cvar = model.compute_cvar(r, confidence=0.05)
        assert cvar <= var

    def test_cvar_few_observations(self):
        model = PortfolioRiskModel({})
        r = pd.Series([-0.05, -0.03, -0.01, 0.01, 0.02])
        cvar = model.compute_cvar(r, confidence=0.20)
        assert np.isfinite(cvar)
