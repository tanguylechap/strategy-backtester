"""T5 regression tests — correctness fixes from the deep audit.

Each test locks one audited flaw (see /tmp/opencode/audit{1..4}_report.md).
Naming: T5-<finding-id> (H=HIGH, M=MEDIUM, L=LOW) from the consolidated list.
"""
import warnings

import numpy as np
import pandas as pd
import pytest


# ---------------------------------------------------------------------------
# Batch A — Kelly weight core (H1, H2, M1, M2, M6, L14)
# ---------------------------------------------------------------------------

def _kelly_fit(n_strats, mu_vals, max_weight, allow_short=True, n_dates=252,
               seed=42, lookback=63):
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2020-01-01", periods=n_dates, freq="B")
    cols = {}
    for i, mu in enumerate(mu_vals):
        cols[f"s{i}"] = rng.normal(mu, 0.01, n_dates)
    r = pd.DataFrame(cols, index=dates)
    from quant_research.strategies.orchestrator import StrategyOrchestrator
    o = StrategyOrchestrator(strategies=list(cols), lookback=lookback,
                             max_weight=max_weight, allow_short=allow_short)
    return o.fit_from_returns(r, 1e6, {})


class TestT5Kelly:
    def test_h1_shorts_keep_net_sum_one(self):
        """H1: gross-cap must not break sum(w)==1 when shorts exist."""
        w = _kelly_fit(4, [0.0005, 0.0005, 0.0005, -0.0005], 1.0, allow_short=True)
        assert abs(w.sum() - 1.0) <= 1e-6

    def test_m1_negative_edge_not_overweighted(self):
        """M1: dollar-neutral Kelly must short the negative-edge strategy."""
        w = _kelly_fit(2, [-0.001, 0.001], 1.0, allow_short=True)
        # With a diagonal-ish realised covariance the closed-form guard must
        # not hand the negative-edge strategy a (near-)equal long weight.
        assert w[0] < w[1]
        assert w[0] <= 0.0 + 1e-6 or w[0] < 0.5

    def test_m1_dollar_neutral_guard_shorts_negative_edge(self):
        """M1 (deterministic): exact diagonal cov -> [-0.5, +0.5] pattern."""
        from quant_research.strategies.orchestrator import StrategyOrchestrator
        o = StrategyOrchestrator(strategies=["a", "b"], lookback=63,
                                 max_weight=1.0, allow_short=True)
        w = o._compute_kelly_weights(
            np.array([-0.001, 0.001]),
            np.diag([1e-4, 1e-4]), 2, -1.0, 1.0)
        assert w[0] < 0 and w[1] > 0
        assert abs(w[0]) == pytest.approx(0.5, abs=1e-6)
        assert abs(w[1]) == pytest.approx(0.5, abs=1e-6)
        assert abs(w.sum()) < 1e-6  # dollar-neutral by construction

    def test_h2_no_negative_sum_inversion(self):
        """H2c: bounded n==2 must never produce a net-short composite."""
        from quant_research.strategies.orchestrator import StrategyOrchestrator
        o = StrategyOrchestrator(strategies=["a", "b"], lookback=63,
                                 max_weight=1.0, allow_short=True)
        w = o._compute_kelly_weights(
            np.array([-0.001, 0.001]),
            np.diag([1e-4, 1e-4]), 2, -1.0, 1.0)
        # Old clip path produced [0.5, 0.5] or [0,0]; the resolved Kelly
        # pattern must keep the positive-edge strategy long.
        assert w[1] >= 0.0

    def test_h2b_tight_bounds_warn_and_stay_feasible(self):
        """H2b: long-only n==2 at cap 0.4 -> capped, sum<1, documented."""
        w = _kelly_fit(2, [0.001, -0.0001], 0.4, allow_short=False)
        assert np.all(w <= 0.4 + 1e-10)
        assert np.all(w >= 0.0)
        assert w.sum() <= 0.8 + 1e-6

    def test_m2_infeasible_long_only_respects_max_weight(self):
        """M2: n*max_weight<1 fallback must never exceed the cap."""
        w = _kelly_fit(6, [0.0005] * 6, 0.15, allow_short=False)
        assert np.all(w <= 0.15 + 1e-10)
        assert w.sum() == pytest.approx(0.9, abs=1e-10)

    def test_m6_fit_warns_deprecated(self):
        """M6: in-sample fit()/composite_returns() warn loudly."""
        from quant_research.strategies.orchestrator import StrategyOrchestrator

        class _StubBacktester:
            def _run_strategy_portfolio(self, *a, **k):
                raise ValueError("stub")

        o = StrategyOrchestrator(strategies=["a"], lookback=63, max_weight=1.0)
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            with pytest.raises(ValueError):
                o.fit(_StubBacktester(), {}, 1e6, {})
        assert any(issubclass(r.category, DeprecationWarning) for r in rec)

    def test_l14_degenerate_vol_objective_finite(self):
        """L14: zero-risk objective must not produce NaN weights."""
        rng = np.random.default_rng(1)
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        r = pd.DataFrame({
            "a": rng.normal(0.0005, 0.01, 252),
            "b": rng.normal(0.0005, 0.01, 252),
        }, index=dates)
        from quant_research.strategies.orchestrator import StrategyOrchestrator
        o = StrategyOrchestrator(strategies=["a", "b"], lookback=63,
                                 max_weight=1.0, allow_short=False)
        w = o.fit_from_returns(r, 1e6, {})
        assert np.isfinite(w).all()


# ---------------------------------------------------------------------------
# Batch B — allocator/overlay dead controls (M3, M4, M5)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def _allocator_results():
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=400, freq="B")
    return {
        "A": {"returns": pd.Series(rng.normal(0.0005, 0.008, 400), index=dates)},
        "B": {"returns": pd.Series(rng.normal(0.0003, 0.015, 400), index=dates)},
        "C": {"returns": pd.Series(rng.normal(0.0002, 0.020, 400), index=dates)},
    }


class TestT5Allocator:
    def test_m4_target_vol_scales_exposure(self, _allocator_results):
        """M4: risk_parity target_vol must actually scale exposure."""
        from quant_research.strategies.multi_strategy.allocator import CapitalAllocator
        alloc = CapitalAllocator()
        lo = alloc.allocate(_allocator_results, 1e6, method="risk_parity",
                            target_vol=0.05)
        hi = alloc.allocate(_allocator_results, 1e6, method="risk_parity",
                            target_vol=0.30)
        s_lo = sum(lo.weights.values())
        s_hi = sum(hi.weights.values())
        assert s_lo < s_hi
        assert s_lo < 1.0  # lower target -> more cash
        assert s_hi > 1.0  # higher target -> leverage

    def test_m4_inverse_vol_normalises(self, _allocator_results):
        """M4: pure inverse volatility (no target) still sums to 1."""
        from quant_research.strategies.multi_strategy.allocator import CapitalAllocator
        alloc = CapitalAllocator()
        w = alloc.allocate(_allocator_results, 1e6, method="inverse_volatility")
        assert sum(w.weights.values()) == pytest.approx(1.0, abs=1e-6)

    def test_m3_kelly_fraction_controls_exposure(self, _allocator_results):
        """M3: kelly_fraction must scale total exposure after normalisation."""
        from quant_research.strategies.multi_strategy.allocator import CapitalAllocator
        alloc = CapitalAllocator()
        k02 = alloc.allocate(_allocator_results, 1e6, method="kelly_criterion",
                             kelly_fraction=0.2)
        k08 = alloc.allocate(_allocator_results, 1e6, method="kelly_criterion",
                             kelly_fraction=0.8)
        assert sum(k02.weights.values()) == pytest.approx(0.2, abs=1e-6)
        assert sum(k08.weights.values()) == pytest.approx(0.8, abs=1e-6)

    def test_m5_overlay_vol_target_survives(self, _allocator_results):
        """M5: overlay vol-target scaling must not be renormalised away."""
        from quant_research.strategies.multi_strategy.risk_overlay import RiskOverlay
        port = (0.5 * _allocator_results["A"]["returns"]
                + 0.3 * _allocator_results["B"]["returns"]
                + 0.2 * _allocator_results["C"]["returns"])
        overlay = RiskOverlay()
        res = overlay.apply(
            port, {"A": 0.6, "B": 0.4},
            {"A": _allocator_results["A"]["returns"],
             "B": _allocator_results["B"]["returns"]},
            vol_target=0.05)
        w_sum = sum(res.adjusted_weights.values())
        assert w_sum < 1.0  # exposure reduced, not renormalised to 1
        assert res.adjusted_weights["A"] < 0.6
        assert res.adjusted_weights["B"] < 0.4

    def test_m5_overlay_no_control_keeps_sum_one(self, _allocator_results):
        """M5: without exposure controls the overlay still normalises."""
        from quant_research.strategies.multi_strategy.risk_overlay import RiskOverlay
        port = (0.5 * _allocator_results["A"]["returns"]
                + 0.3 * _allocator_results["B"]["returns"]
                + 0.2 * _allocator_results["C"]["returns"])
        overlay = RiskOverlay()
        res = overlay.apply(
            port, {"A": 0.6, "B": 0.4},
            {"A": _allocator_results["A"]["returns"],
             "B": _allocator_results["B"]["returns"]},
            vol_target=0.50, drawdown_reduce_threshold=-0.99)
        assert sum(res.adjusted_weights.values()) == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Batch C — fund reporting (M7 recovery date, M9 monthly labels)
# ---------------------------------------------------------------------------

class TestT5FundReporting:
    def test_m7_recovery_from_pre_drawdown_peak(self):
        """M7: recovery date is the peak-before-drawdown being re-reached."""
        from quant_research.fund.reporting import FundReporter
        dates = pd.date_range("2024-01-02", periods=80, freq="B")
        r = pd.Series(np.full(80, 0.01), index=dates)
        r.iloc[30] = -0.05
        r.iloc[31:] = 0.01
        dd = FundReporter().generate_drawdown_analysis(r)
        cum = (1 + r).cumprod()
        trough = ((cum - cum.expanding().max()) / cum.expanding().max()).idxmin()
        peak_val = cum.loc[:trough].max()
        truth = cum[cum.index > trough]
        truth = truth[truth >= peak_val].index[0]
        assert dd["recovery_date"] == truth
        assert dd["max_drawdown_date"] == trough

    def test_m7_no_recovery_when_still_underwater(self):
        """M7: recovery_date is None while still below the pre-drawdown peak."""
        from quant_research.fund.reporting import FundReporter
        dates = pd.date_range("2024-01-02", periods=50, freq="B")
        r = pd.Series(np.full(50, 0.01), index=dates)
        r.iloc[30] = -0.18  # too deep to recover in remaining 19 days
        r.iloc[31:] = 0.01
        dd = FundReporter().generate_drawdown_analysis(r)
        assert dd["recovery_date"] is None

    def test_m9_monthly_labels_by_calendar_month(self):
        """M9: month columns labelled by calendar month number, and
        resampling must work on pandas >= 2.2 ('ME' frequency)."""
        from quant_research.fund.reporting import FundReporter
        r = pd.Series(np.full(200, 0.001),
                      index=pd.date_range("2024-03-01", periods=200, freq="B"))
        m = FundReporter().generate_monthly_returns(r)
        assert list(m.columns)[:2] == ["Mar", "Apr"]  # not ["Jan", "Feb"]


# ---------------------------------------------------------------------------
# Batch D — risk module (M8, M10, M11, L4)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def _risk_pivot():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2023-01-01", periods=260, freq="B")
    return pd.DataFrame({
        "A": rng.normal(0.001, 0.01, 260),
        "B": rng.normal(0.001, 0.015, 260),
        "C": rng.normal(0.001, 0.02, 260),
        "D": rng.normal(0.001, 0.012, 260),
    }, index=dates)


class TestT5RiskPortfolio:
    def test_m8_risk_decomposition_aligned(self, _risk_pivot):
        """M8: decomposition must use weights aligned to the covariance
        index; risk contributions must sum to portfolio variance share."""
        from quant_research.risk.portfolio import PortfolioRiskModel
        w = pd.Series({"A": 0.6, "B": 0.4})
        bud = PortfolioRiskModel({}).risk_decomposition(_risk_pivot, w)
        assert [b.ticker for b in bud] == list(_risk_pivot.columns)
        assert sum(b.risk_pct for b in bud) == pytest.approx(1.0, abs=1e-6)
        for b in bud:
            assert np.isfinite(b.vol_contrib)

    def test_m10_benchmark_corr_no_phantom(self):
        """M10: benchmark correlation must not zero-fill dates; disjoint
        series must not produce a fabricated breach."""
        from quant_research.risk.fund_risk import FundRiskManager
        rng = np.random.default_rng(3)
        port = pd.Series(rng.normal(0.001, 0.01, 100),
                         index=pd.date_range("2023-01-01", periods=100, freq="B"))
        m = FundRiskManager()
        r = m.check({"b": port}, {"b": 1.0},
                    benchmark_returns=pd.Series(
                        rng.normal(0.001, 0.01, 100),
                        index=pd.date_range("2020-01-01", periods=100, freq="B")))
        assert "correlation_with_benchmark" not in [b.metric for b in r.breaches]
        r2 = m.check({"b": port}, {"b": 1.0}, benchmark_returns=port)
        assert "correlation_with_benchmark" in [b.metric for b in r2.breaches]

    def test_m11_gates_use_weighted_portfolio(self, _risk_pivot):
        """M11: VaR/CVaR/Vol/Drawdown gates must evaluate the weighted
        portfolio stream when weights + returns_pivot are provided."""
        from quant_research.risk.gates import (VaRGate, CVaRGate,
                                               VolatilityGate, DrawdownGate)
        rng = np.random.default_rng(3)
        dates = _risk_pivot.index
        benign = pd.Series(rng.normal(0.0001, 0.001, len(dates)), index=dates)
        lev = pd.DataFrame({c: 2.0 for c in _risk_pivot.columns}, index=dates)
        assert VaRGate(threshold=-0.02)(benign, weights=lev,
                                        returns_pivot=_risk_pivot).passed is False
        assert CVaRGate(threshold=-0.03)(benign, weights=lev,
                                         returns_pivot=_risk_pivot).passed is False
        assert VolatilityGate(max_vol=0.10)(benign, weights=lev,
                                            returns_pivot=_risk_pivot).passed is False
        assert DrawdownGate(max_drawdown=-0.10)(benign, weights=lev,
                                                returns_pivot=_risk_pivot).passed is False
        assert VaRGate(threshold=-0.02)(benign).passed is True

    def test_l4_drawdown_duration_trading_days(self):
        """L4: drawdown duration counts trading days, not calendar days."""
        from quant_research.analytics.engine import AnalyticsEngine
        dates = pd.date_range("2024-01-01", periods=30, freq="B")
        r = pd.Series(0.001, index=dates)
        r.iloc[5:15] = -0.01  # 10-day drawdown including a weekend gap
        r.iloc[15] = 0.12     # full recovery on bar 15
        stats = AnalyticsEngine.calculate_metrics(r, (1 + r).cumprod())
        # 10 bars (Jan 8 -> Jan 22) = 14 calendar days; the duration must
        # count trading days, so it cannot exceed 10.
        assert stats["max_drawdown_duration"] <= 10


# ---------------------------------------------------------------------------
# Batch E — validation module (M12, M13, M14, M15, M16, L5)
# ---------------------------------------------------------------------------

class TestT5Validation:
    def test_m16_dsr_cf_term_reference(self):
        """M16: DSR Cornish-Fisher z_hat must match the Bailey & Lopez de
        Prado reference: +kappa/24*(z^3-3z), NOT +(kappa-3*gamma^2)/24."""
        from scipy.stats import norm
        from quant_research.validation.dsr import DSRAnalyzer
        z = norm.ppf(1 - 0.05 / 1.0)
        gamma, kappa = 0.8, 3.0
        sr = 0.05 / np.sqrt(252)
        n_obs = 252 * 3
        z_cf = (z + (gamma / 6.0) * (z ** 2 - 1) + (kappa / 24.0) * (z ** 3 - 3 * z)
                - (gamma ** 2 / 36.0) * (2 * z ** 3 - 5 * z))
        expected = (sr * np.sqrt(n_obs - 1) - z_cf) / np.sqrt(
            1 - gamma * sr + (kappa + 2) / 4.0 * sr ** 2)
        got = DSRAnalyzer({}).compute_dsr(0.05, n_obs, 1,
                                          skewness=gamma, kurtosis=kappa)
        assert got.dsr == pytest.approx(expected, abs=1e-6)

    def test_m16_engine_dsr_parity(self):
        from quant_research.analytics.engine import AnalyticsEngine
        from quant_research.validation.dsr import DSRAnalyzer
        v = DSRAnalyzer({}).compute_dsr(1.0, 252 * 5, 1)
        assert AnalyticsEngine.deflated_sharpe_ratio(1.0, 252 * 5,
                                                     n_trials=1) == pytest.approx(v.dsr, abs=1e-9)

    def test_l5_pbo_bootstrap_deterministic(self):
        """L5: PBO bootstrap CI must be seeded/reproducible."""
        from quant_research.validation.pbo import PBOAnalyzer
        rng = np.random.default_rng(7)
        n_combos, n_paths = 4, 30
        is_metrics = rng.normal(0, 1, (n_combos, n_paths))
        paths = [{"metrics": {"oos_metrics": {i: rng.normal(0, 1)
                                              for i in range(n_combos)}}}
                 for _ in range(n_paths)]
        pbo = PBOAnalyzer({'bootstrap_samples': 200})
        r1 = pbo.compute_pbo(paths, is_metrics)
        r2 = pbo.compute_pbo(paths, is_metrics)
        assert r1.pbo_ci == r2.pbo_ci

    def test_m14_pbo_fails_closed_no_grid(self):
        """M14: with n_trials >= 2 PBO must fail closed (no fabricated
        metric matrix), while the report still carries the pbo key."""
        from quant_research.validation.runner import ValidationRunner
        runner = ValidationRunner({'default_level': 2})
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        rng = np.random.default_rng(42)
        data = pd.DataFrame({
            'Returns': rng.normal(0.001, 0.02, 252),
            'Adj Close': 100 + np.cumsum(rng.normal(0, 1, 252)),
            'Volume': rng.integers(1_000_000, 10_000_000, 252),
        }, index=dates)

        def strategy_fn(data, params):
            rng2 = np.random.default_rng(1)
            rets = pd.Series(rng2.normal(0.001, 0.02, len(data)),
                             index=data.index)
            return {'returns': rets, 'equity_curve': (1 + rets).cumprod(),
                    'signals': pd.Series(rng2.normal(0, 1, len(data)),
                                         index=data.index)}

        report = runner.validate('t', strategy_fn, data, {'n_trials': 3})
        pbo = report.level_2['pbo']
        assert pbo['passes'] is False
        assert 'error' in pbo
        assert 'pbo' in pbo

    def test_m13_cpcv_no_fresh_oos_predictor_fails_closed(self):
        """M13: without a fitted oos_predict hook, the CPCV test fold must
        not replay training signals — the path is skipped (0 paths)."""
        from quant_research.validation.runner import ValidationRunner
        runner = ValidationRunner({'default_level': 2})
        dates = pd.date_range("2020-01-01", periods=700, freq="B")
        rng = np.random.default_rng(42)
        data = pd.DataFrame({
            'Returns': rng.normal(0.001, 0.02, 700),
            'Adj Close': 100 + np.cumsum(rng.normal(0, 1, 700)),
            'Volume': rng.integers(1_000_000, 10_000_000, 700),
        }, index=dates)

        def strategy_fn(data, params):
            rng2 = np.random.default_rng(1)
            rets = pd.Series(rng2.normal(0.001, 0.02, len(data)),
                             index=data.index)
            return {'returns': rets, 'equity_curve': (1 + rets).cumprod(),
                    'signals': pd.Series(rng2.normal(0, 1, len(data)),
                                         index=data.index)}

        report = runner.validate('t', strategy_fn, data, {})
        cpcv = report.level_2['cpcv']
        assert cpcv.get('paths', 0) == 0

    def test_m13_cpcv_fresh_oos_predictor_used(self):
        """M13: when the fitted model exposes oos_predict, the test fold is
        evaluated on the fresh OOS signals it produces."""
        from quant_research.validation.runner import ValidationRunner
        runner = ValidationRunner({'default_level': 2})
        dates = pd.date_range("2020-01-01", periods=700, freq="B")
        rng = np.random.default_rng(42)
        data = pd.DataFrame({
            'Returns': rng.normal(0.001, 0.02, 700),
            'Adj Close': 100 + np.cumsum(rng.normal(0, 1, 700)),
            'Volume': rng.integers(1_000_000, 10_000_000, 700),
        }, index=dates)

        def strategy_fn(data, params):
            rng2 = np.random.default_rng(1)
            rets = pd.Series(rng2.normal(0.001, 0.02, len(data)),
                             index=data.index)
            res = {'returns': rets, 'equity_curve': (1 + rets).cumprod()}
            if params.get('phase') == 'train':
                res['fitted_params'] = {
                    'phase': 'test',
                    'oos_predict': lambda d: pd.Series(
                        np.sign(rng2.normal(0, 1, len(d))), index=d.index),
                }
            return res

        report = runner.validate('t', strategy_fn, data,
                                 {'phase': 'train', 'n_trials': 1})
        cpcv = report.level_2['cpcv']
        assert cpcv.get('paths', 0) > 0

    def test_m12_purge_scales_with_forward_days(self, monkeypatch):
        """M12: walk-forward purge/embargo must grow with the label horizon."""
        from quant_research.alpha.ranking_generator import RankingAlphaGenerator
        gen = RankingAlphaGenerator()
        captured = {}
        def fake_wf(self_, features, target, train_window, test_window,
                    purge_window, embargo_window):
            captured['purge'] = purge_window
            captured['embargo'] = embargo_window
            return pd.Series(dtype=float)
        monkeypatch.setattr(RankingAlphaGenerator,
                            'walk_forward_fit_predict', fake_wf)
        dates = pd.date_range("2020-01-01", periods=600, freq="B")
        idx = pd.MultiIndex.from_product([dates, ['A', 'B']],
                                         names=['date', 'ticker'])
        feats = pd.DataFrame({'x': np.random.default_rng(1).normal(0, 1, len(idx))},
                             index=idx)
        # monkeypatch the heavy feature prep
        monkeypatch.setattr(gen, 'prepare_cross_sectional_features',
                            lambda *a, **k: feats)
        def fake_target(dd, fwd):
            gen.forward_days = fwd
            return pd.Series(0.0, index=idx)
        monkeypatch.setattr(gen, 'prepare_ranking_target', fake_target)
        gen.generate_scores({}, forward_days=21)
        assert captured['purge'] >= 21
        assert captured['embargo'] >= 21


# ---------------------------------------------------------------------------
# Batch F — features (M17 no fabricated factor zeros, L2 naming)
# ---------------------------------------------------------------------------

class TestT5Features:
    def test_m17_no_fabricated_factor_zeros(self):
        """M17: before factor coverage, beta/fmom/fexp must be NaN, not 0."""
        from quant_research.data.features import FeatureEngineer
        dates = pd.date_range("2023-01-01", periods=60, freq="B")
        df = pd.DataFrame(
            {"Returns": np.random.default_rng(1).normal(0.001, 0.01, 60)},
            index=dates)
        factors = pd.DataFrame(
            {"mkt_rf": np.random.default_rng(2).normal(0.0005, 0.008, 40)},
            index=dates[20:])
        out = df.copy()
        FeatureEngineer().add_technical_features(out, factors=factors)
        pre = out["beta_Mkt_RF"].notna().iloc[:20]
        assert not pre.any()  # zero filled rows would be non-NaN

    def test_l2_feature_names_match_ml_generator(self):
        """L2: FF factor feature names must match the ml_generator set
        (beta_Mkt_RF ...), so the ML pipeline actually consumes them."""
        from quant_research.data.features import FeatureEngineer
        dates = pd.date_range("2023-01-01", periods=200, freq="B")
        df = pd.DataFrame(
            {"Returns": np.random.default_rng(1).normal(0.001, 0.01, 200)},
            index=dates)
        factors = pd.DataFrame(
            {"mkt_rf": np.random.default_rng(2).normal(0.0005, 0.008, 200),
             "smb": np.random.default_rng(3).normal(0.0003, 0.01, 200),
             "hml": np.random.default_rng(4).normal(0.0002, 0.01, 200)},
            index=dates)
        out = df.copy()
        FeatureEngineer().add_technical_features(out, factors=factors)
        for col in ["beta_Mkt_RF", "fmom_Mkt_RF", "fexp_Mkt_RF",
                    "beta_SMB", "fmom_SMB", "fexp_SMB",
                    "beta_HML", "fmom_HML", "fexp_HML"]:
            assert col in out.columns
        assert "beta_mkt_rf" not in out.columns


# ---------------------------------------------------------------------------
# Batch G — optimisation + runner + engine (H3, L6, L1, M18)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def _wf_data():
    rng = np.random.default_rng(1)
    dates = pd.date_range("2020-01-01", periods=800, freq="B")
    return pd.DataFrame({
        "Returns": rng.normal(0.001, 0.02, 800),
        "Open": 100.0, "High": 100.5, "Low": 99.5, "Close": 100.0,
        "Adj Close": 100 + np.cumsum(rng.normal(0, 1, 800)),
        "Volume": 1e6, "Log_Returns": rng.normal(0.001, 0.02, 800),
    }, index=dates)


class TestT5Optimisation:
    @staticmethod
    def _kw():
        return dict(strategy="Moving Average Crossover",
                    param_ranges={"p1_min": 5, "p1_max": 6, "p1_step": 1,
                                  "p2_min": 20, "p2_max": 21, "p2_step": 1},
                    indicators=["SMA"], macd_ind_fast=12, macd_ind_slow=26,
                    macd_ind_signal=9, bb_ind_period=20, bb_ind_std=2.0,
                    max_return_cap=1.0, capital=1e5, commission=0.001,
                    slippage=0.0, rf_rate=0.02, benchmark_returns=None,
                    opt_metric="Sharpe Ratio")

    def test_h3_cache_keyed_by_window(self, _wf_data):
        """H3: grid-search indicator cache must not leak across windows."""
        from quant_research.backtesting.optimisation import OptimisationRunner
        oe = OptimisationRunner()
        kw = self._kw()
        r1 = oe.grid_search_ticker(_wf_data, **kw)
        r2 = oe.grid_search_ticker(_wf_data.iloc[100:].copy(), **kw)
        assert bool(r1 and r2 and r1 != r2)
        r3 = oe.grid_search_ticker(_wf_data, **kw)
        assert r1 == r3

    def test_l6_partial_benchmark_not_zero_filled(self, _wf_data):
        """L6: benchmark gaps must produce NaN (no fabricated 0% days) so
        relative metrics honestly differ from the fully-covered case."""
        from quant_research.backtesting.optimisation import OptimisationRunner
        rng = np.random.default_rng(1)
        bench_full = pd.Series(rng.normal(0.0005, 0.01, 800), index=_wf_data.index)
        bench_partial = bench_full.loc["2021-06-01":]
        kw = self._kw()
        kw.update(opt_metric="Sharpe Ratio")
        kw["benchmark_returns"] = bench_full
        r_full = OptimisationRunner().run_walk_forward(
            _wf_data, wf_train_years=1, wf_test_months=1,
            regime_checkbox=False, benchmark_regimes=None, **kw)
        kw["benchmark_returns"] = bench_partial
        r_part = OptimisationRunner().run_walk_forward(
            _wf_data, wf_train_years=1, wf_test_months=1,
            regime_checkbox=False, benchmark_regimes=None, **kw)
        assert r_part["metrics"]["alpha"] != r_full["metrics"]["alpha"]


class TestT5CostTiming:
    def test_l1_cost_charged_on_position_change_day(self):
        """L1: with position = signal.shift(1), turnover cost lands on the
        day AFTER the signal flip, not on the flip day itself."""
        from quant_research.strategies.engine import StrategyEngine
        dates = pd.date_range("2024-01-01", periods=20, freq="B")
        data = pd.DataFrame({"Returns": 0.001, "Adj Close": 100.0},
                            index=dates)
        sig = pd.Series([0.0] * 5 + [1.0] * 15, index=dates)
        res = StrategyEngine.run_strategy("ML Alpha", data, 100.0,
                                          signal=sig, cost_pct=0.01,
                                          risk_free_rate=0.0)
        mask = res["returns"] != res["gross_returns"]
        cost_rows = res["returns"].loc[mask].index.tolist()
        assert cost_rows == [dates[6]]  # flip at 5, position change at 6
