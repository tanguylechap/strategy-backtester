"""Synthetic Data Generator for Strategy Stress Testing"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any, Callable
from dataclasses import dataclass
try:
    from arch import arch_model
    ARCH_AVAILABLE = True
except ImportError:
    ARCH_AVAILABLE = False
    arch_model = None
from ..analytics.engine import AnalyticsEngine

logger = logging.getLogger(__name__)


@dataclass
class SyntheticResult:
    real_oos_sharpe: float
    synthetic_sharpe_mean: float
    synthetic_sharpe_std: float
    synthetic_sharpe_p5: float
    degradation_pct: float
    passes: bool
    regime_breakdown: Dict[str, float]


class SyntheticGenerator:
    """Generate synthetic market data for strategy stress testing.
    
    Supports GARCH bootstrap (fast, no DL deps) and TimeGAN (if available).
    """

    def __init__(self, config: Dict):
        self._config = config
        self.generator_type = config.get('generator', 'garch')  # 'garch' | 'timegan'
        self.n_paths = config.get('n_synthetic_paths', 100)
        self.epochs = config.get('epochs', 100)
        self.seed = config.get('seed', 42)
        self.rng = np.random.default_rng(self.seed)

    def fit(self, real_returns: pd.DataFrame, regime_labels: pd.Series = None):
        """Train generator on real data (optionally conditioned on regimes)."""
        self.real_returns = real_returns
        self.regime_labels = regime_labels
        
        if self.generator_type == 'garch':
            self._fit_garch(real_returns)
        else:
            raise NotImplementedError(f"Generator {self.generator_type} not yet implemented")

    def _fit_garch(self, returns: pd.DataFrame):
        """Fit GARCH(1,1) model to each asset's returns."""
        if not ARCH_AVAILABLE:
            logger.warning("arch package not installed; skipping GARCH fitting")
            self.garch_models = {}
            return
        self.garch_models = {}
        for col in returns.columns:
            series = returns[col].dropna()
            if len(series) < 10:
                continue
            val_range = series.max() - series.min()
            if val_range > 2.0:
                logger.warning("Skipping GARCH for %s: range=%.2f (not returns data)", col, val_range)
                continue
            try:
                model = arch_model(series * 100, vol='Garch', p=1, q=1)
                fitted = model.fit(disp='off')
                self.garch_models[col] = fitted
            except Exception as e:
                logger.warning(f"GARCH fit failed for {col}: {e}")

    def generate(self, n_days: int, n_assets: int = None) -> pd.DataFrame:
        """Generate synthetic returns with same statistical properties."""
        if self.generator_type == 'garch':
            return self._generate_garch(n_days)
        else:
            raise NotImplementedError

    def _generate_garch(self, n_days: int) -> pd.DataFrame:
        """Generate synthetic OHLCV data using fitted GARCH models.

        Returns a single-asset OHLCV frame (Close/Adj Close/Open/High/Low/
        Volume/Returns) so indicator strategies can run on it; strategies
        previously received returns-only frames and every synthetic path
        failed.
        """
        synthetic_returns = {}
        for col, model in self.garch_models.items():
            try:
                sim = model.simulate(params=model.params, nobs=n_days,
                                     seed=int(self.rng.integers(0, 2 ** 31 - 1)))
                synthetic_returns[col] = sim['data'].values / 100  # Convert back from pct
            except Exception as e:
                logger.warning(f"GARCH simulation failed for {col}: {e}")
                # Fallback: bootstrap real returns (seeded)
                vals = self.real_returns[col].dropna().values
                synthetic_returns[col] = self.rng.choice(
                    vals, n_days, replace=True) if len(vals) else np.zeros(n_days)

        if not synthetic_returns:
            return pd.DataFrame()

        returns_df = pd.DataFrame(synthetic_returns, index=pd.date_range(
            self.real_returns.index[-1], periods=n_days + 1, freq='B')[1:])
        returns_df = returns_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # Use the first modeled asset (validation runs single-ticker frames).
        if len(returns_df.columns) > 1:
            logger.warning("Synthetic GARCH fit %d assets; using first only.",
                           len(returns_df.columns))
        ret = returns_df.iloc[:, 0]

        close = (1 + ret).cumprod() * 100.0
        noise = np.abs(self.rng.normal(0, 0.001, len(close)))
        return pd.DataFrame({
            'Open': close.shift(1).fillna(close.iloc[0]),
            'High': close * (1 + noise),
            'Low': close * (1 - noise),
            'Close': close,
            'Adj Close': close,
            'Volume': self.rng.integers(1_000_000, 10_000_000, len(close)),
            'Returns': ret,
        }, index=returns_df.index)

    def stress_test(
        self,
        strategy_fn: Callable,
        real_data: pd.DataFrame,
        params: Dict,
        n_simulations: int = None
    ) -> SyntheticResult:
        """Run strategy on synthetic data, compare to real OOS."""
        n_sim = n_simulations or self.n_paths
        synthetic_sharpes = []
        
        for i in range(n_sim):
            synth_data = self.generate(len(self.real_returns))
            try:
                result = strategy_fn(synth_data, params)
                if result:
                    synth_returns = result.get('returns')
                    synth_equity = result.get('equity_curve')
                    if synth_returns is not None and synth_equity is not None and not synth_returns.empty:
                        metrics = AnalyticsEngine.calculate_metrics(
                            synth_returns, synth_equity,
                            risk_free_rate=params.get('risk_free_rate', 0.0),
                        )
                        sharpe = metrics.get('sharpe_ratio', 0.0)
                        synthetic_sharpes.append(sharpe)
            except Exception as e:
                logger.warning(f"Synthetic simulation {i} failed: {e}")
        
        if not synthetic_sharpes:
            return SyntheticResult(
                real_oos_sharpe=0.0, synthetic_sharpe_mean=0.0,
                synthetic_sharpe_std=0.0, synthetic_sharpe_p5=0.0,
                degradation_pct=0.0, passes=False, regime_breakdown={}
            )
        
        synthetic_sharpes = np.array(synthetic_sharpes)
        synthetic_sharpes = synthetic_sharpes[np.isfinite(synthetic_sharpes)]
        if len(synthetic_sharpes) == 0:
            return SyntheticResult(
                real_oos_sharpe=0.0, synthetic_sharpe_mean=0.0,
                synthetic_sharpe_std=0.0, synthetic_sharpe_p5=0.0,
                degradation_pct=0.0, passes=False, regime_breakdown={}
            )

        # Real OOS Sharpe: computed from the strategy on the out-of-sample
        # tail of the real data, not read from config (which defaulted to 0.0).
        real_oos_sharpe = self._compute_real_oos_sharpe(strategy_fn, real_data, params)

        min_synthetic_sharpe = self._config.get('min_synthetic_sharpe', -0.5)
        synthetic_sharpe_mean = float(np.mean(synthetic_sharpes))
        degradation_pct = (real_oos_sharpe - synthetic_sharpe_mean) / max(abs(real_oos_sharpe), 1e-8) if real_oos_sharpe != 0 else 0.0
        return SyntheticResult(
            real_oos_sharpe=real_oos_sharpe,
            synthetic_sharpe_mean=synthetic_sharpe_mean,
            synthetic_sharpe_std=float(np.std(synthetic_sharpes)),
            synthetic_sharpe_p5=float(np.percentile(synthetic_sharpes, 5)),
            degradation_pct=degradation_pct,
            passes=float(np.percentile(synthetic_sharpes, 5)) > min_synthetic_sharpe,
            regime_breakdown={}
        )

    def _compute_real_oos_sharpe(self, strategy_fn: Callable, real_data: pd.DataFrame,
                                 params: Dict) -> float:
        """Run the strategy on real data and score its OOS tail."""
        try:
            real_result = strategy_fn(real_data, params)
            if not real_result:
                return 0.0
            real_ret = real_result.get('returns')
            real_eq = real_result.get('equity_curve')
            if real_ret is None or real_eq is None or real_ret.empty:
                return 0.0
            oos_tail = max(1, int(len(real_ret) * 0.2))
            metrics = AnalyticsEngine.calculate_metrics(
                real_ret.iloc[-oos_tail:], real_eq.iloc[-oos_tail:],
                risk_free_rate=params.get('risk_free_rate', 0.0),
            )
            sharpe = metrics.get('sharpe_ratio', 0.0)
            return float(sharpe) if np.isfinite(sharpe) else 0.0
        except Exception as e:
            logger.warning("Real OOS Sharpe computation failed: %s", e)
            return 0.0

