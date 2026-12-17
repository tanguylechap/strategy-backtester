"""Strategy blending via dynamic Kelly allocation."""
import logging
import warnings
import numpy as np
import pandas as pd
try:
    from scipy.optimize import minimize
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    minimize = None
from typing import Dict, List
from ..config.constants import TRADING_DAYS

logger = logging.getLogger(__name__)

class StrategyOrchestrator:
    """Combines multiple strategies using dynamic Kelly allocation."""

    def __init__(self, strategies: List[str], lookback: int, max_weight: float,
                 risk_free_rate: float = 0.0, allow_short: bool = True):
        self.strategies           = strategies
        self.lookback             = lookback
        self.max_weight           = max_weight
        self.risk_free_rate       = risk_free_rate
        self.allow_short          = allow_short
        self.weights              = None
        self.returns_history      = None
        self.feature_importances_ = []  # liste des importances de chaque fenêtre

    def fit(self, backtester, data_dict: Dict[str, pd.DataFrame],
            capital: float, base_params: Dict) -> np.ndarray:
        warnings.warn(
            "StrategyOrchestrator.fit() computes Kelly weights on the full "
            "sample and is in-sample by construction. Use "
            "fit_from_returns() inside a walk-forward loop for unbiased "
            "weights.",
            DeprecationWarning, stacklevel=2)
        valid_strategies = []
        valid_returns    = []

        for strat in self.strategies:
            try:
                ret_series = backtester._run_strategy_portfolio(
                    strat, data_dict, capital, base_params)
                valid_returns.append(ret_series)
                valid_strategies.append(strat)
            except ValueError as e:
                # This is likely a missing composite_signal column
                logger.warning("Strategy '%s' skipped due to missing data or misconfiguration: %s", strat, e)
            except Exception as e:
                logger.warning("Strategy '%s' skipped: %s", strat, e)

        if not valid_strategies:
            raise ValueError("❌ No valid strategies could be executed by the orchestrator.")

        raw_concat = pd.concat(valid_returns, axis=1, keys=valid_strategies)
        n_before = len(raw_concat)
        returns_df = raw_concat.dropna()
        n_after = len(returns_df)
        if n_after < n_before:
            logger.info("Aligned %d strategies: dropped %d/%d rows (%.1f%%) due to NaN.",
                        len(valid_strategies), n_before - n_after, n_before,
                        (n_before - n_after) / n_before * 100)

        zero_var = [s for s in valid_strategies if returns_df[s].std() < 1e-10]
        if zero_var:
            logger.warning("Near-zero variance strategies removed: %s", zero_var)
            valid_strategies = [s for s in valid_strategies if s not in zero_var]
            if not valid_strategies:
                raise ValueError("All strategies have near-zero variance.")
            returns_df = returns_df[valid_strategies]

        self.strategies      = valid_strategies
        self.returns_history = returns_df

        n = len(self.strategies)

        if len(self.returns_history) < max(2, n):
            logger.warning("Not enough data (%d days). Using equal weights.", len(self.returns_history))
            self.weights = np.ones(n) / n
            return self.weights

        recent   = self.returns_history.tail(self.lookback)
        if len(recent) < 2:
            logger.warning("Lookback window too short (%d days). Using equal weights.", len(recent))
            self.weights = np.ones(n) / n
            return self.weights

        mean_ret = recent.mean().values - self.risk_free_rate / TRADING_DAYS
        cov      = recent.cov().values
        cov_reg  = cov + np.eye(n) * 1e-4 * np.trace(cov) / n

        clip_lo = -self.max_weight if self.allow_short else 0.0
        clip_hi = self.max_weight

        self.weights = self._compute_kelly_weights(mean_ret, cov_reg, n, clip_lo, clip_hi)
        return self.weights

    def fit_from_returns(self, returns_df: pd.DataFrame, capital: float, base_params: Dict,
                         window_type: str = 'sliding') -> np.ndarray:
        """
        Fit strategy weights using a DataFrame of daily returns for each strategy.
        Used for walk‑forward optimisation.

        Parameters
        ----------
        returns_df : pd.DataFrame
            DataFrame with columns = strategy names, index = dates, values = daily returns.
        capital : float
            Unused, kept for compatibility.
        base_params : Dict
            Unused, kept for compatibility.
        window_type : str
            'sliding'  → use only the last `lookback` days.
            'expanding' → use all available data.

        Returns
        -------
        np.ndarray
            Optimal weights for the strategies.
        """
        if returns_df.empty:
            raise ValueError("Returns DataFrame is empty.")

        # Drop any strategies with zero variance
        zero_var = [col for col in returns_df.columns if returns_df[col].std() < 1e-10]
        if zero_var:
            logger.warning("Near-zero variance strategies removed: %s", zero_var)
            returns_df = returns_df.drop(columns=zero_var)
            self.strategies = returns_df.columns.tolist()

        if returns_df.shape[1] == 0:
            raise ValueError("No valid strategies after removing zero variance.")

        # Select training window
        if window_type == 'expanding':
            recent = returns_df
        else:
            if len(returns_df) > self.lookback:
                recent = returns_df.tail(self.lookback)
            else:
                recent = returns_df
        
        n = recent.shape[1]
        mean_ret = recent.mean().values - self.risk_free_rate / TRADING_DAYS
        cov = recent.cov().values
        cov_reg = cov + np.eye(n) * 1e-4 * np.trace(cov) / n

        clip_lo = -self.max_weight if self.allow_short else 0.0
        clip_hi = self.max_weight

        self.weights = self._compute_kelly_weights(mean_ret, cov_reg, n, clip_lo, clip_hi)
        return self.weights

    def _compute_kelly_weights(self, mean_ret: np.ndarray, cov_reg: np.ndarray,
                                n: int, clip_lo: float, clip_hi: float) -> np.ndarray:
        if n == 1:
            self.weights = np.array([1.0])
            return self.weights

        if (mean_ret < 0).all():
            logger.warning("All strategies have negative expected return. Using 0% allocation.")
            self.weights = np.zeros(n)
            return self.weights

        if not SCIPY_AVAILABLE:
            if n == 2:
                # Closed-form fallback (no scipy): inv_cov @ mu normalised so
                # sum(w) == 1; dollar-neutral degeneracies are mapped to a
                # gross-normalised long/short pair instead of a fabricated
                # 50% long allocation.
                try:
                    raw = np.linalg.inv(cov_reg) @ mean_ret
                except np.linalg.LinAlgError:
                    raw = mean_ret
                self.weights = self._finalize_weights(raw, clip_lo, clip_hi)
            else:
                logger.warning("scipy not installed; falling back to equal weights")
                self.weights = self._finalize_weights(np.ones(n), clip_lo, clip_hi)
            return self.weights

        # n == 2 dollar-neutral Kelly degeneracy (1^T Σ^-1 μ ~ 0): resolve it
        # with the closed form so the negative-edge strategy is shorted rather
        # than being handed a (near-)equal long weight, then let the shared
        # finalizer normalise the result.
        if n == 2:
            try:
                raw2 = np.linalg.inv(cov_reg) @ mean_ret
            except np.linalg.LinAlgError:
                raw2 = None
            if raw2 is not None and abs(np.sum(raw2)) < 1e-12:
                self.weights = self._finalize_weights(raw2, clip_lo, clip_hi)
                return self.weights

        # n >= 2 with scipy: a single bounded SLSQP path enforcing sum(w) == 1.
        # Using the same solver for n == 2 removes the closed-form clip
        # pathologies (zero-sum portfolios, under-investment, net-short
        # inversion) and keeps both branches consistent.
        def objective(w):
            port_ret = np.dot(w, mean_ret)
            port_risk = np.sqrt(np.dot(w, np.dot(cov_reg, w)))
            if port_risk <= 0.0:
                # Degenerate (near-zero) portfolio variance: the objective is
                # unbounded/undefined, so push the solver away from it.
                return -np.inf
            return -port_ret / port_risk

        constraints = [{'type': 'eq', 'fun': lambda w: np.sum(w) - 1}]
        bounds = [(clip_lo, clip_hi)] * n
        x0 = np.ones(n) / n
        result = minimize(objective, x0=x0, bounds=bounds,
                          constraints=constraints, method='SLSQP')

        if result.success and np.isfinite(result.fun):
            raw = result.x
            if abs(np.sum(raw)) < 1e-12:
                logger.warning("Kelly optimisation produced zero-sum weights. "
                               "Using mean-proportional weights.")
                raw = mean_ret
            self.weights = self._finalize_weights(raw, clip_lo, clip_hi)
        else:
            logger.warning("Weight optimisation failed: %s. Using capped equal weights.",
                           getattr(result, 'message', 'infeasible bounds'))
            self.weights = self._finalize_weights(np.ones(n), clip_lo, clip_hi)

        return self.weights

    def _finalize_weights(self, raw: np.ndarray, clip_lo: float,
                          clip_hi: float) -> np.ndarray:
        """Project raw Kelly weights onto the feasible set.

        Invariant: ``sum(w) == 1`` whenever the bounds allow it (shorts
        allowed, or long-only with ``n * max_weight >= 1``). The two
        documented exceptions are:

        * Dollar-neutral Kelly (``sum(raw) ~ 0``): mapped to a
          gross-normalised long/short pair (net exposure ~ 0) instead of a
          fabricated allocation.
        * Long-only infeasible bounds (``n * max_weight < 1``): the best
          feasible capped vector (each weight at the cap) with a warning.
        """
        w = np.asarray(raw, dtype=float).copy()
        if w.size == 0:
            return w
        if w.size == 1:
            return np.clip(w, clip_lo, clip_hi)

        if clip_lo >= 0.0 and w.size * clip_hi < 1.0:
            logger.warning(
                "Bounds make full investment infeasible: %d strategies at "
                "max_weight %.2f sum to %.2f. Using capped weights "
                "(under-invested by %.1f%%).",
                w.size, clip_hi, w.size * clip_hi,
                (1.0 - w.size * clip_hi) * 100)
            return np.full(w.size, clip_hi)

        s = w.sum()
        if abs(s) < 1e-12:
            gross = np.abs(w).sum()
            if gross > 0:
                logger.warning(
                    "Kelly weights are dollar-neutral (sum ~ 0). Scaling to a "
                    "gross-normalised long/short pair (net exposure ~ 0).")
                return w / gross
            return np.ones(w.size) / w.size

        w = w / s
        w = np.clip(w, clip_lo, clip_hi)
        s2 = w.sum()
        if abs(s2) < 1e-12:
            logger.warning("Clipping collapsed the weights to zero. Using equal weights.")
            if clip_lo >= 0.0 and clip_hi > 0:
                return np.full(w.size, clip_hi)
            return np.ones(w.size) / w.size
        w = w / s2
        if not np.allclose(w, np.clip(w, clip_lo, clip_hi)):
            # Re-clipping after normalisation would break sum(w) == 1 again;
            # accept the residual (tight-bound configuration) with a warning.
            logger.warning(
                "Weights hit bounds after normalisation; residual deviation "
                "accepted (sum=%.4f).", w.sum())
            w = np.clip(w, clip_lo, clip_hi)
        return w

    def composite_returns(self, backtester, data_dict: Dict[str, pd.DataFrame],
                          capital: float, base_params: Dict) -> pd.Series:
        warnings.warn(
            "StrategyOrchestrator.composite_returns() applies full-sample "
            "weights to the same sample they were fitted on and is "
            "in-sample (look-ahead) by construction. Use the walk-forward "
            "path in backtesting.runner for unbiased composites.",
            DeprecationWarning, stacklevel=2)
        if self.weights is None:
            raise ValueError("Must call fit() before composite_returns().")

        all_series = []
        for w, strat in zip(self.weights, self.strategies):
            ret = backtester._run_strategy_portfolio(strat, data_dict, capital, base_params)
            all_series.append(ret * w)

        if not all_series:
            return pd.Series(dtype=float)

        common_idx = all_series[0].index
        for s in all_series[1:]:
            common_idx = common_idx.intersection(s.index)

        if len(common_idx) == 0:
            raise ValueError("No common dates across strategy return series.")

        composite = sum(s.reindex(common_idx, fill_value=0.0) for s in all_series)
        return composite