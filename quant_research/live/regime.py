"""Causal volatility-ordered Gaussian HMM regime overlay.

The same forward-filtered algorithm is used by the Backtester and the paper
trader. No Viterbi path or full-sample smoothed posterior is used for a
trading decision. States are re-ordered by return volatility after every fit:
State 0 is always the lowest-volatility state, State N-1 the highest.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class RegimeUnavailableError(RuntimeError):
    """Raised when a causal HMM state cannot be produced."""


@dataclass(frozen=True)
class RegimeSpec:
    benchmark: str = "SPY"
    n_states: int = 3
    train_window: int = 504
    test_window: int = 21
    smooth_window: int = 1
    sort_by: str = "volatility"
    random_seed: int = 42
    covariance_type: str = "diag"
    n_iter: int = 1000
    tol: float = 1e-4
    min_covar: float = 1e-4

    @classmethod
    def from_overlay(cls, overlay: Mapping[str, Any]) -> "RegimeSpec":
        benchmark = str(overlay.get("benchmark", "SPY") or "SPY").upper()
        try:
            n_states = int(overlay.get("n_states", 3))
            train_window = int(overlay.get("train_window", 504))
            test_window = int(overlay.get("test_window", 21))
            smooth_window = int(overlay.get("smooth_window", 1))
        except (TypeError, ValueError) as exc:
            raise RegimeUnavailableError(f"Invalid regime overlay numbers: {exc}") from exc
        sort_by = str(overlay.get("sort_by", "volatility") or "volatility").lower()
        if sort_by != "volatility":
            raise RegimeUnavailableError("Live regime overlays only support sort_by='volatility'")
        if not (2 <= n_states <= 5):
            raise RegimeUnavailableError("n_states must be between 2 and 5")
        if train_window < 252:
            raise RegimeUnavailableError("train_window must be at least 252 sessions")
        if test_window < 1:
            raise RegimeUnavailableError("test_window must be >= 1")
        if smooth_window < 1:
            raise RegimeUnavailableError("smooth_window must be >= 1")
        return cls(
            benchmark=benchmark,
            n_states=n_states,
            train_window=train_window,
            test_window=test_window,
            smooth_window=smooth_window,
            sort_by=sort_by,
            random_seed=int(overlay.get("random_seed", 42)),
            covariance_type=str(overlay.get("covariance_type", "diag")),
            n_iter=int(overlay.get("n_iter", 1000)),
            tol=float(overlay.get("tol", 1e-4)),
            min_covar=float(overlay.get("min_covar", 1e-4)),
        )

    @property
    def fingerprint(self) -> str:
        payload = json.dumps({
            "benchmark": self.benchmark, "n_states": self.n_states,
            "train_window": self.train_window, "test_window": self.test_window,
            "smooth_window": self.smooth_window, "sort_by": self.sort_by,
            "random_seed": self.random_seed, "covariance_type": self.covariance_type,
            "n_iter": self.n_iter, "tol": self.tol, "min_covar": self.min_covar,
        }, sort_keys=True)
        return hashlib.sha1(payload.encode()).hexdigest()[:12]


@dataclass
class RegimeState:
    as_of: Optional[str]
    state: str
    probabilities: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    expected_volatility: Optional[float] = None
    model_refit_date: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "as_of": self.as_of,
            "state": self.state,
            "probabilities": dict(self.probabilities),
            "confidence": self.confidence,
            "expected_volatility": self.expected_volatility,
            "model_refit_date": self.model_refit_date,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RegimeState":
        return cls(
            as_of=data.get("as_of"),
            state=str(data.get("state", "Unknown")),
            probabilities={str(k): float(v) for k, v in (data.get("probabilities") or {}).items()},
            confidence=float(data.get("confidence", 0.0) or 0.0),
            expected_volatility=data.get("expected_volatility"),
            model_refit_date=data.get("model_refit_date"),
        )


@dataclass
class FittedRegimeModel:
    model: Any
    mean: float
    std: float
    state_order: List[int]
    spec: RegimeSpec
    train_start: Optional[str] = None
    train_end: Optional[str] = None
    refit_date: Optional[str] = None


def _require_hmmlearn():
    try:
        from hmmlearn import hmm
    except ImportError as exc:  # pragma: no cover - depends on optional dependency
        raise RegimeUnavailableError(
            "hmmlearn is required for HMM regime overlays. Install with: pip install hmmlearn"
        ) from exc
    return hmm


def _smoothed_returns(returns: pd.Series, smooth_window: int) -> pd.Series:
    clean = pd.Series(returns, dtype=float).dropna().sort_index()
    if smooth_window > 1:
        clean = clean.rolling(smooth_window, min_periods=1).mean()
    return clean.dropna()


def _date_str(value: Any) -> Optional[str]:
    if value is None:
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def fit_regime_model(
    train_returns: pd.Series,
    spec: RegimeSpec,
    *,
    train_start: Any = None,
    train_end: Any = None,
    refit_date: Any = None,
) -> FittedRegimeModel:
    """Fit a standardized Gaussian HMM and order states by volatility."""
    hmm = _require_hmmlearn()
    values = _smoothed_returns(train_returns, spec.smooth_window)
    if len(values) < spec.train_window:
        raise RegimeUnavailableError(
            f"Not enough benchmark history for HMM: {len(values)} < {spec.train_window}"
        )
    values = values.iloc[-spec.train_window:]
    mean = float(values.mean())
    std = float(values.std(ddof=0))
    if not np.isfinite(std) or std <= 0:
        std = 1.0
    x = ((values.to_numpy(dtype=float) - mean) / std).reshape(-1, 1)
    model = hmm.GaussianHMM(
        n_components=spec.n_states,
        covariance_type=spec.covariance_type,
        n_iter=spec.n_iter,
        tol=spec.tol,
        min_covar=spec.min_covar,
        random_state=spec.random_seed,
    )
    try:
        model.fit(x)
    except Exception as exc:
        raise RegimeUnavailableError(f"HMM fit failed: {exc}") from exc
    variances = np.asarray(model.covars_, dtype=float).reshape(spec.n_states, -1)[:, 0]
    order = [int(i) for i in np.argsort(np.sqrt(np.maximum(variances, 0.0)), kind="stable")]
    return FittedRegimeModel(
        model=model,
        mean=mean,
        std=std,
        state_order=order,
        spec=spec,
        train_start=_date_str(train_start if train_start is not None else values.index[0]),
        train_end=_date_str(train_end if train_end is not None else values.index[-1]),
        refit_date=_date_str(refit_date if refit_date is not None else values.index[-1]),
    )


def _log_emissions(model: Any, x: np.ndarray, n_states: int) -> np.ndarray:
    means = np.asarray(model.means_, dtype=float).reshape(n_states, -1)[:, 0]
    variances = np.asarray(model.covars_, dtype=float).reshape(n_states, -1)[:, 0]
    variances = np.maximum(variances, 1e-12)
    x1 = x.reshape(-1, 1)
    return -0.5 * (np.log(2.0 * np.pi * variances) + ((x1 - means.reshape(1, -1)) ** 2) / variances.reshape(1, -1))


def forward_filter_probabilities(model: Any, x: np.ndarray, n_states: int) -> np.ndarray:
    """Forward-only filtered P(S_t | x_1..x_t) using a neutral uniform prior."""
    x = np.asarray(x, dtype=float).reshape(-1)
    if len(x) == 0:
        return np.empty((0, n_states))
    log_em = _log_emissions(model, x, n_states)
    log_trans = np.log(np.asarray(model.transmat_, dtype=float) + 1e-300)
    log_alpha = np.full(n_states, -math.log(n_states)) + log_em[0]
    log_alpha -= np.logaddexp.reduce(log_alpha)
    out = np.empty((len(x), n_states), dtype=float)
    out[0] = np.exp(log_alpha)
    for t in range(1, len(x)):
        log_alpha = np.logaddexp.reduce(log_alpha[:, None] + log_trans, axis=0) + log_em[t]
        log_alpha -= np.logaddexp.reduce(log_alpha)
        out[t] = np.exp(log_alpha)
    return out


def filter_ordered_probabilities(fitted: FittedRegimeModel, returns: pd.Series) -> pd.DataFrame:
    """Filtered probabilities for returns, columns renamed to volatility-ordered State i."""
    values = _smoothed_returns(returns, fitted.spec.smooth_window)
    if values.empty:
        raise RegimeUnavailableError("No benchmark returns available for HMM filter")
    x = (values.to_numpy(dtype=float) - fitted.mean) / fitted.std
    probs = forward_filter_probabilities(fitted.model, x, fitted.spec.n_states)
    ordered = probs[:, fitted.state_order]
    return pd.DataFrame(
        ordered,
        index=values.index,
        columns=[f"State {i}" for i in range(fitted.spec.n_states)],
    )


def state_from_probs(probs: pd.DataFrame, *, as_of: Any = None,
                     fitted: Optional[FittedRegimeModel] = None) -> RegimeState:
    if probs.empty:
        raise RegimeUnavailableError("No filtered regime probabilities")
    row = probs.iloc[-1]
    state = str(row.idxmax())
    confidence = float(row.max())
    expected_vol = None
    if fitted is not None:
        try:
            raw_idx = fitted.state_order[int(state.split()[-1])]
            var = float(np.asarray(fitted.model.covars_, dtype=float).reshape(fitted.spec.n_states, -1)[raw_idx, 0])
            expected_vol = math.sqrt(max(var, 0.0)) * fitted.std
        except Exception:
            expected_vol = None
    return RegimeState(
        as_of=_date_str(as_of if as_of is not None else probs.index[-1]),
        state=state,
        probabilities={str(k): float(v) for k, v in row.items()},
        confidence=confidence,
        expected_volatility=expected_vol,
        model_refit_date=fitted.refit_date if fitted is not None else None,
    )


def causal_hmm_walkforward(
    returns: pd.Series,
    spec: RegimeSpec,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Walk-forward forward-filtered states for a backtest.

    For each test block the HMM is fit on the preceding training window only
    and the forward filter is run through that training window plus the test
    observations. No future observations enter a state estimate.
    """
    clean = pd.Series(returns, dtype=float).dropna().sort_index()
    labels = pd.Series(index=clean.index, dtype=object, data="Unknown")
    probs = pd.DataFrame(
        index=clean.index, columns=[f"State {i}" for i in range(spec.n_states)], dtype=float,
    )
    n = len(clean)
    start = 0
    while start + spec.train_window <= n:
        train_end = start + spec.train_window
        test_end = min(train_end + spec.test_window, n)
        train = clean.iloc[start:train_end]
        fitted = fit_regime_model(
            train, spec,
            train_start=train.index[0], train_end=train.index[-1],
            refit_date=train.index[-1],
        )
        window = clean.iloc[start:test_end]
        filtered = filter_ordered_probabilities(fitted, window)
        test_slice = filtered.iloc[spec.train_window:test_end]
        if test_slice.empty:
            break
        probs.loc[test_slice.index] = test_slice
        labels.loc[test_slice.index] = test_slice.idxmax(axis=1).values
        start += spec.test_window
    return labels, probs


def _artifact_path(cache_dir: Path, benchmark: str, spec: RegimeSpec) -> Path:
    return Path(cache_dir) / "regime" / f"{benchmark}_{spec.fingerprint}.joblib"


def _state_cache_path(cache_dir: Path, benchmark: str, spec: RegimeSpec) -> Path:
    return Path(cache_dir) / "regime" / f"{benchmark}_{spec.fingerprint}_state.json"


def _sessions_after(dates: pd.DatetimeIndex, refit_date: Optional[str]) -> int:
    if not refit_date or len(dates) == 0:
        return 10**9
    ref = pd.Timestamp(refit_date)
    return int((pd.DatetimeIndex(dates) > ref).sum())


def latest_regime_state(
    daily_returns: pd.Series,
    spec: RegimeSpec,
    cache_dir: Path,
    *,
    as_of_date: Optional[date] = None,
) -> RegimeState:
    """Return the current filtered state using cached fitted model + state cache."""
    from datetime import date as date_cls

    returns = pd.Series(daily_returns, dtype=float).dropna().sort_index()
    if len(returns) < spec.train_window:
        raise RegimeUnavailableError(
            f"Not enough benchmark history for HMM: {len(returns)} < {spec.train_window}"
        )
    last_date = pd.Timestamp(returns.index[-1]).date()
    if as_of_date is None:
        as_of_date = last_date
    cache_dir = Path(cache_dir)
    state_cache = _state_cache_path(cache_dir, spec.benchmark, spec)
    if state_cache.exists():
        try:
            data = json.loads(state_cache.read_text())
            if data.get("as_of") == last_date.isoformat() and data.get("spec") == spec.fingerprint:
                data.pop("spec", None)
                return RegimeState.from_dict(data)
        except Exception:
            pass

    artifact_path = _artifact_path(cache_dir, spec.benchmark, spec)
    fitted: Optional[FittedRegimeModel] = None
    if artifact_path.exists():
        try:
            candidate = joblib.load(artifact_path)
            if (isinstance(candidate, FittedRegimeModel)
                    and candidate.spec.fingerprint == spec.fingerprint
                    and _sessions_after(returns.index, candidate.refit_date) < spec.test_window):
                fitted = candidate
        except Exception:
            fitted = None
    if fitted is None:
        train = returns.iloc[-spec.train_window:]
        fitted = fit_regime_model(
            train, spec,
            train_start=train.index[0], train_end=train.index[-1],
            refit_date=train.index[-1],
        )
        artifact_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(fitted, artifact_path)
        except Exception as exc:
            logger.warning("Could not save regime model artifact: %s", exc)

    start_ts = pd.Timestamp(fitted.train_start) if fitted.train_start else returns.index[0]
    window = returns.loc[returns.index >= start_ts]
    probs = filter_ordered_probabilities(fitted, window)
    state = state_from_probs(probs, as_of=window.index[-1], fitted=fitted)
    try:
        state_cache.parent.mkdir(parents=True, exist_ok=True)
        payload = state.to_dict()
        payload["spec"] = spec.fingerprint
        state_cache.write_text(json.dumps(payload, indent=2))
    except Exception as exc:
        logger.warning("Could not write regime state cache: %s", exc)
    return state


def multiplier_for_state(overlay: Mapping[str, Any], state: str) -> float:
    multipliers = overlay.get("multipliers") or {}
    try:
        return float(multipliers.get(state, 1.0))
    except (TypeError, ValueError):
        return 1.0
