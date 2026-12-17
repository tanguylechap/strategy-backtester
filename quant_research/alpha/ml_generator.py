"""Machine learning alpha generation with walk-forward and ensembles."""
import logging
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from scipy.stats import spearmanr
from typing import Dict, List, Optional, Any

from .. import config
from ..config.constants import TRADING_DAYS
from ..data.features import FeatureEngineer
from ..utils.validation import walk_forward_split
from .base import (average_ensemble, build_param_grid, build_single_model,
                   fit_scale_pair, purged_train_val_bounds)
from .ensemble import fit_ensemble_models

logger = logging.getLogger(__name__)


# Conditionally import XGBoost, LightGBM - use local variables, config flags are read-only
try:
    import xgboost as xgb
except ImportError:
    xgb = None

try:
    import lightgbm as lgb
except ImportError:
    lgb = None

# scikit-learn is definitely installed


class MLAlphaGenerator:
    """
    Generates alpha signals using supervised models with walk-forward validation.

    Features:
    - Cross-sectional feature normalization across all tickers
    - Shared cross-sectional model option (train one model on all tickers)
    - Vol-adjusted forward return targets
    - Early stopping for XGBoost and LightGBM
    - prepare_features never modifies caller DataFrames
    """

    def __init__(self, model_type='xgb', n_estimators=100, max_depth=3,
                 use_regime_detection=True, n_regimes=3,
                 vol_scale=False, vol_window=20,
                 signal_type='continuous', threshold=0.5,
                 tune_params=None,
                 target_vol=0.15,
                 use_ensemble=True,
                 ensemble_weighting='sharpe',
                 ensemble_validation_pct=0.2,
                 ensemble_stability_floor=0.1,
                 ensemble_regime_adapt=True,
                 ensemble_max_correlation=0.7,
                 ensemble_diversity_force=True,
                 macro_norm_window=252,
                 create_interactions=False,
                 purge_window=10,
                 embargo_window=5,
                  target_type='vol_adj_21d',
                 retune_every=0,
                 use_cross_sectional=True):

        self.model_type             = model_type
        self.n_estimators           = n_estimators
        self.max_depth              = max_depth
        self.use_regime_detection   = use_regime_detection
        self.n_regimes              = n_regimes
        self.vol_scale              = vol_scale
        self.vol_window             = vol_window
        self.signal_type            = signal_type
        self.threshold              = threshold
        self.tune_params            = tune_params if tune_params else {}
        self.target_vol             = target_vol
        self.use_ensemble           = use_ensemble
        self.ensemble_weighting     = ensemble_weighting
        self.ensemble_validation_pct = ensemble_validation_pct
        self.ensemble_stability_floor = ensemble_stability_floor
        self.ensemble_regime_adapt  = ensemble_regime_adapt
        self.ensemble_max_correlation = ensemble_max_correlation
        self.ensemble_diversity_force = ensemble_diversity_force
        self.macro_norm_window      = macro_norm_window
        self.create_interactions    = create_interactions
        self.purge_window           = purge_window
        self.embargo_window         = embargo_window
        self.retune_every           = retune_every
        self.target_type            = target_type
        self.use_cross_sectional    = use_cross_sectional
        self.model                  = None
        self.scaler                 = None
        self.regime_model           = None
        self.feature_names          = None
        self.is_fitted              = False
        self.feature_importances_   = []
        self.last_model             = None
        self.ensemble_models_       = None
        self.ensemble_weights_history = []
        self.ensemble_diagnostics   = {}
        self.target_returns         = None
        self.vix_data               = None

    # ------------------------------------------------------------------
    def _check_availability(self):
        if self.use_ensemble:
            if not (config.XGB_AVAILABLE or config.LGB_AVAILABLE or config.SKLEARN_AVAILABLE):
                raise ImportError("At least one ML library required for ensemble.")
        else:
            if self.model_type == 'xgb' and not config.XGB_AVAILABLE:
                raise ImportError("XGBoost not installed.")
            if self.model_type == 'lgb' and not config.LGB_AVAILABLE:
                raise ImportError("LightGBM not installed.")
            if self.model_type == 'rf' and not config.SKLEARN_AVAILABLE:
                raise ImportError("scikit-learn not installed.")
        if self.use_regime_detection and not config.SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn required for regime detection.")

    # ------------------------------------------------------------------
    def tune_hyperparameters(self, X_train, y_train, X_val, y_val):
        best_score  = -np.inf
        best_params = {}
        param_grid  = build_param_grid(self.tune_params)
        if not param_grid:
            return {}

        for params in ParameterGrid(param_grid):
            if self.model_type == 'xgb':
                model = xgb.XGBRegressor(
                    n_estimators=params.get('n_estimators', self.n_estimators),
                    max_depth=params.get('max_depth', self.max_depth),
                    learning_rate=0.01, subsample=0.6, colsample_bytree=0.6,
                    min_child_weight=50, reg_lambda=10, random_state=42, verbosity=0)
            elif self.model_type == 'lgb':
                model = lgb.LGBMRegressor(
                    n_estimators=params.get('n_estimators', self.n_estimators),
                    max_depth=params.get('max_depth', self.max_depth),
                    learning_rate=0.01, subsample=0.8, feature_fraction=0.8,
                    random_state=42, verbose=-1)
            elif self.model_type == 'rf':
                model = RandomForestRegressor(
                    n_estimators=params.get('n_estimators', self.n_estimators),
                    max_depth=params.get('max_depth', self.max_depth),
                    random_state=42, n_jobs=-1)
            else:
                continue
            model.fit(X_train, y_train)
            pred   = model.predict(X_val)
            ic = spearmanr(pred.flatten(), y_val.values)[0] if len(np.unique(pred)) > 1 else 0
            if ic > best_score:
                best_score  = ic
                best_params = params
        return best_params

    # ------------------------------------------------------------------
    def _build_model(self, n_estimators=None, max_depth=None,
                     current_regime='normal', vix_level=None):
        if n_estimators is None:
            n_estimators = self.n_estimators
        if max_depth is None:
            max_depth = self.max_depth

        if not self.use_ensemble:
            return self._build_single_model(n_estimators, max_depth)

        models        = []
        exclude_models = set()

        if self.ensemble_regime_adapt and current_regime == 'high_vol':
            exclude_models.add('xgb_deep')
            vix_str = f"{vix_level:.1f}" if vix_level is not None else "N/A"
            logger.info("[Regime Adapt] High vol (VIX: %s), excluding deep trees", vix_str)

        if config.XGB_AVAILABLE and 'xgb_deep' not in exclude_models:
            models.append(('xgb_deep', xgb.XGBRegressor(
                n_estimators=n_estimators, max_depth=min(max_depth + 2, 12),
                learning_rate=0.05, subsample=0.6, colsample_bytree=0.6,
                colsample_bylevel=0.8, min_child_weight=50, reg_lambda=10,
                reg_alpha=1, gamma=0.1, random_state=42, n_jobs=-1,
                tree_method='hist', verbosity=0)))

        if config.XGB_AVAILABLE:
            models.append(('xgb_reg', xgb.XGBRegressor(
                n_estimators=max(n_estimators // 2, 50),
                max_depth=max(3, max_depth - 1), learning_rate=0.01,
                subsample=0.9, colsample_bytree=0.9, min_child_weight=200,
                reg_lambda=50, reg_alpha=10, gamma=0.5, random_state=43,
                n_jobs=-1, tree_method='hist', verbosity=0)))

        if config.LGB_AVAILABLE and 'lgb_broad' not in exclude_models:
            models.append(('lgb_broad', lgb.LGBMRegressor(
                n_estimators=n_estimators * 2, max_depth=-1,
                num_leaves=min(2 ** max_depth, 64), learning_rate=0.005,
                subsample=0.8, feature_fraction=0.8, bagging_freq=5,
                bagging_fraction=0.8, min_child_samples=100, reg_lambda=20,
                reg_alpha=5, random_state=44, n_jobs=-1, verbose=-1)))

        if config.LGB_AVAILABLE:
            models.append(('lgb_deep', lgb.LGBMRegressor(
                n_estimators=n_estimators, max_depth=max_depth + 1,
                num_leaves=31, learning_rate=0.01, subsample=0.7,
                feature_fraction=0.7, min_child_samples=50, reg_lambda=15,
                random_state=45, n_jobs=-1, verbose=-1)))

        if config.SKLEARN_AVAILABLE and len(models) < 4:
            models.append(('rf_stable', RandomForestRegressor(
                n_estimators=min(n_estimators, 200), max_depth=max_depth,
                max_features='sqrt', min_samples_split=10, min_samples_leaf=5,
                bootstrap=True, oob_score=True, random_state=46, n_jobs=-1)))

        if self.ensemble_diversity_force and len(models) > 1:
            logger.info("Ensemble: %d models %s", len(models), [n for n, _ in models])

        return models

    # ------------------------------------------------------------------
    def _build_single_model(self, n_estimators, max_depth):
        # Delegates to alpha.base (identical spec, incl. n_jobs=-1 on xgb).
        return build_single_model(self.model_type, n_estimators, max_depth)

    # ------------------------------------------------------------------
    def _train_ensemble(self, models, X_train, y_train, X_test,
                        train_index, test_index, current_regime,
                        sample_weight=None):
        n_models    = len(models)
        model_names = [name for name, _ in models]

        fwd = 21 if self.target_type == 'vol_adj_21d' else (5 if '5d' in str(self.target_type) else 1)
        val_size = max(int(len(X_train) * self.ensemble_validation_pct), 50)
        purge_size = max(fwd, int(val_size * 0.2))
        train_end, val_start, use_val = purged_train_val_bounds(
            len(X_train), self.ensemble_validation_pct, 50, purge_size)

        if not use_val:
            logger.warning(
                "Insufficient training rows (%d) for a purged ensemble "
                "validation split; using equal ensemble weights.",
                len(X_train))

        if use_val:
            X_tr  = X_train[:train_end]
            X_val = X_train[val_start:]
            y_tr  = y_train.iloc[:train_end]
            y_val = y_train.iloc[val_start:]
            if sample_weight is not None:
                sw_tr  = sample_weight[:train_end]
                sw_val = sample_weight[val_start:]
            else:
                sw_tr  = None
                sw_val = None
        else:
            X_tr, X_val = X_train, X_train.iloc[:0]
            y_tr, y_val = y_train, y_train.iloc[:0]
            sw_tr, sw_val = sample_weight, None

        # Use shared training helper
        val_preds, test_preds, oob_scores = fit_ensemble_models(
            models, X_tr, y_tr, X_val, y_val,
            X_train, y_train, X_test,
            sample_weight_full=sample_weight,
            sw_tr=sw_tr, sw_val=sw_val,
        )

        # --- Scoring and weighting (identical to original) ---
        metrics = {}
        if use_val:
            for name in model_names:
                pred    = val_preds[name]
                dir_acc = float(np.mean(np.sign(pred) == np.sign(y_val)))
                if y_val.std() > 0:
                    simulated = np.where(np.sign(pred) == np.sign(y_val),
                                         np.abs(y_val), -np.abs(y_val))
                    sharpe = (float(simulated.mean() / simulated.std()) * np.sqrt(TRADING_DAYS)
                              if simulated.std() > 0 else 0.0)
                else:
                    sharpe = 0.0
                try:
                    valid = np.isfinite(y_val) & np.isfinite(pred)
                    if valid.sum() > 10:
                        rank_corr = max(float(spearmanr(pred[valid], y_val[valid])[0]), 0.0) \
                            if len(np.unique(pred[valid])) > 1 else 0.0
                    else:
                        rank_corr = 0.0
                except Exception:
                    valid = np.isfinite(y_val) & np.isfinite(pred)
                    if valid.sum() > 10:
                        rp = np.argsort(np.argsort(pred[valid])).astype(float)
                        ra = np.argsort(np.argsort(y_val[valid])).astype(float)
                        rank_corr = max(float(np.corrcoef(rp, ra)[0, 1]), 0.0) \
                            if len(np.unique(pred[valid])) > 1 else 0.0
                    else:
                        rank_corr = 0.0
                mse = float(np.mean((pred - y_val) ** 2))
                metrics[name] = {
                    'dir_acc': dir_acc, 'sharpe': sharpe,
                    'rank_corr': rank_corr, 'mse': mse,
                    'oob': oob_scores.get(name, 0.0)}

        corr_matrix = np.zeros((n_models, n_models))
        if use_val:
            for i, ni in enumerate(model_names):
                for j, nj in enumerate(model_names):
                    if i != j:
                        corr_matrix[i, j] = float(np.corrcoef(val_preds[ni], val_preds[nj])[0, 1])

        diversity_penalty = {}
        for i, name in enumerate(model_names):
            corr_vals = [corr_matrix[i, j] for j in range(n_models) if i != j]
            finite_corrs = [c for c in corr_vals if np.isfinite(c)]
            avg_corr = float(np.mean(finite_corrs)) if finite_corrs else 0.0
            diversity_penalty[name] = max(0.0, avg_corr - self.ensemble_max_correlation)

        weighting = self.ensemble_weighting
        if not use_val:
            # No validation slice: never select on uninformative/leaky metrics.
            weighting = 'equal'
        if weighting == 'equal':
            raw_weights = {n: 1.0 / n_models for n in model_names}
        elif weighting == 'sharpe':
            raw_scores = {n: metrics[n]['sharpe'] * (1 - diversity_penalty[n]) for n in model_names}
            score_values = np.array([raw_scores[n] for n in model_names])
            score_values = score_values - score_values.max()
            exp_scores   = np.exp(score_values)
            exp_total    = exp_scores.sum()
            raw_weights  = {n: float(exp_scores[i] / exp_total) for i, n in enumerate(model_names)}
        elif weighting == 'rank':
            scores = {n: metrics[n]['rank_corr'] * (1 - diversity_penalty[n]) for n in model_names}
            total  = sum(scores.values())
            raw_weights = {n: scores[n] / total if total > 0 else 1.0 / n_models for n in model_names}
        else:
            raw_weights = {n: 1.0 / n_models for n in model_names}

        n_models = len(model_names)
        floor   = min(self.ensemble_stability_floor, 1.0 / n_models)
        adj     = {n: max(w, floor) for n, w in raw_weights.items()}
        total   = sum(adj.values())
        weights = {n: w / total for n, w in adj.items()}

        pred_scaled  = average_ensemble(test_preds, model_names, weights)

        if not hasattr(self, '_ensemble_print_count'):
            self._ensemble_print_count = 0
        self._ensemble_print_count += 1
        if self._ensemble_print_count == 1 or self._ensemble_print_count % 25 == 0:
            logger.info("Ensemble [%s] (window %d): " +
                  ", ".join([f"{n}={w:.2f}" for n, w in sorted(weights.items(), key=lambda x: -x[1])]))

        diagnostics = {
            'metrics': metrics, 'raw_weights': raw_weights,
            'final_weights': weights, 'diversity_penalty': diversity_penalty,
            'correlation_matrix': corr_matrix.tolist(),
            'weighting_scheme': weighting, 'regime': current_regime}

        return pred_scaled, weights, diagnostics

    def _add_technical_features(self, df: pd.DataFrame,
                                factors: pd.DataFrame = None) -> None:
        """
        Add all ML features to ``df`` **in place**.
        Delegates to the central FeatureEngineer.
        """
        engineer = FeatureEngineer()
        engineer.add_technical_features(df, factors=factors,
                                        vol_window=self.vol_window)
                    
    # ------------------------------------------------------------------
    def prepare_features(self, data_dict: Dict[str, pd.DataFrame],
                         factors: pd.DataFrame = None,
                         vix: pd.DataFrame = None,
                         cross_asset: Dict[str, pd.Series] = None,
                         sentiment: Dict[str, pd.Series] = None) -> pd.DataFrame:
        """
        Prepare features for a single-ticker model.
        NEVER modifies the caller's DataFrames.
        Optionally applies cross-sectional normalization if use_cross_sectional=True
        and more than one ticker is present.
        """
        if not data_dict:
            return pd.DataFrame()

        core_indicators = ['RSI', 'MACD', 'BB', 'ATR', 'VWAP', 'OBV',
                           'Stoch', 'CCI', 'ADX', 'MFI']
        tech_features = []

        for ticker, df_orig in data_dict.items():
            # FIX: always copy — never mutate caller's DataFrame
            df = df_orig.copy()
            self._add_technical_features(df, factors)


            indicator_cols = [
                col for col in df.columns
                if any(x in col for x in core_indicators)
                or col in [
                    # Original vol features
                    'delta_vol_5d', 'delta_vol_5d_pct', 'vol_regime',
                    # JT momentum (added in previous review)
                    'ret_1m', 'ret_3m', 'ret_6m', 'ret_12m', 'ret_mom', 'ret_rev',
                    # Amihud liquidity
                    'amihud_10d', 'amihud_21d', 'amihud_trend',
                    # Overnight / intraday
                    'ret_overnight', 'ret_intraday', 'gap_avg_21d',
                    'gap_vol_21d', 'gap_ratio',
                    # Abnormal volume
                    'abnormal_vol', 'vol_direction', 'vol_up_streak', 'vol_dn_streak',
                    # Autocorrelation
                    'ac_lag1', 'ac_lag5', 'ac_lag21', 'ac_regime',
                    # Parkinson vol
                    'vol_parkinson', 'vol_pk_ratio',
                    # VoV
                    'vov_21d', 'vov_ratio',
                    # Skewness / kurtosis
                    'ret_skew_63d', 'ret_kurt_63d', 'ret_skew_21d', 'skew_flag',
                    # FF factor momentum
                    'beta_Mkt_RF', 'fmom_Mkt_RF', 'fexp_Mkt_RF',
                    'beta_SMB',    'fmom_SMB',    'fexp_SMB',
                    'beta_HML',    'fmom_HML',    'fexp_HML',
                ]
            ]
            if indicator_cols:
                tech = df[indicator_cols].add_prefix(f'{ticker}_')
                tech_features.append(tech)

        if not tech_features:
            return pd.DataFrame()

        common_idx = tech_features[0].index
        for tf in tech_features[1:]:
            common_idx = common_idx.intersection(tf.index)
        tech_df = pd.concat([tf.loc[common_idx] for tf in tech_features], axis=1)

        # --- Cross-sectional normalization ---
        if self.use_cross_sectional and len(data_dict) > 1:
            tech_df = self._apply_cross_sectional_normalization(
                tech_df, list(data_dict.keys()))

        # --- Macro features ---
        macro_features = pd.DataFrame(index=tech_df.index)
        if factors is not None and not factors.empty:
            common = tech_df.index.intersection(factors.index)
            macro_features = factors.loc[common].copy().add_prefix('factor_')

        if vix is not None and not vix.empty and 'Returns' in vix.columns:
            common  = tech_df.index.intersection(vix.index)
            vix_ret = vix.loc[common, 'Returns'].rename('VIX_returns')
            macro_features = macro_features.join(vix_ret, how='inner')

        if self.macro_norm_window > 0 and not macro_features.empty:
            rmean  = macro_features.rolling(self.macro_norm_window, min_periods=20).mean()
            rstd   = macro_features.rolling(self.macro_norm_window, min_periods=20).std()
            macro_features = ((macro_features - rmean) / (rstd + 1e-8)).fillna(0)

        combined = tech_df.join(macro_features, how='inner')

        if cross_asset:
            cross_df = pd.DataFrame(index=combined.index)
            for name, series in cross_asset.items():
                cross_df[name] = series.reindex(combined.index, method='ffill').shift(1)
            combined = combined.join(cross_df, how='left')

        if self.create_interactions and not macro_features.empty and not tech_df.empty:
            for m in macro_features.columns:
                for t in tech_df.columns:
                    combined[f'{m}_x_{t}'] = combined[m] * combined[t]

        return combined

    # ------------------------------------------------------------------
    def _apply_cross_sectional_normalization(
            self,
            tech_df: pd.DataFrame,
            tickers: List[str]) -> pd.DataFrame:
        """Z‑score normalise each feature across tickers per date, using shared helper."""
        # Convert wide format to long MultiIndex
        long_parts = []
        for ticker in tickers:
            prefix = f'{ticker}_'
            cols = [col for col in tech_df.columns if col.startswith(prefix)]
            if not cols:
                continue
            sub = tech_df[cols].copy()
            sub.columns = [c[len(prefix):] for c in cols]  # strip ticker prefix
            sub['ticker'] = ticker
            sub = sub.reset_index().rename(columns={sub.index.name or 'index': 'date'}).set_index(['date', 'ticker'])
            long_parts.append(sub)
        long_df = pd.concat(long_parts).sort_index()
        # Apply shared normalization
        norm_long = FeatureEngineer.cross_sectional_normalize(long_df)
        # Convert back to wide format
        wide_parts = []
        for ticker in tickers:
            if ticker not in norm_long.index.get_level_values('ticker'):
                continue
            sub = norm_long.xs(ticker, level='ticker')
            sub.columns = [f'{ticker}_{col}' for col in sub.columns]
            wide_parts.append(sub)
        result = pd.concat(wide_parts, axis=1).reindex(tech_df.index)
        result = result.fillna(tech_df)  # fallback for single ticker or missing data
        return result

    # ------------------------------------------------------------------
    def prepare_features_cross_sectional(
            self,
            data_dict: Dict[str, pd.DataFrame],
            factors: pd.DataFrame = None,
            vix: pd.DataFrame = None,
            cross_asset: Dict[str, pd.Series] = None) -> Dict[str, pd.DataFrame]:
        """
        Prepare and cross-sectionally normalize features for ALL tickers.

        Returns a dict {ticker: normalized_feature_df} where each ticker's
        features have been z-scored against all other tickers on each date.
        This is the input for generate_signals_cross_sectional.
        """
        # Step 1: raw features per ticker
        raw: Dict[str, pd.DataFrame] = {}
        core_indicators = ['RSI', 'MACD', 'BB', 'ATR', 'VWAP', 'OBV',
                           'Stoch', 'CCI', 'ADX', 'MFI']

        for ticker, df_orig in data_dict.items():
            df = df_orig.copy()
            self._add_technical_features(df, factors)

            indicator_cols = [
                col for col in df.columns
                if any(x in col for x in core_indicators)
                or col in [
                    'delta_vol_5d', 'delta_vol_5d_pct', 'vol_regime',
                    'ret_1m', 'ret_3m', 'ret_6m', 'ret_12m', 'ret_mom', 'ret_rev',
                    'amihud_10d', 'amihud_21d', 'amihud_trend',
                    'ret_overnight', 'ret_intraday', 'gap_avg_21d',
                    'gap_vol_21d', 'gap_ratio',
                    'abnormal_vol', 'vol_direction', 'vol_up_streak', 'vol_dn_streak',
                    'ac_lag1', 'ac_lag5', 'ac_lag21', 'ac_regime',
                    'vol_parkinson', 'vol_pk_ratio',
                    'vov_21d', 'vov_ratio',
                    'ret_skew_63d', 'ret_kurt_63d', 'ret_skew_21d', 'skew_flag',
                    'beta_Mkt_RF', 'fmom_Mkt_RF', 'fexp_Mkt_RF',
                    'beta_SMB',    'fmom_SMB',    'fexp_SMB',
                    'beta_HML',    'fmom_HML',    'fexp_HML',
                ]
            ]
            if indicator_cols:
                raw[ticker] = df[indicator_cols].copy()

        if not raw:
            return {}

        # Step 2: find the common date range
        common_idx = None
        for df in raw.values():
            common_idx = df.index if common_idx is None else common_idx.intersection(df.index)
        if common_idx is None or len(common_idx) == 0:
            return {}

        raw = {t: df.loc[common_idx] for t, df in raw.items()}

        # Step 3: cross-sectional z-score per feature per date
        all_feat_names: Dict[str, List[str]] = {}  # {base_feat: [tickers]}
        for ticker, df in raw.items():
            for col in df.columns:
                all_feat_names.setdefault(col, []).append(ticker)

        normalized = {ticker: df.copy() for ticker, df in raw.items()}

        for feat, tickers_with_feat in all_feat_names.items():
            if len(tickers_with_feat) < 2:
                continue
            pivot = pd.concat(
                [raw[t][feat].rename(t) for t in tickers_with_feat
                 if feat in raw[t].columns],
                axis=1)
            cs_mean = pivot.mean(axis=1)
            cs_std  = pivot.std(axis=1).replace(0, np.nan)
            normed  = pivot.sub(cs_mean, axis=0).div(cs_std, axis=0).fillna(0)
            for ticker in tickers_with_feat:
                if feat in normalized[ticker].columns and ticker in normed.columns:
                    normalized[ticker][feat] = normed[ticker]

        # Step 4: add macro features to each ticker
        for ticker in list(normalized.keys()):
            df = normalized[ticker]
            if factors is not None and not factors.empty:
                common = df.index.intersection(factors.index)
                macro  = factors.loc[common].copy().add_prefix('factor_')
                if self.macro_norm_window > 0:
                    rmean = macro.rolling(self.macro_norm_window, min_periods=20).mean()
                    rstd  = macro.rolling(self.macro_norm_window, min_periods=20).std()
                    macro = ((macro - rmean) / (rstd + 1e-8)).fillna(0)
                df = df.join(macro, how='left')

            if vix is not None and not vix.empty and 'Returns' in vix.columns:
                common  = df.index.intersection(vix.index)
                vix_ret = vix.loc[common, 'Returns'].rename('VIX_returns')
                df = df.join(vix_ret, how='left')

            if cross_asset:
                for name, series in cross_asset.items():
                    df[name] = series.reindex(df.index, method='ffill').shift(1)

            normalized[ticker] = df.fillna(0)

        return normalized

    # ------------------------------------------------------------------
    def walk_forward_fit_predict(self, features: pd.DataFrame,
                                 target: pd.Series,
                                 train_window: int = 756,
                                 test_window: int = 21,
                                 purge_window: int = None,
                                 embargo_window: int = None,
                                 retune_every: int = 0) -> pd.Series:
        if purge_window is None:
            purge_window = self.purge_window

        if embargo_window is None:
            embargo_window = max(0, purge_window // 2)

        self._check_availability()
        self.feature_names          = features.columns.tolist()
        self._feature_names_updated = False

        common_idx = features.index.intersection(target.index)
        features   = features.loc[common_idx]
        target     = target.loc[common_idx]

        n = len(features)
        if n < train_window + test_window:
            raise ValueError(
                f"Not enough data ({n} rows) for walk-forward "
                f"(need {train_window + test_window}).")

        signal = pd.Series(np.nan, index=features.index, dtype=float)

        # Use the shared walk‑forward split generator
        unique_dates = features.index   # single-ticker index is DatetimeIndex

        total_windows = sum(1 for _ in walk_forward_split(
            unique_dates, train_window, test_window,
            purge_window, embargo_window))
        logger.info("Walk-forward: %d windows  (train=%d, test=%d, purge=%d)",
                     total_windows, train_window, test_window, purge_window)

        last_progress    = -1
        window_idx       = 0
        next_tune_window = 1 if (self.tune_params and retune_every > 0) else float('inf')
        model            = None

        for train_dates, test_dates in walk_forward_split(
                unique_dates, train_window, test_window,
                purge_window, embargo_window):

            window_idx += 1

            pct = min(int(100 * window_idx / max(total_windows, 1)), 100)
            if pct // 10 > last_progress:
                last_progress = pct // 10
                logger.info("Window %d/%d  (%d%%)", window_idx, total_windows, pct)

            self.feature_names          = features.columns.tolist()
            self._feature_names_updated = False

            train_mask = features.index.isin(train_dates)
            test_mask  = features.index.isin(test_dates)

            X_train_raw = features.loc[train_mask].copy()
            y_train     = target.loc[train_mask].copy()
            X_test_raw  = features.loc[test_mask].copy()

            if X_train_raw.empty or X_test_raw.empty:
                continue

            # Regime augmentation
            if self.use_regime_detection and config.SKLEARN_AVAILABLE and len(X_train_raw) > 100:
                from sklearn.mixture import GaussianMixture
                _sc = StandardScaler()
                Xtr_reg = _sc.fit_transform(X_train_raw)
                Xte_reg = _sc.transform(X_test_raw)
                gmm = GaussianMixture(n_components=self.n_regimes, random_state=42)
                reg_tr = gmm.fit_predict(Xtr_reg)
                reg_te = gmm.predict(Xte_reg)
                d_tr = pd.get_dummies(reg_tr, prefix='regime').astype(float)
                d_te = pd.get_dummies(reg_te, prefix='regime').astype(float)
                for col in d_tr.columns:
                    if col not in d_te.columns:
                        d_te[col] = 0.0
                d_te = d_te[d_tr.columns]
                X_train = np.hstack([X_train_raw.values, d_tr.values])
                X_test  = np.hstack([X_test_raw.values,  d_te.values])
                if not self._feature_names_updated:
                    self.feature_names += d_tr.columns.tolist()
                    self._feature_names_updated = True
            else:
                X_train = X_train_raw.values
                X_test  = X_test_raw.values

            # Hyperparameter tuning
            tuned_n = self.n_estimators
            tuned_d = self.max_depth

            if self.tune_params and window_idx >= next_tune_window and len(X_train) > 100 \
                    and int(len(X_train) * 0.8) > purge_window:
                logger.info("Tuning (window %d)...", window_idx)
                split     = int(len(X_train) * 0.8)
                # Leave a purge gap between tuning train and validation
                # slices so forward-return labels do not leak.
                X_tr_t    = X_train[:split - purge_window]
                y_tr_t    = y_train.iloc[:split - purge_window]
                X_val_t   = X_train[split:]
                y_val_t   = y_train.iloc[split:]
                _sc2      = StandardScaler()
                X_tr_ts   = _sc2.fit_transform(X_tr_t)
                X_val_ts  = _sc2.transform(X_val_t)
                bp = self.tune_hyperparameters(X_tr_ts, y_tr_t, X_val_ts, y_val_t)
                if bp:
                    tuned_n = bp.get('n_estimators', self.n_estimators)
                    tuned_d = bp.get('max_depth',    self.max_depth)
                next_tune_window = (window_idx + retune_every
                                    if retune_every > 0 else float('inf'))

            X_train_scaled, X_test_scaled = fit_scale_pair(
                X_train, X_test,
                (self.feature_names[:X_train.shape[1]],
                 self.feature_names[:X_test.shape[1]]))

            # ------------------------------------------------------------------
            # Adaptive half-life selection – pick best recency bias on val set
            # ------------------------------------------------------------------
            n_train       = len(X_train_scaled)
            half_life     = 252
            hl_options    = [63, 126, 252, 504]
            if n_train > 200 and model is not None and not isinstance(model, list) \
                    and int(n_train * 0.8) > purge_window:
                split_hl = int(n_train * 0.8)
                # Leave a purge gap between half-life selection train and
                # validation slices so forward-return labels do not leak.
                X_tr_hl = X_train_scaled[:split_hl - purge_window]
                y_tr_hl = y_train.iloc[:split_hl - purge_window]
                X_val_hl = X_train_scaled[split_hl:]
                y_val_hl = y_train.iloc[split_hl:]
                best_r2 = -np.inf
                for hl in hl_options:
                    decay = np.exp(-np.log(2) / hl * np.arange(len(X_tr_hl) - 1, -1, -1))
                    sw = decay / decay.sum() * len(X_tr_hl)
                    m = self._build_single_model(self.n_estimators, self.max_depth)
                    try:
                        m.fit(X_tr_hl, y_tr_hl, sample_weight=sw)
                    except TypeError:
                        m.fit(X_tr_hl, y_tr_hl)
                    p = m.predict(X_val_hl)
                    r2 = np.corrcoef(p, y_val_hl)[0, 1] ** 2 if len(np.unique(p)) > 1 else 0
                    if r2 > best_r2:
                        best_r2 = r2
                        half_life = hl

            # ------------------------------------------------------------------
            # Exponential sample weight decay — recency bias.
            # ------------------------------------------------------------------
            decay_exp     = np.exp(
                -np.log(2) / half_life * np.arange(n_train - 1, -1, -1)
            )
            sample_weight = decay_exp / decay_exp.sum() * n_train

            # Target scaling
            scaling_applied = False
            scaling_params  = {}
            if self.model_type in ('xgb', 'lgb', 'rf'):
                y_train_scaled = y_train
            else:
                y_med = y_train.median()
                y_mad = (y_train - y_med).abs().median()
                if y_mad > 1e-8:
                    y_train_scaled  = (y_train - y_med) / y_mad
                    scaling_applied = True
                    scaling_params  = {'center': y_med, 'scale': y_mad}
                else:
                    y_train_scaled  = y_train - y_med
                    scaling_applied = True
                    scaling_params  = {'center': y_med, 'scale': 1.0}

            # Regime detection for ensemble adaptation
            current_regime = 'normal'
            vix_level      = None
            if self.ensemble_regime_adapt and self.vix_data is not None:
                try:
                    train_end_date = train_dates[-1]
                    vix_s = (self.vix_data['Returns']
                             if 'Returns' in self.vix_data.columns
                             else self.vix_data.iloc[:, 0])
                    vix_tr = vix_s.loc[:train_end_date].dropna()
                    if len(vix_tr) >= 20:
                        vix_level = float(vix_tr.iloc[-1])
                        vix_rol   = vix_tr.rolling(21, min_periods=5).mean().dropna()
                        vix_med   = vix_rol.median() if len(vix_rol) else vix_tr.median()
                        vix_75    = vix_rol.quantile(0.75) if len(vix_rol) else vix_tr.quantile(0.75)
                        if vix_level > vix_75:
                            current_regime = 'high_vol'
                        elif vix_level < vix_med * 0.8:
                            current_regime = 'low_vol'
                except Exception:
                    pass

            model = self._build_model(tuned_n, tuned_d, current_regime, vix_level)

            if isinstance(model, list):
                pred_scaled, weights, diagnostics = self._train_ensemble(
                    model, X_train_scaled, y_train_scaled, X_test_scaled,
                    features.index[train_mask],
                    features.index[test_mask],
                    current_regime,
                    sample_weight=sample_weight)
                self.ensemble_models_ = model
                self.ensemble_weights_history.append({
                    'window':  window_idx,
                    'date':    test_dates[0],
                    'weights': weights,
                    'regime':  current_regime,
                    'vix':     vix_level})
                self.ensemble_diagnostics[window_idx] = diagnostics
            else:
                try:
                    model.fit(X_train_scaled, y_train_scaled,
                              sample_weight=sample_weight)
                except TypeError:
                    model.fit(X_train_scaled, y_train_scaled)
                self.last_model       = model
                self.ensemble_models_ = None
                if hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    self.feature_importances_.append(('single', importances))
                    threshold = np.percentile(importances, 30)
                    keep = importances >= threshold
                    if 0 < keep.sum() < len(importances) and len(X_train_scaled) >= 200:
                        # Validate pruning on a time-series hold-out (last 20%)
                        split = int(len(X_train_scaled) * 0.8)
                        X_tr_f, X_val_f = X_train_scaled[:split], X_train_scaled[split:]
                        y_tr_f, y_val_f = y_train_scaled.iloc[:split], y_train_scaled.iloc[split:]
                        sw_tr_f = sample_weight[:split] if sample_weight is not None and isinstance(sample_weight, (list, np.ndarray)) and len(sample_weight) == len(X_train_scaled) else None
                        pred_base = model.predict(X_val_f)
                        r2_base = (np.corrcoef(pred_base, y_val_f)[0, 1] ** 2
                                   if len(np.unique(pred_base)) > 1 else -np.inf)
                        X_tr_p = X_tr_f.iloc[:, keep]
                        X_val_p = X_val_f.iloc[:, keep]
                        mp = self._build_single_model(tuned_n, tuned_d)
                        try:
                            mp.fit(X_tr_p, y_tr_f, sample_weight=sw_tr_f)
                        except TypeError:
                            mp.fit(X_tr_p, y_tr_f)
                        pred_p = mp.predict(X_val_p)
                        r2_p = (np.corrcoef(pred_p, y_val_f)[0, 1] ** 2
                                if len(np.unique(pred_p)) > 1 else -np.inf)
                        if r2_p >= r2_base - 0.01:
                            X_train_scaled = X_train_scaled.iloc[:, keep]
                            X_test_scaled  = X_test_scaled.iloc[:, keep]
                            self.feature_names = [n for n, m in zip(self.feature_names, keep) if m]
                            model = mp
                self.last_model = model
                pred_scaled = model.predict(X_test_scaled)

            if scaling_applied:
                pred = (pred_scaled * scaling_params.get('scale', 1.0)
                        + scaling_params.get('center', 0.0))
            else:
                pred = pred_scaled

            signal.loc[test_dates] = pred[:len(test_dates)]

        if self.last_model is not None:
            self.model = self.last_model

        signal = signal.fillna(0.0)

        if self.vol_scale and self.target_returns is not None:
            tr         = self.target_returns.reindex(signal.index, method='ffill')
            rv         = (tr.rolling(self.vol_window, min_periods=5).std()
                          .replace(0, np.nan).ffill().fillna(0.01))
            vol_scalar = (self.target_vol / (rv * np.sqrt(TRADING_DAYS))).clip(0.1, 3.0)
            signal     = (signal * vol_scalar).clip(-1.0, 1.0)

        if self.signal_type in ('binary', 'ternary'):
            eff = self.threshold
            signal = pd.Series(
                np.where(signal >  eff,  1,
                np.where(signal < -eff, -1, 0)),
                index=signal.index, dtype=float)

        signal = signal.clip(-1.0, 1.0)
        self.is_fitted = True
        return signal

    # ------------------------------------------------------------------
    def generate_signals(self, data_dict: Dict[str, pd.DataFrame],
                         factors: pd.DataFrame = None,
                         vix: pd.DataFrame = None,
                         cross_asset: Dict[str, pd.Series] = None,
                         target_returns: pd.Series = None,
                         train_window: int = 756,
                         test_window: int = 21) -> pd.Series:
        """
        Per-ticker model. Supports target types:
        raw_1d, vol_adj_5d, vol_adj_21d (NEW — lower microstructure noise), binary_5d.
        """
        self.vix_data = vix
        features = self.prepare_features(data_dict, factors, vix, cross_asset)
        if features.empty:
            logger.warning("prepare_features returned empty DataFrame.")
            return pd.Series(0.0, index=pd.DatetimeIndex([]))

        if target_returns is None:
            raise ValueError("target_returns must be provided.")

        self.target_returns = target_returns
        common   = features.index.intersection(target_returns.index)
        features = features.loc[common]

        if self.target_type == 'raw_1d':
            target_raw = target_returns.loc[common].shift(-1).dropna()
            common_idx = features.index.intersection(target_raw.index)
            features   = features.loc[common_idx]
            target     = target_raw.loc[common_idx]

        elif self.target_type in ('vol_adj_5d', 'vol_adj_21d'):
            fwd = 21 if self.target_type == 'vol_adj_21d' else 5
            target_raw = target_returns.rolling(fwd).sum().shift(-fwd).dropna()
            common_idx = features.index.intersection(target_raw.index)
            features   = features.loc[common_idx]
            target_raw = target_raw.loc[common_idx]
            vol_s      = (target_returns
                          .rolling(self.vol_window, min_periods=5).std()
                          .reindex(target_raw.index, method='ffill'))
            zero_mask  = (vol_s == 0)
            if zero_mask.any():
                vol_s = vol_s.where(~zero_mask, vol_s.expanding().median())
            vol_s   = vol_s.fillna(0.01)
            target  = (target_raw / vol_s).clip(-3.0, 3.0)
            target  = target.replace([np.inf, -np.inf], np.nan).dropna()
            c2      = features.index.intersection(target.index)
            features = features.loc[c2]
            target   = target.loc[c2]

        elif self.target_type == 'binary_5d':
            target_raw = target_returns.rolling(5).sum().shift(-5).dropna()
            common_idx = features.index.intersection(target_raw.index)
            features   = features.loc[common_idx]
            target_raw = target_raw.loc[common_idx]
            vol_s      = (target_returns
                          .rolling(self.vol_window, min_periods=5).std()
                          .reindex(target_raw.index, method='ffill'))
            zero_mask  = (vol_s == 0)
            if zero_mask.any():
                vol_s = vol_s.where(~zero_mask, vol_s.expanding().median())
            vol_s  = vol_s.fillna(0.01)
            norm   = (target_raw / vol_s).clip(-3.0, 3.0)
            target = pd.Series(0, index=norm.index)
            target[norm >  0.5] =  1
            target[norm < -0.5] = -1
            target = target[target != 0]
            c2     = features.index.intersection(target.index)
            features = features.loc[c2]
            target   = target.loc[c2]
        else:
            raise ValueError(f"Unknown target_type: {self.target_type}")

        mask     = features.notna().all(axis=1) & target.notna()
        features = features.loc[mask]
        target   = target.loc[mask]

        if len(features) < train_window + test_window:
            logger.warning("Not enough data (%d rows). Returning zero signal.", len(features))
            return pd.Series(0.0, index=features.index)

        if self.target_type == 'raw_1d':
            fwd = 1
        elif self.target_type in ('vol_adj_5d', 'vol_adj_21d'):
            fwd = 21 if self.target_type == 'vol_adj_21d' else 5
        elif self.target_type == 'binary_5d':
            fwd = 5
        else:
            fwd = 0

        return self.walk_forward_fit_predict(
            features, target,
            train_window=train_window,
            test_window=test_window,
            purge_window=max(self.purge_window, fwd + self.embargo_window),
            embargo_window=self.embargo_window,
            retune_every=self.retune_every)

    # ------------------------------------------------------------------
    def generate_signals_cross_sectional(
            self,
            data_dict: Dict[str, pd.DataFrame],
            factors: pd.DataFrame = None,
            vix: pd.DataFrame = None,
            cross_asset: Dict[str, pd.Series] = None,
            target_returns_dict: Dict[str, pd.Series] = None,
            train_window: int = 756,
            test_window: int = 21) -> pd.Series:
        """
        Train ONE shared model across ALL tickers simultaneously.
        Features are cross-sectionally normalized.
        Target: vol-adjusted forward returns, stacked across all tickers.

        Returns pd.Series with MultiIndex (date, ticker) of signals.
        """
        if target_returns_dict is None:
            raise ValueError("target_returns_dict must be provided "
                             "(dict of {ticker: return_series}).")

        self.vix_data = vix
        logger.info("Preparing cross-sectionally normalized features...")
        features_by_ticker = self.prepare_features_cross_sectional(
            data_dict, factors, vix, cross_asset)

        if not features_by_ticker:
            logger.warning("No features generated.")
            return pd.Series(dtype=float)

        fwd = 21 if self.target_type == 'vol_adj_21d' else (5 if '5d' in str(self.target_type) else 1)

        # Stack features and targets into MultiIndex DataFrames
        feat_list       = []
        target_list     = []
        raw_target_list = []

        for ticker, feat_df in features_by_ticker.items():
            if ticker not in target_returns_dict:
                continue
            ret = target_returns_dict[ticker]

            # Forward return target (raw, not vol‑adjusted)
            target_raw = ret.rolling(fwd).sum().shift(-fwd).dropna()
            vol_s      = (ret.rolling(self.vol_window, min_periods=5).std()
                          .reindex(target_raw.index, method='ffill').shift(1)
                          .fillna(0.01))
            vol_s      = vol_s.replace(0, 0.01)
            tgt        = (target_raw / vol_s).clip(-3.0, 3.0).replace(
                [np.inf, -np.inf], np.nan).dropna()

            common = feat_df.index.intersection(tgt.index)
            if len(common) < 100:
                continue

            f_df = feat_df.loc[common].copy()
            t_s  = tgt.loc[common].copy()
            # Raw target for IC computation
            raw_t = target_raw.loc[common].copy()

            # Add ticker index level
            f_df.index = pd.MultiIndex.from_arrays(
                [f_df.index, [ticker] * len(f_df)], names=['date', 'ticker'])
            t_s.index = pd.MultiIndex.from_arrays(
                [t_s.index,  [ticker] * len(t_s)],  names=['date', 'ticker'])
            raw_t.index = pd.MultiIndex.from_arrays(
                [raw_t.index, [ticker] * len(raw_t)], names=['date', 'ticker'])

            feat_list.append(f_df)
            target_list.append(t_s)
            raw_target_list.append(raw_t)

        if not feat_list:
            logger.warning("No valid ticker data for cross-sectional model.")
            return pd.Series(dtype=float)

        all_features    = pd.concat(feat_list).sort_index()
        all_targets     = pd.concat(target_list).sort_index()
        all_raw_targets = pd.concat(raw_target_list).sort_index()

        # Align features with vol‑adjusted target
        common_idx   = all_features.index.intersection(all_targets.index)
        all_features = all_features.loc[common_idx]
        all_targets  = all_targets.loc[common_idx]

        # Align raw target to the same common index
        all_raw_targets = all_raw_targets.reindex(common_idx)

        logger.info("Stacked features: %s  (%d dates, %d tickers)",
                    all_features.shape,
                    all_features.index.get_level_values('date').nunique(),
                    all_features.index.get_level_values('ticker').nunique())

        # Run walk-forward on the stacked dataset
        signals_stacked = self._walk_forward_cross_sectional(
            all_features, all_targets,
            raw_target=all_raw_targets,
            train_window=train_window,
            test_window=test_window)

        return signals_stacked

    # ------------------------------------------------------------------
    def _walk_forward_cross_sectional(
            self,
            features: pd.DataFrame,
            target: pd.Series,
            raw_target: pd.Series = None,
            train_window: int = 756,
            test_window: int = 21) -> pd.Series:
        self._check_availability()
        self.feature_names = features.columns.tolist()

        dates   = features.index.get_level_values('date').unique().sort_values()
        n_dates = len(dates)

        if n_dates < train_window + test_window:
            raise ValueError(
                f"Not enough dates ({n_dates}) for walk-forward "
                f"(need {train_window + test_window}).")

        signal        = pd.Series(np.nan, index=features.index, dtype=float)
        all_dates_col = features.index.get_level_values('date')

        fwd = 21 if self.target_type == 'vol_adj_21d' else (5 if '5d' in str(self.target_type) else 1)
        purge_window   = max(fwd + self.embargo_window, 1)
        embargo_window = self.embargo_window

        total_windows = sum(1 for _ in walk_forward_split(
            dates, train_window, test_window, purge_window, embargo_window))
        logger.info("Cross-sectional walk-forward: %d windows", total_windows)

        window_idx    = 0
        last_progress = -1

        for train_dates, test_dates in walk_forward_split(
                dates, train_window, test_window,
                purge_window, embargo_window):

            window_idx += 1
            pct = int(100 * window_idx / max(total_windows, 1))
            if pct // 10 > last_progress:
                last_progress = pct // 10
                logger.info("Window %d/%d (%d%%)", window_idx, total_windows, pct)

            train_mask = all_dates_col.isin(train_dates)
            test_mask  = all_dates_col.isin(test_dates)

            X_train = features.loc[train_mask]
            y_train = target.loc[train_mask]
            X_test  = features.loc[test_mask]

            if X_train.empty or X_test.empty:
                continue

            X_train_scaled, X_test_scaled = fit_scale_pair(
                X_train, X_test,
                (X_train.columns, X_test.columns),
                (X_train.index, X_test.index))

            y_mean = y_train.mean()
            y_std  = y_train.std()
            y_train_sc = (y_train - y_mean) / y_std if y_std > 1e-8 else y_train

            model = self._build_model()

            if isinstance(model, list):
                pred_sc, weights, diagnostics = self._train_ensemble(
                    model, X_train_scaled, y_train_sc, X_test_scaled,
                    X_train.index, X_test.index, 'normal')
                self.last_model       = model[0][1] if model else None
                self.ensemble_models_ = model
            else:
                model.fit(X_train_scaled, y_train_sc)
                pred_sc               = model.predict(X_test_scaled)
                self.last_model       = model
                self.ensemble_models_ = None

            pred = pred_sc * y_std + y_mean if y_std > 1e-8 else pred_sc

            test_idx = X_test.index
            n_fill   = min(len(pred), len(test_idx))
            signal.loc[test_idx[:n_fill]] = pred[:n_fill]

            # IC tracking
            try:
                from scipy.stats import spearmanr as _spearmanr
                if raw_target is not None and raw_target.index.isin(test_idx).any():
                    y_actual_test = raw_target.loc[test_idx[:n_fill]]
                else:
                    y_actual_test = target.loc[test_idx[:n_fill]]
                pred_trimmed  = pred[:n_fill]
                if len(y_actual_test) >= 5 and len(pred_trimmed) >= 5:
                    ic_val, _ = _spearmanr(pred_trimmed, y_actual_test.values)
                    ic_val    = float(ic_val) if np.isfinite(ic_val) else 0.0
                else:
                    ic_val = 0.0

                if not hasattr(self, 'ic_history_cs'):
                    self.ic_history_cs = []
                self.ic_history_cs.append({
                    'window':    window_idx,
                    'date':      test_dates[0],
                    'ic':        ic_val,
                    'n_samples': n_fill,
                })

                if len(self.ic_history_cs) >= 5 and window_idx % 5 == 0:
                    recent_ics = [x['ic'] for x in self.ic_history_cs[-5:]]
                    ic_mean    = float(np.mean(recent_ics))
                    ic_std     = float(np.std(recent_ics)) + 1e-8
                    icir       = ic_mean / ic_std
                    logger.info("IC window %d: %.3f  5-win mean=%.3f  ICIR=%.2f",
                                 window_idx, ic_val, ic_mean, icir)
                    if all(x < -0.05 for x in recent_ics):
                        logger.warning("IC negative 5 consecutive windows — model may have lost edge. Consider switching target to shorter horizon (vol_adj_5d).")
            except Exception as e:
                logger.warning("IC tracking failed for window %d: %s", window_idx, e)

        if self.last_model is not None:
            self.model = self.last_model

        if hasattr(self, 'ic_history_cs') and self.ic_history_cs:
            all_ics = [x['ic'] for x in self.ic_history_cs]
            ic_mean = float(np.mean(all_ics))
            ic_std  = float(np.std(all_ics)) + 1e-8
            icir    = ic_mean / ic_std
            ic_pos  = sum(1 for x in all_ics if x > 0)
            logger.info("Cross-sectional IC Summary: mean=%.3f  std=%.3f  ICIR=%.2f  positive=%d/%d windows",
                         ic_mean, ic_std, icir, ic_pos, len(all_ics))
            if ic_mean > 0.02:
                logger.info("Positive IC — signal is adding cross-sectional value.")
            elif ic_mean > -0.02:
                logger.warning("Near-zero IC — signal is marginal. Add more orthogonal features (autocorrelation, Amihud).")
            else:
                logger.warning("Negative IC — signal is destroying value. Check feature engineering or shorten prediction horizon.")

        signal = signal.fillna(0.0).clip(-1.0, 1.0)
        self.is_fitted = True
        return signal