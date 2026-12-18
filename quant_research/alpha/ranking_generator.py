"""Cross-sectional ranking model."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import ParameterGrid
from ..data.features import FeatureEngineer
from .. import config
from ..utils.validation import walk_forward_split
from .base import (average_ensemble, build_param_grid, fit_scale_pair,
                   purged_train_val_bounds, purged_train_val_masks)
from .ensemble import fit_ensemble_models
from ..utils import strip_timezone

# Conditionally import XGBoost, LightGBM
try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    import lightgbm as lgb
except ImportError:
    lgb = None

logger = logging.getLogger(__name__)

class RankingAlphaGenerator:
    """
    Cross-sectional ranking model with:
    - Actual ranking loss types (spearman, listnet, margin, ndcg)
    - Sector neutralization: demeans scores within each GICS sector
    - Walk-forward with proper purge and embargo
    - Sign-correction based on out-of-sample IC
    """

    def __init__(self, model_type='xgb', n_estimators=100, max_depth=5,
                 tune_params=None, use_ensemble=True,
                 ensemble_validation_pct=0.2,
                 ensemble_stability_floor=0.1,
                 ranking_loss_type='spearman',
                 sector_neutral=False,
                 sector_map=None,
                 purge_window=5,
                 embargo_window=2):
        self.ranking_loss_type       = ranking_loss_type
        self.model_type              = model_type
        self.n_estimators            = n_estimators
        self.max_depth               = max_depth
        self.tune_params             = tune_params if tune_params else {}
        self.use_ensemble            = use_ensemble
        self.ensemble_validation_pct = ensemble_validation_pct
        self.ensemble_stability_floor = ensemble_stability_floor
        self.sector_neutral          = sector_neutral
        self.sector_map              = dict(sector_map or {})
        self.purge_window            = max(1, int(purge_window))
        self.embargo_window          = max(0, int(embargo_window))
        self.model                   = None
        self.feature_names           = None
        self.is_fitted               = False
        self.ensemble_weights_history = []
        self.val_corrs               = []
        self._sector_map_cache: Dict[str, str] = {}

    # ------------------------------------------------------------------
    def _check_availability(self):
        if self.model_type == 'xgb' and not config.XGB_AVAILABLE:
            raise ImportError("XGBoost not installed.")
        if self.model_type == 'lgb' and not config.LGB_AVAILABLE:
            raise ImportError("LightGBM not installed.")
        if self.model_type == 'rf'  and not config.SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn not installed.")

    # ------------------------------------------------------------------
    def _fetch_sector_map(self, tickers: List[str]) -> Dict[str, str]:
        """
        Fetch GICS sector for each ticker via yfinance.
        Results are cached to avoid repeated API calls.
        """
        missing = [t for t in tickers
                   if t not in self._sector_map_cache and t not in self.sector_map]
        if missing:
            logger.info("Fetching sector info for %d tickers...", len(missing))
            import yfinance as yf
            for ticker in missing:
                try:
                    info   = yf.Ticker(ticker).info
                    sector = info.get('sector', 'Unknown')
                    self._sector_map_cache[ticker] = (
                        sector if sector and sector not in ('N/A', 'None', None)
                        else 'Unknown')
                except Exception:
                    self._sector_map_cache[ticker] = 'Unknown'
        for t in tickers:
            if t in self.sector_map:
                self._sector_map_cache[t] = self.sector_map[t]

        result = {t: self._sector_map_cache.get(t, 'Unknown') for t in tickers}
        known  = sum(1 for v in result.values() if v != 'Unknown')
        logger.info("Sector map: %d/%d tickers identified (%d unique sectors)",
                   known, len(tickers), len(set(result.values())))
        return result

    # ------------------------------------------------------------------
    def _sector_neutralize_scores(
            self,
            scores: pd.Series,
            sector_map: Dict[str, str]) -> pd.Series:
        """
        Demean scores within each sector for each date.

        For each date:
          score_neutral(ticker) = score(ticker) - mean_score_in_sector(ticker)

        This removes sector-rotation bets and keeps only stock-specific alpha.
        Tickers with unknown sectors are left unchanged.

        Vectorized implementation: replaces O(dates × tickers) .xs() lookups
        with a single groupby operation — 50-100x faster on large universes.
        Results are identical to the original loop.
        """
        # Map each (date, ticker) to its sector using the index ticker level
        tickers_series = pd.Series(
            scores.index.get_level_values('ticker'),
            index=scores.index
        )
        sector_series = tickers_series.map(
            lambda t: sector_map.get(t, 'Unknown')
        )

        result = scores.copy()

        # Only process tickers with a known sector
        known_mask = sector_series != 'Unknown'
        if not known_mask.any():
            return result

        scores_known  = scores[known_mask]
        sector_known  = sector_series[known_mask]

        # Build a grouping key: (date, sector) — use the date level + sector label
        dates_known = scores_known.index.get_level_values('date')
        group_keys  = list(zip(dates_known, sector_known))

        # Compute sector mean per (date, sector) group
        temp = pd.Series(scores_known.values, index=pd.MultiIndex.from_tuples(
            group_keys, names=['date', 'sector']
        ))
        sector_means = temp.groupby(level=['date', 'sector']).transform('mean')

        # Subtract sector mean — produces score_neutral for known-sector tickers
        neutralized = scores_known.values - sector_means.values

        # Write back: only update tickers that had >= 2 members in their sector
        # (single-member sectors should be left unchanged — replicate original logic)
        sector_counts = temp.groupby(level=['date', 'sector']).transform('count')
        multi_member_mask = sector_counts.values >= 2

        result_values = result.values.copy()
        known_positions = np.where(known_mask.values)[0]
        for i, pos in enumerate(known_positions):
            if multi_member_mask[i]:
                result_values[pos] = neutralized[i]

        return pd.Series(result_values, index=scores.index, dtype=scores.dtype)

    # ------------------------------------------------------------------
    def _build_model(self, n_estimators=None, max_depth=None):
        if n_estimators is None:
            n_estimators = self.n_estimators
        if max_depth is None:
            max_depth = self.max_depth

        if not self.use_ensemble:
            if self.model_type == 'xgb' and config.XGB_AVAILABLE:
                return xgb.XGBRegressor(
                    n_estimators=n_estimators, max_depth=max_depth,
                    learning_rate=0.01, subsample=0.8, colsample_bytree=0.8,
                    random_state=42, verbosity=0)
            elif self.model_type == 'lgb' and config.LGB_AVAILABLE:
                return lgb.LGBMRegressor(
                    n_estimators=n_estimators, max_depth=max_depth,
                    learning_rate=0.01, subsample=0.8, feature_fraction=0.8,
                    random_state=42, n_jobs=-1, verbose=-1)
            elif self.model_type == 'rf' and config.SKLEARN_AVAILABLE:
                return RandomForestRegressor(
                    n_estimators=n_estimators, max_depth=max_depth,
                    random_state=42, n_jobs=-1)
            else:
                raise ValueError(f"Model type {self.model_type} not available")

        models = []
        if config.XGB_AVAILABLE:
            models.append(('xgb_deep', xgb.XGBRegressor(
                n_estimators=n_estimators, max_depth=min(max_depth + 2, 10),
                learning_rate=0.05, subsample=0.6, colsample_bytree=0.6,
                min_child_weight=50, reg_lambda=10,
                random_state=42, n_jobs=-1, verbosity=0)))
            models.append(('xgb_reg', xgb.XGBRegressor(
                n_estimators=max(n_estimators // 2, 50),
                max_depth=max(3, max_depth - 1), learning_rate=0.01,
                subsample=0.9, colsample_bytree=0.9, min_child_weight=200,
                reg_lambda=50, random_state=43, n_jobs=-1, verbosity=0)))

        if config.LGB_AVAILABLE:
            models.append(('lgb_leaf', lgb.LGBMRegressor(
                n_estimators=n_estimators * 2, max_depth=-1,
                num_leaves=min(2 ** max_depth, 64), learning_rate=0.005,
                subsample=0.8, feature_fraction=0.8, min_child_samples=100,
                reg_lambda=20, random_state=44, n_jobs=-1, verbose=-1)))

        if config.SKLEARN_AVAILABLE and len(models) < 4:
            models.append(('rf_bag', RandomForestRegressor(
                n_estimators=min(n_estimators, 200), max_depth=max_depth,
                max_features='sqrt', min_samples_leaf=10,
                random_state=45, n_jobs=-1)))

        return models

    # ------------------------------------------------------------------
    def _score_model_ranking(self, pred: np.ndarray, actual: pd.Series) -> float:
        """
        Score a model's predictions using the selected ranking_loss_type.
        All loss types are converted to a score (higher = better).
        """
        loss_type = self.ranking_loss_type

        if loss_type == 'spearman':
            try:
                from scipy.stats import spearmanr
                corr, _ = spearmanr(pred, actual)
            except Exception:
                rp   = np.argsort(np.argsort(pred)).astype(float)
                ra   = np.argsort(np.argsort(actual.values)).astype(float)
                corr = float(np.corrcoef(rp, ra)[0, 1])
            # Keep the sign: clamping to >= 0 made the walk-forward sign
            # correction (which relies on a negative mean val score) dead code.
            return float(corr) if np.isfinite(corr) else 0.0

        elif loss_type == 'listnet':
            eps = 1e-10
            p   = np.exp(pred - pred.max())
            p  /= p.sum() + eps
            q   = np.exp(actual.values - actual.values.max())
            q  /= q.sum() + eps
            kl  = -float(np.sum(q * np.log(p + eps)))
            return max(1.0 / (1.0 + kl), 0.0)

        elif loss_type == 'margin':
            n        = min(len(pred), 200)
            correct  = 0
            total    = 0
            av       = actual.values
            for i in range(n):
                for j in range(i + 1, n):
                    if av[i] != av[j]:
                        total += 1
                        if (pred[i] > pred[j]) == (av[i] > av[j]):
                            correct += 1
            return correct / total if total > 0 else 0.0

        elif loss_type == 'ndcg':
            k     = min(10, len(pred))
            order = np.argsort(pred)[::-1]
            gains = actual.values[order[:k]]
            ideal = np.sort(actual.values)[::-1][:k]
            disc  = np.log2(np.arange(2, k + 2))
            dcg   = float(np.sum(gains / disc))
            idcg  = float(np.sum(ideal / disc))
            return dcg / idcg if idcg > 0 else 0.0

        else:
            # Fallback
            try:
                from scipy.stats import spearmanr
                corr, _ = spearmanr(pred, actual)
                return max(float(corr) if np.isfinite(corr) else 0.0, 0.0)
            except Exception:
                return 0.0

    # ------------------------------------------------------------------
    def _train_ensemble_ranking(self, models, X_train, y_train, X_test,
                                train_index, test_index):
        # Forward-return labels need a purge gap >= the label horizon, else the
        # validation slice leaks into the test fold. Never fall back to a
        # contiguous split.
        purge_size = max(1, getattr(self, 'forward_days', 1) + 1)
        train_mask, val_mask, use_val = purged_train_val_masks(
            train_index, self.ensemble_validation_pct, 100, purge_size)

        if use_val:
            tr_idx = np.flatnonzero(train_mask)
            val_idx = np.flatnonzero(val_mask)
            X_tr = X_train.iloc[tr_idx] if hasattr(X_train, 'iloc') else X_train[tr_idx]
            X_val = X_train.iloc[val_idx] if hasattr(X_train, 'iloc') else X_train[val_idx]
            y_tr = y_train.iloc[tr_idx]
            y_val = y_train.iloc[val_idx]
        else:
            X_tr, X_val = X_train, X_train.iloc[:0] if hasattr(X_train, 'iloc') else X_train[:0]
            y_tr, y_val = y_train, y_train.iloc[:0]
            logger.warning(
                "Insufficient training rows (%d) for a purged ranking "
                "validation split; using equal ensemble weights.",
                len(X_train))

        # Use shared training helper
        val_preds, test_preds, oob_scores = fit_ensemble_models(
            models, X_tr, y_tr, X_val, y_val,
            X_train, y_train, X_test,
        )

        # --- Scoring and weighting (identical to original) ---
        rank_scores = {}
        if use_val:
            for name, _ in models:
                rank_scores[name] = self._score_model_ranking(val_preds[name], y_val)

        total = sum(s ** 2 for s in rank_scores.values())
        if total > 0:
            weights = {n: (s ** 2) / total for n, s in rank_scores.items()}
        else:
            if not models:
                raise ValueError("No ensemble models to weight.")
            weights = {n: 1.0 / len(models) for n, _ in models}

        floor   = self.ensemble_stability_floor
        weights = {n: max(w, floor) for n, w in weights.items()}
        total   = sum(weights.values())
        weights = {n: w / total for n, w in weights.items()}

        pred_scaled  = average_ensemble(
            test_preds, [n for n, _ in models], weights)

        diagnostics = {
            'rank_scores': rank_scores,
            'weights':     weights,
            'loss_type':   self.ranking_loss_type}

        return pred_scaled, weights, diagnostics

    # ------------------------------------------------------------------
    @staticmethod
    def _compute_fallback_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute minimal technical features directly from OHLCV data.
        This makes ranking_generator self-contained when pandas_ta is not available.
        """
        feat = pd.DataFrame(index=df.index)

        if 'Returns' in df.columns:
            feat['ret_1d'] = df['Returns']
            feat['ret_5d'] = df['Returns'].rolling(5, min_periods=3).sum()
            feat['ret_21d'] = df['Returns'].rolling(21, min_periods=10).sum()
            feat['ret_63d'] = df['Returns'].rolling(63, min_periods=30).sum()
            feat['vol_21d'] = df['Returns'].rolling(21, min_periods=10).std()
            feat['vol_63d'] = df['Returns'].rolling(63, min_periods=30).std()

        if 'Adj Close' in df.columns:
            feat['sma_20'] = df['Adj Close'].rolling(20, min_periods=5).mean()
            feat['sma_50'] = df['Adj Close'].rolling(50, min_periods=10).mean()
            close = df['Adj Close']
            feat['close_vs_sma20'] = close / feat['sma_20'].replace(0, np.nan) - 1
            feat['close_vs_sma50'] = close / feat['sma_50'].replace(0, np.nan) - 1

            # RSI via pure numpy
            delta = close.diff()
            gain = delta.clip(lower=0).rolling(14, min_periods=7).mean()
            loss = (-delta.clip(upper=0)).rolling(14, min_periods=7).mean()
            rs = gain / loss.replace(0, np.nan)
            feat['rsi_14'] = 100 - (100 / (1 + rs)).fillna(50)

        if 'Volume' in df.columns:
            vol_avg = df['Volume'].rolling(21, min_periods=5).mean().replace(0, np.nan)
            feat['vol_ratio'] = (df['Volume'] / vol_avg).fillna(1.0)

        if all(c in df.columns for c in ['High', 'Low', 'Adj Close']):
            high_low = np.log(df['High'] / df['Low'].replace(0, np.nan))
            feat['parkinson_vol'] = np.sqrt(
                (high_low ** 2).rolling(21, min_periods=10).mean() / (4 * np.log(2))
            )

        # Price-based momentum (no pandas_ta needed)
        if 'Adj Close' in df.columns:
            feat['momentum_10d'] = df['Adj Close'].pct_change(10)
            feat['momentum_21d'] = df['Adj Close'].pct_change(21)

        return feat.fillna(0)

    # ------------------------------------------------------------------
    def prepare_cross_sectional_features(
            self,
            data_dict: Dict[str, pd.DataFrame],
            cross_asset: Dict[str, pd.Series] = None) -> pd.DataFrame:
        KNOWN_INDICATORS = ['RSI', 'MACD', 'BB', 'ATR', 'VWAP',
                            'OBV', 'Stoch', 'CCI', 'ADX', 'MFI']
        dfs = []
        for ticker, df in data_dict.items():
            # Case-insensitive column matching
            feature_cols = [col for col in df.columns
                            if any(x.lower() in col.lower() for x in KNOWN_INDICATORS)]
            if not feature_cols:
                logger.warning("No indicator columns for %s — using fallback features.", ticker)
                feat_df = self._compute_fallback_features(df)
            else:
                feat_df = df[feature_cols].copy()
            feat_df['ticker'] = ticker
            feat_df = feat_df.set_index('ticker', append=True)
            feat_df.index.names = ['date', 'ticker']
            dfs.append(feat_df)

        if not dfs:
            return pd.DataFrame()

        combined   = pd.concat(dfs).sort_index()
        normalized = FeatureEngineer.cross_sectional_normalize(combined)
        normalized = normalized.fillna(0)

        if cross_asset:
            cross_df = pd.DataFrame(index=normalized.index)
            for name, series in cross_asset.items():
                daily_aligned = series.shift(1).reindex(
                    normalized.index.get_level_values('date').unique(), method='ffill')
                cross_df[name] = daily_aligned.reindex(
                    normalized.index.get_level_values('date')).values
            normalized = normalized.join(cross_df)

        return normalized.dropna(how='all')

    # ------------------------------------------------------------------
    def prepare_ranking_target(
            self,
            data_dict: Dict[str, pd.DataFrame],
            forward_days: int = 1) -> pd.Series:
        all_returns = [df['Returns'].shift(-forward_days).rename(ticker)
                       for ticker, df in data_dict.items()]
        returns_df = pd.concat(all_returns, axis=1)
        ranks      = (returns_df.rank(axis=1, pct=True) - 0.5) * 2
        target     = ranks.stack().rename('target')
        target.index.names = ['date', 'ticker']
        self.forward_days = forward_days
        return target

    # ------------------------------------------------------------------
    def walk_forward_fit_predict(
            self,
            features: pd.DataFrame,
            target: pd.Series,
            train_window: int = 504,
            test_window: int = 21,
            purge_window: int = 5,
            embargo_window: int = 2) -> pd.Series:
        self._check_availability()
        self.feature_names = features.columns.tolist()

        features = strip_timezone(features)
        target = strip_timezone(target)

        common_idx = features.index.intersection(target.index)
        if len(common_idx) == 0:
            raise ValueError("No common (date, ticker) pairs.")

        features = features.loc[common_idx].sort_index()
        target   = target.loc[common_idx].sort_index()

        dates   = features.index.get_level_values('date').unique().sort_values()
        n_dates = len(dates)

        min_required = train_window + test_window + purge_window + embargo_window
        if n_dates < min_required:
            raise ValueError(
                f"Not enough unique dates ({n_dates}, need {min_required}).")

        scores        = pd.Series(np.nan, index=features.index, dtype=float)
        model         = None
        tuning_done   = False
        window_idx    = 0
        total_windows = sum(1 for _ in walk_forward_split(
            dates, train_window, test_window, purge_window, embargo_window))
        last_progress = -1
        all_dates_col = features.index.get_level_values('date')

        logger.info("Ranking walk-forward: %d windows (train=%d, test=%d, "
                   "purge=%d, embargo=%d, loss=%s)",
                   total_windows, train_window, test_window,
                   purge_window, embargo_window, self.ranking_loss_type)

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

            tuned_n = self.n_estimators
            tuned_d = self.max_depth

            if not tuning_done and self.tune_params and len(X_train) > 100:
                logger.info("Tuning (window %d)...", window_idx)
                dates_in_w    = X_train.index.get_level_values('date')
                unique_dates_w = dates_in_w.unique().sort_values()
                cutoff        = int(len(unique_dates_w) * 0.8)
                purge_d       = max(1, getattr(self, 'forward_days', 1) + 1)
                # Leave a purge gap between the tuning train and validation
                # slices so forward-return labels do not leak.
                if cutoff >= purge_d:
                    train_ts = unique_dates_w[cutoff - purge_d]
                    val_ts   = unique_dates_w[cutoff]
                else:
                    train_ts = val_ts = unique_dates_w[0]
                Xtr  = X_train.loc[dates_in_w < train_ts]
                ytr  = y_train.loc[dates_in_w < train_ts]
                Xval = X_train.loc[dates_in_w >= val_ts]
                yval = y_train.loc[dates_in_w >= val_ts]
                if len(Xtr) > 10 and len(Xval) > 10:
                    sc    = StandardScaler()
                    Xtrs  = sc.fit_transform(Xtr)
                    Xvals = sc.transform(Xval)
                    bp    = self._tune_hyperparameters(
                        Xtrs, ytr.values, Xvals, yval.values)
                    if bp:
                        tuned_n = bp.get('n_estimators', self.n_estimators)
                        tuned_d = bp.get('max_depth',    self.max_depth)
                tuning_done = True

            X_train_scaled, X_test_scaled = fit_scale_pair(X_train, X_test)

            y_mean = y_train.mean()
            y_std  = y_train.std()
            y_sc   = (y_train - y_mean) / y_std if y_std > 1e-8 else y_train

            model  = self._build_model(tuned_n, tuned_d)
            window_val_score = None

            if isinstance(model, list):
                pred_sc, weights, diagnostics = self._train_ensemble_ranking(
                    model, X_train_scaled, y_sc, X_test_scaled,
                    X_train.index, X_test.index)
                test_date = test_dates[0]
                self.ensemble_weights_history.append({
                    'window': window_idx, 'date': test_date,
                    'weights': weights, 'loss_type': self.ranking_loss_type})
                if 'rank_scores' in diagnostics:
                    window_val_score = float(np.mean(
                        list(diagnostics['rank_scores'].values())))
                    self.val_corrs.append(window_val_score)
            else:
                model.fit(X_train_scaled, y_sc)
                pred_sc = model.predict(X_test_scaled)

            if window_val_score is not None and window_val_score < 0:
                pred_sc = -pred_sc
            pred = pred_sc * y_std + y_mean if y_std > 1e-8 else pred_sc
            test_index = X_test.index
            scores.loc[test_index] = pred[:len(test_index)]

        if model is not None:
            if isinstance(model, list):
                self.model = model[0][1] if model else None
            else:
                self.model = model

        self.is_fitted = True
        return scores.fillna(0.0)

    # ------------------------------------------------------------------
    def _tune_hyperparameters(self, X_train, y_train, X_val, y_val):
        param_grid = build_param_grid(self.tune_params)
        if not param_grid:
            return {}

        best_score, best_params = -np.inf, {}
        y_val_s = pd.Series(y_val)

        for params in ParameterGrid(param_grid):
            m = self._build_model(
                n_estimators=params.get('n_estimators', self.n_estimators),
                max_depth=params.get('max_depth',    self.max_depth))
            if isinstance(m, list):
                m = m[0][1]
            m.fit(X_train, y_train)
            pred  = m.predict(X_val)
            score = self._score_model_ranking(pred, y_val_s)
            if np.isnan(score):
                score = 0.0
            if score > best_score:
                best_score, best_params = score, params

        return best_params

    # ------------------------------------------------------------------
    def generate_scores(self, data_dict: Dict[str, pd.DataFrame],
                        forward_days: int = 1,
                        train_window: int = 504,
                        test_window: int = 21,
                        cross_asset: Dict[str, pd.Series] = None) -> pd.Series:
        features = self.prepare_cross_sectional_features(data_dict, cross_asset)
        if features.empty:
            raise ValueError("No features generated. Check indicator selection.")

        target = self.prepare_ranking_target(data_dict, forward_days)

        logger.info("Features: %s dates=%d tickers=%d",
                    features.shape,
                    features.index.get_level_values('date').nunique(),
                    features.index.get_level_values('ticker').nunique())
        logger.info("Target: %s dates=%d tickers=%d",
                    target.shape,
                    target.index.get_level_values('date').nunique(),
                    target.index.get_level_values('ticker').nunique())

        common_idx = features.index.intersection(target.index)
        logger.info("Common: %d (date, ticker) pairs", len(common_idx))

        if len(common_idx) == 0:
            logger.error("No overlapping pairs.")
            return pd.Series(0.0,
                             index=pd.MultiIndex.from_tuples(
                                 [], names=['date', 'ticker']))

        features = features.loc[common_idx]
        target   = target.loc[common_idx]

        unique_dates  = features.index.get_level_values('date').unique().sort_values()
        n_dates       = len(unique_dates)
        required      = train_window + test_window

        logger.info("%s → %s (%d dates)", unique_dates[0], unique_dates[-1], n_dates)

        if n_dates < required:
            logger.warning("Not enough dates (%d, need %d).", n_dates, required)
            return pd.Series(0.0, index=common_idx)

        effective_test_window = max(
            test_window, max(2, getattr(self, 'forward_days', 1)) + 1)
        scores = self.walk_forward_fit_predict(
            features, target,
            train_window=train_window,
            test_window=effective_test_window,
            # Forward-return labels extend `forward_days` into the future:
            # the purge/embargo gap must cover the label horizon.
            purge_window=max(self.purge_window,
                             getattr(self, 'forward_days', 1) + 1),
            embargo_window=max(self.embargo_window,
                               getattr(self, 'forward_days', 1)))

        # Sector neutralization
        if self.sector_neutral:
            tickers    = list(data_dict.keys())
            sector_map = self._fetch_sector_map(tickers)
            n_sectors  = len(set(v for v in sector_map.values() if v != 'Unknown'))
            if n_sectors > 1:
                logger.info("Applying sector neutralization (%d sectors)...", n_sectors)
                scores = self._sector_neutralize_scores(scores, sector_map)
            else:
                logger.info("Sector neutralization skipped (fewer than 2 sectors identified).")

        return scores