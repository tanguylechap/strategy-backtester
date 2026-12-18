"""Regime-Specific OOS Analysis"""
import logging
import numpy as np
import pandas as pd
from typing import Dict, List
from dataclasses import dataclass
from ..analytics.engine import AnalyticsEngine

logger = logging.getLogger(__name__)


@dataclass
class RegimeResult:
    regime_metrics: Dict[str, Dict]
    overall_passes: bool
    regime_distribution: Dict[str, int]
    not_tested: bool = False


class RegimeAnalyzer:
    """Analyze strategy performance across market regimes."""

    def __init__(self, config: Dict):
        self.regime_thresholds = config.get('min_sharpe_per_regime', {
            'Low Vol': 0.5,
            'High Vol': -0.5,
            'Bull': 0.0,
            'Bear': -1.0,
            'Neutral': -1.0,
        })

    def _classify_regimes_expanding(
        self,
        benchmark_returns: pd.Series,
        cpcv_paths: List[Dict],
        method: str = 'volatility'
    ) -> pd.Series:
        """Classify regimes using expanding window to avoid look-ahead bias.
        
        For each CPCV test window, classifies the regime using only data
        available up to the test window start date.
        """
        all_dates = benchmark_returns.index
        regime_series = pd.Series(index=all_dates, dtype='object')
        
        # For each CPCV path, classify regime using only data up to test_start
        for path in cpcv_paths:
            test_start = path.get('test_start')
            test_end = path.get('test_end')
            if test_start is None or test_end is None:
                continue
            
            # Use expanding window: all data before test_start (exclusive)
            train_data = benchmark_returns.loc[:test_start].iloc[:-1]
            if len(train_data) < 63:
                continue
                
            # Classify regime for this test window using only training data
            try:
                window_regime = AnalyticsEngine.classify_regimes(
                    train_data, method=method, lookback=20).iloc[-1]
                # Assign this regime to the test window dates
                mask = (regime_series.index >= test_start) & (regime_series.index <= test_end)
                regime_series.loc[mask] = window_regime
            except Exception as e:
                logger.warning("Regime classification failed for window %s–%s: %s",
                               test_start, test_end, e)
        
        # Forward fill for any gaps (uses only earlier information). Backward
        # fill at the beginning is dropped: filling the pre-first-window period
        # is harmless for metrics but a full-series fallback classification
        # would introduce look-ahead, so we never do it.
        regime_series = regime_series.ffill()
        if regime_series.isna().all():
            logger.warning(
                "All CPCV regime classifications failed — regime analysis "
                "cannot be performed without look-ahead. Marking as not tested.")
            return pd.Series(index=all_dates, dtype='object')
        
        return regime_series

    @staticmethod
    def _extract_metrics(path: Dict) -> Dict:
        raw = path.get('metrics', {})
        if not isinstance(raw, dict):
            return {}
        for key in ('test_metrics', 'metrics'):
            nested = raw.get(key)
            if isinstance(nested, dict) and 'sharpe_ratio' in nested:
                return nested
        return raw

    def analyze(
        self,
        cpcv_paths: List[Dict],
        benchmark_returns: pd.Series,
        regime_method: str = 'volatility'
    ) -> RegimeResult:
        """Classify each CPCV test window by regime, compute metrics per regime.
        
        Uses expanding walk-forward regime classification to avoid look-ahead bias.
        Falls back to full-series classification when no CPCV paths are provided.
        """
        if not cpcv_paths:
            logger.warning("No CPCV paths provided — cannot classify regimes without look-ahead.")
            return RegimeResult(
                regime_metrics={},
                overall_passes=False,
                regime_distribution={},
            )

        # Get regime classifications using expanding window on benchmark
        # This avoids look-ahead by only using data available at each test window start
        regime_classifications = self._classify_regimes_expanding(
            benchmark_returns, cpcv_paths, regime_method)
        regimes = regime_classifications

        if regimes.isna().all():
            logger.warning("Regime analysis not tested: no windows could be "
                           "classified without look-ahead.")
            return RegimeResult(
                regime_metrics={},
                overall_passes=False,
                regime_distribution={},
                not_tested=True,
            )
        
        regime_metrics = {}
        
        for path in cpcv_paths:
            test_start = path.get('test_start')
            test_end = path.get('test_end')
            test_metrics = self._extract_metrics(path)
            
            # Get regime for this test window
            window_regimes = regimes.loc[test_start:test_end]
            if window_regimes.empty:
                continue
            
            dominant_regime = window_regimes.mode().iloc[0] if not window_regimes.mode().empty else 'Unknown'
            
            if dominant_regime not in regime_metrics:
                regime_metrics[dominant_regime] = {
                    'sharpe_values': [],
                    'count': 0
                }
            
            if 'sharpe_ratio' in test_metrics:
                regime_metrics[dominant_regime]['sharpe_values'].append(
                    test_metrics['sharpe_ratio'])
                regime_metrics[dominant_regime]['count'] += 1
        
        # Compute summary per regime
        regime_summary = {}
        all_pass = True
        
        for regime, data in regime_metrics.items():
            if data['sharpe_values']:
                mean_sharpe = np.mean(data['sharpe_values'])
                min_required = self.regime_thresholds.get(regime, -1.0)
                passes = mean_sharpe >= min_required
                all_pass = all_pass and passes
                
                regime_summary[regime] = {
                    'mean_sharpe': float(np.mean(data['sharpe_values'])),
                    'std_sharpe': float(np.std(data['sharpe_values'])),
                    'min_sharpe': float(np.min(data['sharpe_values'])),
                    'max_sharpe': float(np.max(data['sharpe_values'])),
                    'count': data['count'],
                    'threshold': min_required,
                    'passes': passes
                }
        
        regime_dist = {r: data['count'] for r, data in regime_metrics.items()}
        if not regime_summary:
            logger.warning("Regime analysis not tested: no Sharpe observations "
                           "were available in any classified path.")
            return RegimeResult(
                regime_metrics={},
                overall_passes=False,
                regime_distribution=regime_dist,
                not_tested=True,
            )

        return RegimeResult(
            regime_metrics=regime_summary,
            overall_passes=all_pass,
            regime_distribution=regime_dist
        )
