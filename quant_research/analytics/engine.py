"""Performance analytics, Monte Carlo, factor exposure, regime detection."""
import logging
import numpy as np
import pandas as pd
from typing import Dict, Any
from .. import config
from ..utils import strip_timezone
from ..config.constants import TRADING_DAYS

# Conditional imports - use read-only flags from config
try:
    import statsmodels.api as sm
except ImportError:
    sm = None

try:
    from hmmlearn import hmm
except ImportError:
    hmm = None

logger = logging.getLogger(__name__)


class AnalyticsEngine:
    """Comprehensive performance analytics."""

    @staticmethod
    def calculate_metrics(
        returns: pd.Series,
        equity_curve: pd.Series,
        benchmark_returns: pd.Series = None,
        signals: pd.DataFrame = None,
        trades: pd.DataFrame = None,
        risk_free_rate: float = 0.0,
        cost_pct: float = 0.0,
        n_trials: int = 1,
        annualization_factor: float = TRADING_DAYS,
    ) -> Dict[str, Any]:
        """Calculate all performance metrics including advanced quantitative measures."""
        if returns.empty or equity_curve.empty:
            return {}
        td = float(annualization_factor) if annualization_factor and annualization_factor > 0 else float(TRADING_DAYS)

        # ----- Strip timezone from all series -----
        returns = strip_timezone(returns)
        equity_curve = strip_timezone(equity_curve)
        returns = returns.dropna()
        if returns.empty:
            return {}

        if benchmark_returns is not None and not benchmark_returns.empty:
            benchmark_returns = strip_timezone(benchmark_returns)

        if trades is not None and not trades.empty:
            trades = trades.copy()
            for col in ['Entry_Date', 'Exit_Date']:
                if col in trades.columns and len(trades[col]) > 0:
                    if hasattr(trades[col].dtype, 'tz') and trades[col].dtype.tz is not None:
                        trades[col] = trades[col].dt.tz_convert('UTC').dt.tz_localize(None)

        # ---- Basic metrics ----
        total_days = len(returns)
        years = total_days / td
        total_return = float((1 + returns).prod() - 1)
        if total_return <= -1:
            cagr = -1.0
        elif years > 0:
            cagr = (1 + total_return) ** (1 / years) - 1
        else:
            cagr = 0.0

        rf_annual  = risk_free_rate
        rf_daily   = (1 + rf_annual) ** (1 / td) - 1
        excess_returns   = returns - rf_daily
        avg_excess_daily = excess_returns.mean()
        annual_excess    = avg_excess_daily * td
        annual_vol = returns.std(ddof=1) * np.sqrt(td)

        downside_sq = np.where(excess_returns < 0, excess_returns, 0.0) ** 2
        downside_vol = np.sqrt(downside_sq.mean()) * np.sqrt(td)
        # Undefined (zero downside deviation) -> NaN, not 0.0.
        sortino = annual_excess / downside_vol if downside_vol > 0 else np.nan

        # Maximum drawdown
        cumulative = (1 + returns).cumprod()
        peak       = cumulative.expanding(min_periods=1).max()
        drawdown   = (cumulative - peak) / peak
        max_dd     = drawdown.min()
        max_dd_date = drawdown.idxmin() if not drawdown.dropna().empty else None
        if max_dd_date is not None and pd.isna(max_dd_date):
            max_dd_date = None

        calmar   = cagr / abs(max_dd) if max_dd != 0 else 0.0
        active_days = len(returns)
        daily_win_rate = (returns > 0).sum() / active_days if active_days > 0 else 0.0
        trade_win_rate = np.nan
        if trades is not None and not trades.empty and 'Net_Return' in trades.columns:
            winning_trades = (trades['Net_Return'] > 0).sum()
            total_trades   = len(trades)
            trade_win_rate = winning_trades / total_trades if total_trades > 0 else 0.0
            win_rate       = trade_win_rate
            gross_profit   = trades.loc[trades['Net_Return'] > 0, 'Net_Return'].sum()
            gross_loss     = abs(trades.loc[trades['Net_Return'] < 0, 'Net_Return'].sum())
            profit_factor  = gross_profit / gross_loss if gross_loss > 0 else float('inf')
        else:
            win_rate    = daily_win_rate
            gross_profit = returns[returns > 0].sum()
            gross_loss   = abs(returns[returns < 0].sum())
            profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')

        # ---- Alpha, Beta, R² ----
        alpha = 0.0
        beta  = 1.0
        r_squared = 0.0

        if benchmark_returns is not None and len(benchmark_returns) > 0:
            try:
                bench      = benchmark_returns.ffill()
                common_idx = returns.index.intersection(bench.index)
                if len(common_idx) > 10:
                    ar_s = excess_returns.loc[common_idx]
                    ab_s = bench.loc[common_idx] - rf_daily
                    valid = ar_s.notna() & ab_s.notna()
                    ar = ar_s[valid].values
                    ab = ab_s[valid].values
                    if len(ar) > 10:
                        try:
                            from scipy import stats as _stats
                            slope, intercept, r_value, _, _ = _stats.linregress(ab, ar)
                            beta      = slope
                            alpha     = intercept * td
                            r_squared = r_value ** 2
                        except ImportError:
                            slope, intercept = np.polyfit(ab, ar, 1)
                            beta  = slope
                            alpha = intercept * td
                            y_pred  = slope * ab + intercept
                            ss_res  = np.sum((ar - y_pred) ** 2)
                            ss_tot  = np.sum((ar - np.mean(ar)) ** 2)
                            r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
                        alpha     = 0.0 if (np.isnan(alpha) or np.isinf(alpha)) else alpha
                        beta      = 1.0 if (np.isnan(beta) or np.isinf(beta)) else beta
                        r_squared = 0.0 if (np.isnan(r_squared) or np.isinf(r_squared)) else r_squared
            except Exception:
                alpha, beta, r_squared = 0.0, 1.0, 0.0

        # ---- Advanced quantitative metrics ----
        m_squared       = 0.0
        appraisal_ratio = 0.0
        timing_coef     = 0.0
        timing_pvalue   = 1.0
        lb_pvalue       = 1.0
        tail_ratio      = 0.0

        if benchmark_returns is not None and len(benchmark_returns) > 0:
            try:
                bench      = benchmark_returns.ffill()
                common_idx = returns.index.intersection(bench.index)
                if len(common_idx) > 10:
                    aligned_returns        = returns.loc[common_idx]
                    aligned_benchmark      = bench.loc[common_idx]
                    aligned_excess         = aligned_returns   - rf_daily
                    aligned_bench_excess   = aligned_benchmark - rf_daily
                    valid_aligned = (np.isfinite(aligned_returns.values)
                                     & np.isfinite(aligned_benchmark.values))
                    if valid_aligned.sum() > 10:
                        aligned_returns = aligned_returns.iloc[valid_aligned]
                        aligned_benchmark = aligned_benchmark.iloc[valid_aligned]
                        aligned_excess = aligned_excess.iloc[valid_aligned]
                        aligned_bench_excess = aligned_bench_excess.iloc[valid_aligned]

                    # M-squared
                    bench_vol = aligned_benchmark.std() * np.sqrt(td)
                    if bench_vol > 0 and annual_vol > 0:
                        m_squared = rf_annual + (annual_excess / annual_vol) * bench_vol

                    # Appraisal ratio = alpha / tracking-error
                    excess_vs_bench = aligned_returns - aligned_benchmark
                    te = excess_vs_bench.std() * np.sqrt(td)
                    if te > 0:
                        appraisal_ratio = alpha / te

                    # Treynor-Mazuy market-timing regression
                    valid_tm = np.isfinite(aligned_bench_excess.values) & np.isfinite(aligned_excess.values)
                    if valid_tm.sum() > 10:
                        bench_v = aligned_bench_excess.values[valid_tm]
                        excess_v = aligned_excess.values[valid_tm]
                        X_tm = np.column_stack([
                            np.ones(len(bench_v)),
                            bench_v,
                            bench_v ** 2,
                        ])
                        if config.STATSMODELS_AVAILABLE:
                            model = sm.OLS(excess_v, X_tm).fit()
                            timing_coef   = float(model.params[2])
                            timing_pvalue = float(model.pvalues[2])
                        else:
                            coeffs      = np.polyfit(bench_v, excess_v, 2)
                            timing_coef = float(coeffs[0])
            except Exception as e:
                logger.warning("Timing regression failed: %s", e)

        # Ljung-Box autocorrelation test
        if config.STATSMODELS_AVAILABLE:
            try:
                r_clean = returns.dropna()
                if len(r_clean) < len(returns) * 0.5:
                    logger.warning("Ljung-Box: dropped %.1f%% of returns due to NaN",
                                   (1 - len(r_clean) / len(returns)) * 100)
                if len(r_clean) > 12:
                    from statsmodels.stats.diagnostic import acorr_ljungbox
                    try:
                        lb_test   = acorr_ljungbox(r_clean, lags=[10], return_df=True)
                    except TypeError:
                        lb_test   = acorr_ljungbox(r_clean, lags=[10])
                    if isinstance(lb_test, tuple):
                        lb_pvalue = float(lb_test[1][0])
                    else:
                        lb_pvalue = float(lb_test['lb_pvalue'].iloc[0])
            except (ValueError, IndexError, TypeError) as e:
                logger.warning("Ljung-Box test failed: %s", e)
                lb_pvalue = 1.0
        else:
            lb_pvalue = 1.0

        # Tail ratio: |avg of worst 5%| / avg of best 5%
        r_clean_tr = returns.dropna()
        if len(r_clean_tr) < len(returns) * 0.5:
            logger.warning("Tail ratio: dropped %.1f%% of returns due to NaN",
                           (1 - len(r_clean_tr) / len(returns)) * 100)
        sorted_r = r_clean_tr.sort_values()
        n_tail   = max(1, int(len(sorted_r) * 0.05))
        worst_avg = sorted_r.iloc[:n_tail].mean()
        best_avg  = sorted_r.iloc[-n_tail:].mean()
        # Undefined (no positive tail) -> NaN, not 0.0.
        tail_ratio = abs(worst_avg) / abs(best_avg) if best_avg != 0 else np.nan

        # ---- Standard benchmark metrics ----
        information_ratio = 0.0
        up_capture        = 0.0
        down_capture      = 0.0
        batting_average   = 0.0
        tracking_error    = 0.0
        treynor_ratio     = 0.0

        if benchmark_returns is not None and len(benchmark_returns) > 0:
            try:
                bench      = benchmark_returns.ffill()
                common_idx = returns.index.intersection(bench.index)
                if len(common_idx) > 10:
                    ar  = returns.loc[common_idx]
                    ab  = bench.loc[common_idx]
                    exc = ar - ab

                    std_exc = exc.std()
                    if std_exc > 0:
                        information_ratio = (exc.mean() * td) / (std_exc * np.sqrt(td))
                    else:
                        # Undefined (zero tracking error) -> NaN, not 0.0.
                        information_ratio = np.nan
                    tracking_error = std_exc * np.sqrt(td)

                    up_mask = ab > 0
                    if up_mask.any():
                        sbu = ab[up_mask].sum()
                        if sbu != 0:
                            up_capture = ar[up_mask].sum() / sbu

                    dn_mask = ab < 0
                    if dn_mask.any():
                        sbd = ab[dn_mask].sum()
                        if sbd != 0:
                            down_capture = ar[dn_mask].sum() / sbd

                    batting_average = (exc > 0).mean()

                    if beta != 0:
                        treynor_ratio = annual_excess / beta
            except Exception as e:
                logger.warning("Benchmark metrics failed: %s", e)

        # ── Annual turnover & cost drag ─────────────────────────────────────
        annual_turnover = 0.0
        if signals is not None and len(signals) > 0:
            annual_factor = td / max(len(returns), 1)
            if isinstance(signals, pd.DataFrame):
                position_cols = (signals[['Signal']] if 'Signal' in signals.columns
                                 else signals.select_dtypes(include='number'))
                if not position_cols.empty:
                    if len(position_cols) != len(returns):
                        position_cols = position_cols.reindex(returns.index).fillna(0.0)
                    turnover_series = position_cols.diff().abs().sum(axis=1).fillna(0.0)
                    annual_turnover = float(turnover_series.sum() * annual_factor)
            elif isinstance(signals, pd.Series):
                sig_series = pd.to_numeric(signals, errors='coerce')
                if len(sig_series) != len(returns):
                    sig_series = sig_series.reindex(returns.index).fillna(0.0)
                annual_turnover = float(
                    sig_series.diff().abs().fillna(0).sum() * annual_factor)
            annual_cost_drag = annual_turnover * cost_pct
        else:
            annual_cost_drag = 0.0

        # ── Tail-risk metrics (VaR and CVaR at 95% and 99%) ────────────────
        ret_clean = returns.dropna()
        if len(ret_clean) > 10:
            for cl in [0.95, 0.99]:
                var_val   = float(np.percentile(ret_clean, (1 - cl) * 100))
                cvar_rets = ret_clean[ret_clean <= var_val]
                cvar_val  = float(cvar_rets.mean()) if len(cvar_rets) > 0 else var_val
                if cl == 0.95:
                    var_95  = var_val
                    cvar_95 = cvar_val
                else:
                    var_99  = var_val
                    cvar_99 = cvar_val
        else:
            var_95  = 0.0
            cvar_95 = 0.0
            var_99  = 0.0
            cvar_99 = 0.0

        # Consecutive streaks
        def max_consecutive(condition: pd.Series) -> int:
            best = cur = 0
            for v in condition:
                cur = cur + 1 if v else 0
                best = max(best, cur)
            return best

        max_consecutive_wins   = max_consecutive(returns > 0)
        max_consecutive_losses = max_consecutive(returns < 0)

        skewness = returns.skew()
        kurtosis = returns.kurtosis()

        # Undefined (zero volatility) -> NaN, not 0.0: a flat series has no
        # Sharpe ratio, and reporting 0.0 conflates "no risk" with "no skill".
        sharpe = annual_excess / annual_vol if annual_vol > 0 else np.nan
        dsr    = AnalyticsEngine.deflated_sharpe_ratio(
            sharpe, total_days, n_trials=n_trials,
            skewness=skewness, kurtosis=kurtosis
        )

        # ---- Exposure & turnover metrics ----
        exposure_pct                        = 0.0
        total_days_in_market                = 0
        avg_holding_days                    = np.nan
        trades_per_year                     = np.nan
        return_per_exposure_day_annualized  = 0.0
        avg_daily_return_in_market          = 0.0

        if (trades is not None and not trades.empty
                and 'Entry_Date' in trades.columns
                and 'Exit_Date' in trades.columns):
            in_market = pd.Series(False, index=returns.index)
            for entry, exit_d in zip(trades['Entry_Date'], trades['Exit_Date']):
                in_market |= (returns.index >= entry) & (returns.index <= exit_d)
            total_days_in_market   = int(in_market.sum())
            exposure_pct           = total_days_in_market / total_days if total_days > 0 else 0.0
            in_mkt_ret             = returns[in_market.values]
            avg_daily_return_in_market = in_mkt_ret.mean() if len(in_mkt_ret) > 0 else 0.0

        elif signals is not None and isinstance(signals, pd.DataFrame):
            if 'Signal' in signals.columns:
                in_market_mask = (signals['Signal'] != 0).reindex(
                    returns.index, fill_value=False)
            else:
                numeric_sig = signals.select_dtypes(include='number')
                active = (numeric_sig.abs().sum(axis=1) > 0) if not numeric_sig.empty else pd.Series(False, index=signals.index)
                in_market_mask = active.reindex(returns.index, fill_value=False)
            total_days_in_market   = int(in_market_mask.sum())
            exposure_pct           = total_days_in_market / total_days if total_days > 0 else 0.0
            in_mkt_ret             = returns[in_market_mask.values]
            avg_daily_return_in_market = in_mkt_ret.mean() if len(in_mkt_ret) > 0 else 0.0

        if (trades is not None and not trades.empty
                and 'Holding_Days' in trades.columns):
            avg_holding_days  = trades['Holding_Days'].mean()
            trades_per_year   = len(trades) / years if years > 0 else 0.0

        if exposure_pct > 0:
            return_per_exposure_day_annualized = cagr / exposure_pct

        # ---- Drawdown duration & Ulcer Index ----
        max_dd_duration = 0
        avg_dd_duration = 0.0
        ulcer_index     = 0.0

        if len(drawdown) > 0:
            is_dd = (drawdown < 0).values
            durations  = []
            in_dd      = False
            start_pos  = 0
            for i, v in enumerate(is_dd):
                if v and not in_dd:
                    in_dd     = True
                    start_pos = i
                elif not v and in_dd:
                    in_dd = False
                    # Trading-day (bar) duration; calendar days would count
                    # non-trading days for business-day series.
                    dur = i - start_pos
                    durations.append(dur)
            if in_dd:
                dur = len(is_dd) - 1 - start_pos
                durations.append(dur)

            if durations:
                max_dd_duration = int(max(durations))
                avg_dd_duration = float(np.mean(durations))

            ulcer_index = float(np.sqrt((drawdown ** 2).mean()))

        return {
            'total_return':                     total_return,
            'cagr':                             cagr,
            'annual_volatility':                annual_vol,
            'sharpe_ratio':                     sharpe,
            'deflated_sharpe':                  dsr,
            'sortino_ratio':                    sortino,
            'max_drawdown':                      max_dd,
            'max_drawdown_date':                 max_dd_date,
            'calmar_ratio':                      calmar,
            'win_rate':                          win_rate,
            'daily_win_rate':                    daily_win_rate,
            'trade_win_rate':                    trade_win_rate,
            'profit_factor':                     profit_factor,
            'alpha':                             alpha,
            'beta':                              beta,
            'r_squared':                         r_squared,
            'information_ratio':                 information_ratio,
            'up_capture':                        up_capture,
            'down_capture':                      down_capture,
            'batting_average':                   batting_average,
            'tracking_error':                    tracking_error,
            'treynor_ratio':                     treynor_ratio,
            'm_squared':                         m_squared,
            'appraisal_ratio':                   appraisal_ratio,
            'timing_coef':                       timing_coef,
            'timing_pvalue':                     timing_pvalue,
            'lb_pvalue':                         lb_pvalue,
            'tail_ratio':                        tail_ratio,
            'var_95':    var_95,
            'cvar_95':   cvar_95,
            'var_99':    var_99,
            'cvar_99':   cvar_99,
            'cvar_ratio': (cagr / abs(cvar_95 * np.sqrt(td))
                           if np.isfinite(cvar_95) and abs(cvar_95) > 1e-6 else 0.0),
            'max_consecutive_wins':              max_consecutive_wins,
            'max_consecutive_losses':            max_consecutive_losses,
            'skewness':                          skewness,
            'kurtosis':                          kurtosis,
            'total_days':                        total_days,
            'positive_days':                     int((returns > 0).sum()),
            'negative_days':                     int((returns < 0).sum()),
            'best_day':                          returns.max(),
            'worst_day':                         returns.min(),
            'avg_daily_return':                   returns.mean(),
            'median_daily_return':                 returns.median(),
            'exposure_pct':                       exposure_pct,
            'total_days_in_market':               total_days_in_market,
            'avg_holding_days':                   avg_holding_days,
            'trades_per_year':                    trades_per_year,
            'return_per_exposure_day_annualized': return_per_exposure_day_annualized,
            'avg_daily_return_in_market':         avg_daily_return_in_market,
            'max_drawdown_duration':              max_dd_duration,
            'avg_drawdown_duration':              avg_dd_duration,
            'ulcer_index':                        ulcer_index,
            'gross_profit':                        gross_profit,
            'gross_loss':                          gross_loss,
            'annual_turnover':                     annual_turnover,
            'annual_cost_drag':                    annual_cost_drag,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def format_metrics(metrics: Dict[str, Any]) -> Dict[str, str]:
        """Format metrics for display."""
        if not metrics:
            return {}

        formatted: Dict[str, str] = {}

        # Percentage metrics
        pct_keys = [
            'total_return', 'cagr', 'annual_volatility', 'max_drawdown',
            'win_rate', 'alpha', 'best_day', 'worst_day', 'avg_daily_return',
            'median_daily_return',
            'exposure_pct', 'return_per_exposure_day_annualized',
            'avg_daily_return_in_market', 'batting_average',
        ]
        for key in pct_keys:
            if key in metrics:
                label = key.replace('_', ' ').title()
                formatted[label] = f"{metrics[key]:.2%}"

        float_keys = [
            'sharpe_ratio', 'deflated_sharpe', 'sortino_ratio', 'calmar_ratio',
            'profit_factor', 'beta', 'skewness', 'kurtosis',
            'avg_holding_days', 'trades_per_year', 'ulcer_index',
            'information_ratio', 'up_capture', 'down_capture',
            'tracking_error', 'treynor_ratio', 'r_squared',
            'm_squared', 'appraisal_ratio', 'lb_pvalue', 'timing_pvalue',
            'max_drawdown_duration', 'avg_drawdown_duration',
            'max_consecutive_wins', 'max_consecutive_losses',
            'alpha_factor', 'r_squared_factor', 'adj_r_squared',
            'timing_coef', 'tail_ratio',
        ]
        for key in float_keys:
            if key in metrics:
                label = key.replace('_', ' ').title()
                if key == 'profit_factor' and np.isinf(metrics[key]):
                    formatted[label] = "∞"
                elif isinstance(metrics[key], (int, float, np.integer, np.floating)) and np.isfinite(metrics[key]):
                    formatted[label] = f"{metrics[key]:.2f}"

        int_keys = ['total_days', 'positive_days', 'negative_days', 'total_days_in_market']
        for key in int_keys:
            if key in metrics:
                label = key.replace('_', ' ').title()
                formatted[label] = f"{int(metrics[key]):,}"

        mdd = metrics.get('max_drawdown_date')
        try:
            if mdd is not None and not pd.isna(mdd):
                formatted['Max Drawdown Date'] = pd.Timestamp(mdd).strftime('%Y-%m-%d')
        except (TypeError, ValueError):
            pass

        formatted['VaR 95% (daily)']   = f"{metrics.get('var_95', 0):.2%}"
        formatted['CVaR 95% (daily)']  = f"{metrics.get('cvar_95', 0):.2%}"
        formatted['VaR 99% (daily)']   = f"{metrics.get('var_99', 0):.2%}"
        formatted['CVaR 99% (daily)']  = f"{metrics.get('cvar_99', 0):.2%}"
        formatted['Return/CVaR Ratio'] = f"{metrics.get('cvar_ratio', 0):.3f}"
        formatted['Annual Turnover']   = f"{metrics.get('annual_turnover', 0):.1f}×"
        formatted['Annual Cost Drag']  = f"{metrics.get('annual_cost_drag', 0):.2%}"
        return formatted

    # ------------------------------------------------------------------
    @staticmethod
    def monte_carlo_simulation(
        returns: pd.Series,
        n_sims: int = 1000,
        initial_capital: float = 1e6,
        rf_rate: float = 0.0,
        random_seed: int = 42
    ) -> Dict[str, Any]:
        """Run Monte Carlo simulation by resampling returns with replacement."""
        if returns.empty:
            return {}
        returns_clean = returns.dropna()
        if returns_clean.empty:
            return {}

        clean_idx = strip_timezone(returns_clean).index

        rc = returns_clean.values
        n  = len(rc)
        if n == 0:
            return {}

        years    = n / TRADING_DAYS
        rf_daily = (1 + rf_rate) ** (1 / TRADING_DAYS) - 1

        rng = np.random.default_rng(random_seed)

        sim_equity  = np.zeros((n_sims, n))
        sim_cagr    = np.zeros(n_sims)
        sim_max_dd  = np.zeros(n_sims)
        sim_sharpe  = np.zeros(n_sims)
        sim_sortino = np.zeros(n_sims)
        sim_calmar  = np.zeros(n_sims)

        block_len = min(60, max(10, int(n * 0.08)))
        n_blocks = n // block_len + 1

        for i in range(n_sims):
            block_starts = rng.integers(0, max(1, n - block_len + 1), size=n_blocks)
            sim_ret = np.concatenate([rc[start:start + block_len] for start in block_starts])
            sim_ret = sim_ret[:n]
            sim_equity[i] = initial_capital * np.cumprod(1 + sim_ret)

            final_ratio = sim_equity[i][-1] / initial_capital
            cagr_i      = final_ratio ** (1 / years) - 1 if years > 0 else 0.0
            sim_cagr[i] = cagr_i

            cp    = np.cumprod(1 + sim_ret)
            peak  = np.maximum.accumulate(cp)
            dd    = (cp - peak) / peak
            sim_max_dd[i] = np.min(dd)

            excess     = sim_ret - rf_daily
            annual_vol = np.std(sim_ret, ddof=1) * np.sqrt(TRADING_DAYS)
            sim_sharpe[i] = (np.mean(excess) * TRADING_DAYS) / annual_vol if annual_vol > 0 else 0.0

            downside_sq  = np.where(excess < 0, excess, 0.0) ** 2
            dv           = np.sqrt(downside_sq.mean()) * np.sqrt(TRADING_DAYS)
            sim_sortino[i] = (np.mean(excess) * TRADING_DAYS) / dv if dv > 0 else 0.0

            sim_calmar[i] = cagr_i / abs(sim_max_dd[i]) if sim_max_dd[i] != 0 else 0.0

        pcts = [5, 50, 95]
        mc_results = {
            'cagr':         {p: np.percentile(sim_cagr,    p) for p in pcts},
            'max_drawdown': {p: np.percentile(sim_max_dd,  p) for p in pcts},
            'sharpe':       {p: np.percentile(sim_sharpe,  p) for p in pcts},
            'sortino':      {p: np.percentile(sim_sortino, p) for p in pcts},
            'calmar':       {p: np.percentile(sim_calmar,  p) for p in pcts},
        }

        equity_percentiles = np.percentile(sim_equity, [5, 50, 95], axis=0)

        return {
            'metrics':            mc_results,
            'equity_percentiles': equity_percentiles,
            'n_sims':             n_sims,
            'dates':              clean_idx,
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _quick_metrics(returns: pd.Series, rf_rate: float = 0.0) -> Dict[str, float]:
        """Key metrics for a returns series (used in regime analysis)."""
        if returns.empty:
            return {}
        equity_curve = (1 + returns).cumprod()
        full = AnalyticsEngine.calculate_metrics(
            returns, equity_curve, None,
            risk_free_rate=rf_rate, cost_pct=0.0,
        )
        return {
            'Total Return': float(full.get('total_return', 0)),
            'CAGR':         float(full.get('cagr', 0)),
            'Volatility':   float(full.get('annual_volatility', 0)),
            'Sharpe':       float(full.get('sharpe_ratio', 0)),
            'Max DD':       float(full.get('max_drawdown', 0)),
            'Win Rate':     float(full.get('win_rate', 0)),
        }

    # ------------------------------------------------------------------
    @staticmethod
    def classify_regimes(
        benchmark_returns: pd.Series,
        method: str = 'volatility',
        lookback: int = 20,
        threshold: float = None,
    ) -> pd.Series:
        if benchmark_returns.empty:
            return pd.Series(index=benchmark_returns.index, data='Unknown', dtype='object')

        if method == 'volatility':
            rolling_vol = benchmark_returns.rolling(lookback).std() * np.sqrt(TRADING_DAYS)
            if threshold is None or pd.isna(threshold):
                # Expanding median uses only past volatility; the full-sample
                # median would use future data to label early periods.
                threshold_series = rolling_vol.expanding(min_periods=1).median().fillna(0.2)
                regimes = pd.Series(
                    ['High Vol' if v > t else 'Low Vol'
                     for v, t in zip(rolling_vol, threshold_series)],
                    index=rolling_vol.index)
            else:
                regimes = rolling_vol.apply(lambda v: 'High Vol' if v > threshold else 'Low Vol')
            return regimes.fillna('Low Vol')

        elif method == 'trend':
            rolling_ret = (
                (1 + benchmark_returns)
                .rolling(lookback)
                .apply(np.prod, raw=True) - 1
            )
            def _label(r):
                if r > 0.05:  return 'Bull'
                if r < -0.05: return 'Bear'
                return 'Neutral'
            regimes = rolling_ret.apply(_label)
            return regimes.fillna('Neutral')

        else:
            raise ValueError("method must be 'volatility' or 'trend'")

    # ------------------------------------------------------------------
    @staticmethod
    def factor_exposure(returns: pd.Series, factors: pd.DataFrame,
                        risk_free_rate: float = 0.0) -> Dict[str, Any]:
        if returns.empty or factors.empty:
            return {}
        common_idx = returns.index.intersection(factors.index)
        if len(common_idx) < 10:
            return {}
        rf_daily = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1
        y = (returns.loc[common_idx] - rf_daily).values
        X = factors.loc[common_idx].values

        try:
            if config.STATSMODELS_AVAILABLE:
                X_const = sm.add_constant(X)
                model   = sm.OLS(y, X_const).fit()
                alpha   = float(model.params[0]) * TRADING_DAYS
                betas   = {col: float(model.params[i + 1])
                           for i, col in enumerate(factors.columns)}
                if hasattr(model.pvalues, 'to_dict'):
                    pvals = model.pvalues.to_dict()
                else:
                    pvals = {col: float(model.pvalues[i + 1]) for i, col in enumerate(factors.columns)}
                return {
                    'alpha_factor':    alpha,
                    'betas':           betas,
                    'r_squared_factor': float(model.rsquared),
                    'adj_r_squared':   float(model.rsquared_adj),
                    'p_values':        pvals,
                }
        except Exception:
            logger.warning("statsmodels OLS failed – using NumPy fallback for factor exposure.")
            X_const = np.column_stack([np.ones(len(X)), X])
            try:
                beta_vec, _, _, _ = np.linalg.lstsq(X_const, y, rcond=None)
            except np.linalg.LinAlgError:
                return {}

            alpha_annual = float(beta_vec[0]) * TRADING_DAYS
            betas = {col: float(beta_vec[i + 1]) for i, col in enumerate(factors.columns)}

            y_pred = X_const @ beta_vec
            ss_res = np.sum((y - y_pred) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2     = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0.0
            n, p   = len(y), X_const.shape[1] - 1
            adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1) if n > p + 1 else r2

            return {
                'alpha_factor':    alpha_annual,
                'betas':           betas,
                'r_squared_factor': r2,
                'adj_r_squared':   adj_r2,
                'p_values':        {},
            }

    # ------------------------------------------------------------------
    @staticmethod
    def deflated_sharpe_ratio(
        sharpe: float,
        n_obs: int,
        n_trials: int = 1,
        skewness: float = 0.0,
        kurtosis: float = 0.0,
    ) -> float:
        from ..validation.dsr import DSRAnalyzer
        return DSRAnalyzer({}).compute_dsr(
            sharpe, n_obs, n_trials, skewness=skewness, kurtosis=kurtosis
        ).dsr

    # ------------------------------------------------------------------
    @staticmethod
    def hmm_regimes_walkforward(
        returns: pd.Series,
        n_states: int = 2,
        train_window: int = 504,
        test_window: int = 21,
        random_seed: int = 42,
        smooth_window: int = 1,
        sort_by: str = 'volatility',
    ) -> pd.Series:
        if not config.HMM_AVAILABLE:
            return pd.Series(index=returns.index, data='Unknown', dtype='object')

        logger.info("Running HMM walk-forward (this may take a while)...")
        logger.info("State ordering: %s", sort_by)

        clean  = returns.dropna()
        cidx   = clean.index
        cvals  = clean.values
        n      = len(cvals)

        result = pd.Series(index=returns.index, data='Unknown', dtype='object')

        def _fit_predict(train_arr, test_arr):
            if smooth_window > 1:
                train_smoothed = pd.Series(train_arr).rolling(smooth_window, min_periods=1).mean().values
                test_smoothed  = pd.Series(test_arr).rolling(smooth_window, min_periods=1).mean().values
            else:
                train_smoothed = train_arr
                test_smoothed  = test_arr

            model = hmm.GaussianHMM(
                n_components=n_states,
                covariance_type='diag',
                n_iter=1000,
                tol=1e-4,
                min_covar=1e-4,
                random_state=random_seed,
            )
            model.fit(train_smoothed.reshape(-1, 1))
            hidden = model.predict(test_smoothed.reshape(-1, 1))

            if sort_by == 'mean_return':
                values = model.means_.flatten()
            else:
                values = np.sqrt(model.covars_.flatten())

            order   = np.argsort(values)
            mapping = {old: f'State {new}' for new, old in enumerate(order)}
            return [mapping[s] for s in hidden]

        if n < train_window + test_window:
            logger.warning(
                "Insufficient data for walk-forward HMM (%d < %d); "
                "returning Unknown labels without full-sample look-ahead.",
                n, train_window + test_window)
            return result

        n_ok = n_fail = 0
        start = 0
        while start + train_window < n:
            t_end = start + train_window
            p_end = min(t_end + test_window, n)
            try:
                labels = _fit_predict(cvals[start:t_end], cvals[t_end:p_end])
                for idx_date, lbl in zip(cidx[t_end:p_end], labels):
                    result.loc[idx_date] = lbl
                n_ok += 1
            except Exception as e:
                logger.warning("HMM window [%d:%d] failed: %s", start, t_end, e)
                n_fail += 1
            start += test_window

        logger.info("HMM walk-forward: %d windows OK, %d failed.", n_ok, n_fail)
        return result


class RiskAnalytics:
    """Advanced risk and performance attribution."""

    @staticmethod
    def rolling_factor_exposures(
        returns: pd.Series,
        factors: pd.DataFrame,
        window: int = TRADING_DAYS,
        min_periods: int = 126
    ) -> pd.DataFrame:
        if not config.STATSMODELS_AVAILABLE:
            logger.warning("statsmodels required for rolling factor exposures.")
            return pd.DataFrame()
        import statsmodels.api as sm
        from pandas import DataFrame

        common_idx = returns.index.intersection(factors.index)
        if len(common_idx) < min_periods:
            logger.warning("Not enough overlapping data for rolling factor exposures.")
            return DataFrame()

        y = returns.loc[common_idx]
        X = factors.loc[common_idx]

        dates = y.index
        betas = {f'beta_{col}': np.nan * np.zeros(len(dates)) for col in X.columns}
        betas['alpha'] = np.nan * np.zeros(len(dates))

        for i in range(window, len(dates) + 1):
            y_window = y.iloc[i - window:i]
            X_window = sm.add_constant(X.iloc[i - window:i])
            if len(y_window) < min_periods:
                continue
            try:
                model = sm.OLS(y_window, X_window).fit()
                betas['alpha'][i-1] = model.params.iloc[0] * TRADING_DAYS
                for j, col in enumerate(X.columns):
                    betas[f'beta_{col}'][i-1] = model.params.iloc[j+1]
            except Exception:
                continue

        result = pd.DataFrame(betas, index=dates)
        result = result.shift(1)
        return result

    @staticmethod
    def factor_attribution(
        returns: pd.Series,
        factors: pd.DataFrame,
        start_date: str = None,
        end_date: str = None
    ) -> Dict[str, Any]:
        if not config.STATSMODELS_AVAILABLE:
            logger.warning("statsmodels required for factor attribution. pip install statsmodels")
            return {}

        import statsmodels.api as sm

        common_idx = returns.index.intersection(factors.index)
        if start_date is not None:
            common_idx = common_idx[common_idx >= pd.Timestamp(start_date)]
        if end_date is not None:
            common_idx = common_idx[common_idx <= pd.Timestamp(end_date)]
        if len(common_idx) < 20:
            return {}
        y = returns.loc[common_idx].dropna()
        X = factors.loc[common_idx].reindex(y.index)
        valid = X.notna().all(axis=1)
        y, X = y[valid], X[valid]
        if len(y) < 20:
            return {}

        X_const = sm.add_constant(X)
        model = sm.OLS(y, X_const).fit()

        factor_contrib_daily = pd.DataFrame(index=y.index)
        for col in X.columns:
            factor_contrib_daily[col] = model.params[col] * X[col]

        factor_contrib_cum = factor_contrib_daily.cumsum()
        alpha_daily = model.params.get('const', 0.0) + model.resid
        alpha_cum = alpha_daily.cumsum()
        total_cum = y.cumsum()

        return {
            'factor_contrib': factor_contrib_cum,
            'alpha_cum': alpha_cum,
            'total_cum': total_cum,
            'r_squared': model.rsquared,
            'adj_r_squared': model.rsquared_adj,
            'params': model.params.to_dict(),
            'pvalues': model.pvalues.to_dict()
        }

    @staticmethod
    def drawdown_attribution(
        returns: pd.Series,
        factors: pd.DataFrame,
        threshold: float = -0.05
    ) -> pd.DataFrame:
        if not config.STATSMODELS_AVAILABLE:
            logger.warning("statsmodels required for drawdown attribution. pip install statsmodels")
            return pd.DataFrame()

        import statsmodels.api as sm

        cum = (1 + returns).cumprod()
        peak = cum.expanding().max()
        dd = (cum - peak) / peak

        is_dd = dd < threshold
        if not is_dd.any():
            return pd.DataFrame()

        dd_blocks = []
        in_dd = False
        start = None
        for date, val in is_dd.items():
            if val and not in_dd:
                in_dd = True
                start = date
            elif not val and in_dd:
                in_dd = False
                dd_blocks.append((start, date))
        if in_dd:
            dd_blocks.append((start, is_dd.index[-1]))

        rows = []
        common_idx = returns.index.intersection(factors.index)
        if common_idx.empty:
            return pd.DataFrame()
        ret_aligned = returns.loc[common_idx]
        fac_aligned = factors.loc[common_idx]

        for s, e in dd_blocks:
            s = max(s, common_idx[0])
            e = min(e, common_idx[-1])
            if s >= e:
                continue
            period_ret = ret_aligned.loc[s:e]
            period_fac = fac_aligned.loc[s:e]

            avg_fac = period_fac.mean()
            X_const = sm.add_constant(period_fac)
            try:
                model = sm.OLS(period_ret, X_const).fit()
                betas = {f'beta_{col}': model.params[col] for col in period_fac.columns}
            except Exception:
                betas = {f'beta_{col}': np.nan for col in period_fac.columns}

            min_dd = dd.loc[s:e].min()
            rows.append({
                'start': s,
                'end': e,
                'depth': min_dd,
                'min_dd': min_dd,
                **avg_fac.to_dict(),
                **betas
            })

        return pd.DataFrame(rows)

    @staticmethod
    def tail_dependence(
        returns: pd.Series,
        vix_returns: pd.Series = None,
        liquidity_factor: pd.Series = None
    ) -> Dict[str, float]:
        result = {}
        if vix_returns is not None:
            common = returns.index.intersection(vix_returns.index)
            if len(common) > 20:
                r = returns.loc[common]
                v = vix_returns.loc[common]
                result['vix_corr_all'] = r.corr(v)

                thresh = v.expanding(min_periods=20).quantile(0.9).shift(1)
                tail_mask = thresh.notna() & (v >= thresh)
                if tail_mask.any():
                    result['vix_corr_tail'] = r[tail_mask].corr(v[tail_mask])
                else:
                    result['vix_corr_tail'] = np.nan

        if liquidity_factor is not None:
            common = returns.index.intersection(liquidity_factor.index)
            if len(common) > 20:
                result['liquidity_corr'] = returns.loc[common].corr(liquidity_factor.loc[common])
            else:
                result['liquidity_corr'] = np.nan

        return result