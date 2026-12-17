"""Visualisation engine – matplotlib only, production-grade robustness."""
import logging
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
try:
    from IPython.display import display
except ImportError:
    def display(*args, **kwargs):
        pass
from typing import List
from ..config.constants import TRADING_DAYS
from ..utils import strip_timezone

logger = logging.getLogger(__name__)


class VisualizationEngine:
    _C_STRATEGY  = '#0d9488'
    _C_BENCH     = '#6b7280'
    _C_BUY       = '#2ca02c'
    _C_SELL      = '#d62728'
    _C_DD        = '#ef4444'
    _C_VOL       = '#3b82f6'

    @staticmethod
    def _safe_dates(idx) -> np.ndarray:
        """Safely convert a pandas index to matplotlib date numbers.
        
        Ensures the index is timezone-naive before conversion.
        Drops any NaT entries.
        """
        if hasattr(idx, 'tz') and idx.tz is not None:
            idx = idx.tz_convert('UTC').tz_localize(None)
        if hasattr(idx, 'isna') and idx.isna().any():
            logger.warning("Dropping %d NaT entries from index", idx.isna().sum())
            idx = idx.dropna()
        return mdates.date2num(idx.to_pydatetime())

    @staticmethod
    def create_equity_curve(
        equity_curve: pd.Series,
        benchmark_curve: pd.Series = None,
        benchmark_label: str = 'Benchmark',
    ):
        if equity_curve.empty:
            logger.warning("Empty data for equity curve.")
            return None

        idx = strip_timezone(equity_curve).index
        dates_num = VisualizationEngine._safe_dates(idx)

        fig, ax = plt.subplots(figsize=(14, 7))
        ax.plot(dates_num, equity_curve.values,
                label='Strategy', color=VisualizationEngine._C_STRATEGY,
                linewidth=2.5)

        if benchmark_curve is not None and not benchmark_curve.empty:
            bm_start = benchmark_curve.iloc[0]
            if pd.notna(bm_start) and bm_start != 0:
                scale = equity_curve.iloc[0] / bm_start
            else:
                scale = 1.0
            bench_idx = strip_timezone(benchmark_curve).index
            bench_dates = VisualizationEngine._safe_dates(bench_idx)
            ax.plot(bench_dates, benchmark_curve.values * scale,
                    label=benchmark_label, color=VisualizationEngine._C_BENCH,
                    linestyle='--', linewidth=1.5, alpha=0.85)

        ax.fill_between(dates_num, equity_curve.values, equity_curve.iloc[0],
                        color=VisualizationEngine._C_STRATEGY, alpha=0.3)

        ax.set_title('Equity Curve', fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Portfolio Value ($)', fontsize=12)
        ax.legend(loc='upper left', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.0f}'))

        plt.tight_layout()
        display(fig)
        plt.close(fig)
        return fig

    @staticmethod
    def create_drawdown_chart(equity_curve: pd.Series):
        if equity_curve.empty:
            logger.warning("Empty data for drawdown chart.")
            return None

        normed = equity_curve / equity_curve.iloc[0]
        peak = normed.expanding(min_periods=1).max()
        drawdown = (normed - peak) / peak

        idx = strip_timezone(drawdown).index
        dates_num = VisualizationEngine._safe_dates(idx)

        fig, ax = plt.subplots(figsize=(14, 5))
        ax.fill_between(dates_num, drawdown.values * 100, 0,
                        color=VisualizationEngine._C_DD, alpha=0.35)
        ax.plot(dates_num, drawdown.values * 100,
                color=VisualizationEngine._C_DD, linewidth=1.5)

        max_dd = drawdown.min() * 100
        max_dd_date = drawdown.idxmin()
        if pd.notna(max_dd_date):
            max_dd_str = pd.Timestamp(max_dd_date).strftime('%Y-%m-%d')
        else:
            max_dd_str = 'N/A'

        ax.set_title('Drawdown Analysis', fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel('Date', fontsize=12)
        ax.set_ylabel('Drawdown (%)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

        label = f'Max DD: {max_dd:.1f}%  ({max_dd_str})'
        ax.text(0.02, 0.98, label, transform=ax.transAxes, va='top', fontsize=11,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9))

        plt.tight_layout()
        display(fig)
        plt.close(fig)
        return fig

    @staticmethod
    def create_returns_distribution(returns: pd.Series):
        if returns.empty:
            logger.warning("Empty data for returns distribution.")
            return None

        fig, ax = plt.subplots(figsize=(12, 6))
        ax.hist(returns.values * 100, bins=60, color=VisualizationEngine._C_VOL,
                alpha=0.7, edgecolor='black', linewidth=0.5)

        mean_r = returns.mean() * 100
        ax.axvline(mean_r, color='#10b981', linestyle='--', linewidth=2.5,
                   label=f'Mean: {mean_r:.2f}%')
        ax.axvline(0, color='black', linestyle='-', linewidth=1, alpha=0.5)

        ax.set_title('Daily Returns Distribution', fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel('Return (%)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.legend(loc='upper right', fontsize=11)
        ax.grid(True, alpha=0.3)

        stats_text = f'Skewness: {returns.skew():.2f}\nKurtosis: {returns.kurtosis():.2f}'
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, va='top', ha='right',
                fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

        plt.tight_layout()
        display(fig)
        plt.close(fig)
        return fig

    @staticmethod
    def create_monthly_returns_heatmap(returns: pd.Series):
        try:
            if returns.empty:
                logger.warning("No data for heatmap.")
                return None

            monthly_raw = returns.resample('ME').apply(lambda r: (1 + r).prod() - 1)

            unique_years = sorted(monthly_raw.index.year.unique())
            month_names  = ['Jan','Feb','Mar','Apr','May','Jun',
                            'Jul','Aug','Sep','Oct','Nov','Dec']
            yr_idx       = {y: i for i, y in enumerate(unique_years)}

            heatmap_data = np.full((len(unique_years), 12), np.nan)
            for dt, val in monthly_raw.items():
                yr, mo = dt.year, dt.month
                if yr in yr_idx:
                    heatmap_data[yr_idx[yr], mo - 1] = val * 100

            fig, ax = plt.subplots(figsize=(14, max(4, len(unique_years) * 0.7 + 2)))
            im = ax.imshow(heatmap_data, cmap='RdYlGn', aspect='auto', vmin=-15, vmax=15)

            ax.set_xticks(range(12))
            ax.set_xticklabels(month_names)
            ax.set_yticks(range(len(unique_years)))
            ax.set_yticklabels([str(y) for y in unique_years])

            for i in range(len(unique_years)):
                for j in range(12):
                    v = heatmap_data[i, j]
                    if not np.isnan(v):
                        color = 'white' if abs(v) >= 8 else 'black'
                        ax.text(j, i, f'{v:.1f}%', ha='center', va='center',
                                color=color, fontsize=9)

            ax.set_title('Monthly Returns Heatmap (%)', fontsize=16, pad=20)
            plt.colorbar(im, ax=ax, label='Return %')
            plt.tight_layout()
            display(fig)
            plt.close(fig)
            return fig

        except Exception as e:
            logger.error("Heatmap error: %s", e)
            fig, ax = plt.subplots(figsize=(12, 6))
            if not returns.empty:
                (1 + returns).cumprod().plot(ax=ax, color='purple', linewidth=2)
                ax.set_title('Cumulative Returns (heatmap unavailable)')
                ax.set_xlabel('Date'); ax.set_ylabel('Cumulative Return')
                ax.grid(True, alpha=0.3)
            plt.tight_layout()
            display(fig)
            plt.close(fig)
            return fig

    @staticmethod
    def create_signals_chart(data: pd.DataFrame, signals: pd.DataFrame):
        if data.empty:
            logger.warning("No data for signals chart.")
            return None

        try:
            price_col = 'Adj Close' if 'Adj Close' in data.columns else 'Close'
            if price_col not in data.columns:
                logger.warning("No price column found.")
                return None

            plot_index = strip_timezone(data).index
            data_num = VisualizationEngine._safe_dates(plot_index)

            fig, (ax1, ax2) = plt.subplots(
                2, 1, figsize=(15, 9),
                gridspec_kw={'height_ratios': [3, 1]},
                sharex=False,
            )

            ax1.plot(data_num, data[price_col].values,
                     color='#1f77b4', linewidth=2, label='Price', alpha=0.9)

            buy_added = sell_added = False
            if 'Signal' in signals.columns:
                ymin, ymax = ax1.get_ylim()

                buy_idx = signals[signals['Signal'] > 0].index
                if len(buy_idx) > 0:
                    buy_idx = strip_timezone(buy_idx)
                    buy_num = VisualizationEngine._safe_dates(buy_idx)
                    ax1.vlines(buy_num, ymin, ymax,
                               colors=VisualizationEngine._C_BUY,
                               alpha=0.5, linestyles='--', linewidths=1.5,
                               label='Buy')
                    buy_added = True

                sell_idx = signals[signals['Signal'] < 0].index
                if len(sell_idx) > 0:
                    sell_idx = strip_timezone(sell_idx)
                    sell_num = VisualizationEngine._safe_dates(sell_idx)
                    ax1.vlines(sell_num, ymin, ymax,
                               colors=VisualizationEngine._C_SELL,
                               alpha=0.5, linestyles='--', linewidths=1.5,
                               label='Sell')
                    sell_added = True

                ax1.set_ylim(ymin, ymax)

            ax1.set_title('Price & Trading Signals', fontsize=16, fontweight='bold', pad=15)
            ax1.set_ylabel('Price ($)', fontsize=12)
            if buy_added or sell_added:
                ax1.legend(loc='upper left', fontsize=10)
            ax1.grid(True, alpha=0.3)
            ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'${x:,.2f}'))
            ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
            plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

            if 'Volume' in data.columns:
                vol = data['Volume'].values.ravel()
                ax2.fill_between(data_num, 0, vol,
                                 color=VisualizationEngine._C_BENCH, alpha=0.6)
                ax2.set_ylabel('Volume', fontsize=12)
                ax2.set_xlabel('Date', fontsize=12)
                ax2.grid(True, alpha=0.3)
                ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
                plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

                def _fmt_vol(x, _):
                    if x >= 1e9: return f'{x/1e9:.1f}B'
                    if x >= 1e6: return f'{x/1e6:.1f}M'
                    if x >= 1e3: return f'{x/1e3:.1f}K'
                    return f'{int(x)}'
                ax2.yaxis.set_major_formatter(plt.FuncFormatter(_fmt_vol))
            else:
                ax2.axis('off')

            plt.tight_layout()
            display(fig)
            plt.close(fig)
            return fig

        except Exception:
            import traceback
            logger.error("Signals chart error:")
            traceback.print_exc()
            fig, ax = plt.subplots(figsize=(12, 6))
            price_col = 'Close' if 'Close' in data.columns else 'Adj Close'
            if price_col in data.columns:
                ax.plot(data.index, data[price_col], color='blue', linewidth=2)
            ax.set_title('Price Chart (fallback)')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            display(fig)
            plt.close(fig)
            return fig

    @staticmethod
    def create_rolling_metrics(
        returns: pd.Series,
        benchmark_returns: pd.Series = None,
        window: int = TRADING_DAYS,
    ):
        if returns.empty:
            logger.warning("No returns data for rolling metrics.")
            return

        returns = strip_timezone(returns)

        if benchmark_returns is not None and not benchmark_returns.empty:
            benchmark_returns = strip_timezone(benchmark_returns)

        fig, axes = plt.subplots(2, 1, figsize=(14, 10))

        rolling_sharpe = returns.rolling(window).apply(
            lambda x: (np.sqrt(TRADING_DAYS) * np.mean(x) / np.std(x, ddof=1))
                      if np.std(x, ddof=1) != 0 else 0.0,
            raw=True,
        )
        rs_idx = rolling_sharpe.dropna().index
        if not rs_idx.empty:
            rs_dates = VisualizationEngine._safe_dates(rs_idx)
            axes[0].plot(rs_dates, rolling_sharpe.dropna().values,
                         color=VisualizationEngine._C_STRATEGY, linewidth=1.5)
        axes[0].axhline(0, color='gray', linestyle='--', alpha=0.5)
        axes[0].axhline(1, color='green', linestyle=':', alpha=0.4, label='Sharpe = 1')
        axes[0].set_ylabel(f'Rolling Sharpe ({window}d)')
        axes[0].set_title('Rolling Risk Metrics')
        axes[0].legend(fontsize=9)
        axes[0].grid(True, alpha=0.3)
        axes[0].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        plt.setp(axes[0].xaxis.get_majorticklabels(), rotation=45)

        if benchmark_returns is not None and not benchmark_returns.empty:
            common = returns.index.intersection(benchmark_returns.index)
            if len(common) < window:
                logger.warning("Not enough overlapping dates for rolling beta.")
                axes[1].axis('off')
            else:
                r_a = returns.loc[common]
                b_a = benchmark_returns.loc[common]
                roll_cov = r_a.rolling(window).cov(b_a)
                roll_var = b_a.rolling(window).var()
                roll_beta = roll_cov / roll_var.replace(0, np.nan)
                rb_idx = roll_beta.dropna().index
                if not rb_idx.empty:
                    rb_dates = VisualizationEngine._safe_dates(rb_idx)
                    axes[1].plot(rb_dates, roll_beta.dropna().values,
                                 color=VisualizationEngine._C_SELL, linewidth=1.5)
                axes[1].axhline(1, color='gray', linestyle='--', alpha=0.5, label='Beta = 1')
                axes[1].set_ylabel(f'Rolling Beta ({window}d)')
                axes[1].set_xlabel('Date')
                axes[1].legend(fontsize=9)
                axes[1].grid(True, alpha=0.3)
                axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
                plt.setp(axes[1].xaxis.get_majorticklabels(), rotation=45)
        else:
            axes[1].axis('off')

        plt.tight_layout()
        display(fig)
        plt.close(fig)

    @staticmethod
    def create_regime_price_chart(
        price: pd.Series,
        regimes: pd.Series,
        highlight_states: List[str] = None,
    ):
        if price.empty or regimes.empty:
            logger.warning("No data for regime price chart.")
            return

        common = price.index.intersection(regimes.index)
        if not len(common):
            logger.warning("No overlapping dates for regime price chart.")
            return

        price   = price.loc[common]
        regimes = regimes.loc[common]

        all_states = sorted([s for s in regimes.unique()
                             if isinstance(s, str) and s != 'Unknown'])
        if not all_states:
            logger.warning("No valid regimes to plot.")
            return

        if highlight_states is None:
            highlight_states = all_states
        else:
            highlight_states = [s for s in highlight_states if s in all_states]
        if not highlight_states:
            logger.warning("None of the requested states found in regimes.")
            return

        base_colors = ['#2ca02c', '#ff7f0e']
        if len(highlight_states) > 2:
            extra = [plt.cm.tab10(i) for i in range(2, len(highlight_states))]
            palette = base_colors + extra
        else:
            palette = base_colors
        state_color = {s: palette[i] for i, s in enumerate(highlight_states)}

        def _find_blocks(mask: pd.Series):
            blocks   = []
            in_block = False
            s_date   = None
            prev_date = None
            for date, val in mask.items():
                if val and not in_block:
                    in_block = True
                    s_date   = date
                elif not val and in_block:
                    in_block = False
                    blocks.append((s_date, prev_date))
                prev_date = date
            if in_block and s_date is not None:
                blocks.append((s_date, prev_date))
            return blocks

        fig, ax = plt.subplots(figsize=(14, 6))
        ax.plot(price.index, price.values, color='black', linewidth=1.5, label='Price', zorder=5)

        for state in highlight_states:
            color  = state_color[state]
            mask   = (regimes == state)
            blocks = _find_blocks(mask)
            first  = True
            for (s, e) in blocks:
                ax.axvspan(s, e, alpha=0.2, color=color,
                           label=state if first else '', zorder=1)
                first = False

        ax.set_title('Stock Price with HMM Regime Highlights', fontsize=14, fontweight='bold')
        ax.set_xlabel('Date');  ax.set_ylabel('Adjusted Close ($)')
        ax.grid(True, alpha=0.3)

        from matplotlib.patches import Patch
        legend_handles = (
            [plt.Line2D([0], [0], color='black', linewidth=1.5, label='Price')]
            + [Patch(color=state_color[s], label=s) for s in highlight_states]
        )
        ax.legend(handles=legend_handles, loc='upper left')
        plt.tight_layout()
        display(fig)
        plt.close(fig)