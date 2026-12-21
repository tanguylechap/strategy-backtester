"""Searchable Help & Concepts glossary for the Quant Research Terminal."""
from __future__ import annotations

from typing import Any, Dict, List

import ipywidgets as widgets

from .components import esc, pill

TOOLTIP_KEYS: Dict[str, str] = {
    "use_market_impact": "Apply a square-root market impact cost based on order size versus average daily volume.",
    "market_impact_coef": "Scales the market impact cost. Higher values assume more price impact per unit of ADV.",
    "max_adv_fraction": "Maximum share of average daily volume allowed per order; orders above this are capped.",
    "ml_regime_checkbox": "Split the sample into hidden volatility regimes with a Gaussian mixture model.",
    "ml_n_regimes": "Number of GMM regimes to fit. More regimes fit finer market states but risk overfitting.",
    "ml_vol_scale": "Divide position size by recent volatility so risk stays roughly constant across regimes.",
    "ml_purge_window": "Purged cross-validation drops training samples whose labels overlap the test window.",
    "ml_embargo_window": "Extra days removed after each test fold to prevent leakage from serial correlation.",
    "use_ensemble": "Combine XGBoost, LightGBM and Random Forest predictions into one blended signal.",
    "ensemble_weighting": "How models are blended: equal weights, prior out-of-sample Sharpe, or rank-based weights.",
    "ensemble_regime_adapt": "Up-weight defensive models when the VIX regime is stressed.",
    "mc_checkbox": "Resample daily returns 1,000 times to estimate a confidence band for performance and drawdown.",
    "regime_checkbox": "Classify market states and report performance, exposure and multipliers by regime.",
    "regime_method": "Regime model: volatility buckets, trend classification, or a causal walk-forward HMM.",
    "regime_source": "Whether regimes come from the shared benchmark or are fitted separately for each ticker.",
    "regime_multiplier_scope": "Share one regime-to-multiplier map across tickers or fit a separate map per ticker.",
    "regime_shrinkage": "Blend per-ticker multipliers toward the shared map; 1.0 uses only the shared map.",
    "hmm_states": "Number of hidden regime states. States are ordered by volatility after each fit.",
    "hmm_train": "Rolling training window (in trading days) used to fit the causal HMM.",
    "hmm_test": "Out-of-sample block length between HMM refits.",
    "hmm_smooth": "Rolling median applied to regime labels; values above 1 reduce whipsaw but distort returns.",
    "hmm_sort_by": "How states are numbered. Use volatility for multipliers; mean_return is visualisation-only.",
    "beta_neutral": "Hedge the portfolio beta to the benchmark so returns are less directional.",
    "use_orchestrator": "Blend several strategies and rebalance them dynamically by recent performance.",
    "robustness_btn": "Stress-test the strategy across costs, lookbacks and parameter perturbations.",
    "risk_btn": "Decompose returns by factor exposures and estimate VaR/CVaR.",
    "validation_btn": "Run purged walk-forward validation with CPCV, PBO and deflated Sharpe checks.",
    "opt_checkbox": "Grid-search parameter ranges and rank combinations by the chosen metric.",
    "opt_metric": "Score used to rank parameter combinations. Prefer risk-adjusted metrics over raw return.",
    "opt_apply_regime": "Apply the HMM regime multiplier when scoring each candidate.",
    "wf_checkbox": "Roll the optimiser through time: fit on past data, then test on unseen data.",
    "wf_train": "In-sample length for each walk-forward fold.",
    "wf_test": "Out-of-sample length for each walk-forward fold.",
}

HELP_TOPICS: List[Dict[str, str]] = [
    # ---------- Metrics ----------
    {
        "key": "total_return",
        "title": "Total Return",
        "category": "Metrics",
        "definition": "Cumulative change in portfolio value over the whole test period. It compounds daily returns and does not adjust for time in the market or risk taken.",
        "formula": "Equity_end / Equity_start - 1",
    },
    {
        "key": "cagr",
        "title": "CAGR",
        "category": "Metrics",
        "definition": "Compound annual growth rate: the constant yearly return that would grow the starting capital to the ending equity over the test span. Useful for comparing periods of different lengths.",
        "formula": "(Equity_end / Equity_start) ^ (252 / trading_days) - 1",
    },
    {
        "key": "annual_volatility",
        "title": "Annual Volatility",
        "category": "Metrics",
        "definition": "Standard deviation of daily strategy returns scaled to a yearly figure. It measures the size of equity swings, not their direction.",
        "formula": "std(daily_returns) * sqrt(252)",
    },
    {
        "key": "sharpe_ratio",
        "title": "Sharpe Ratio",
        "category": "Metrics",
        "definition": "Annualised excess return per unit of total volatility above the risk-free rate. Higher is better, but very high Sharpe on short or optimised backtests should be treated with scepticism.",
        "formula": "(mean(daily_return - rf_daily) / std(daily_return)) * sqrt(252)",
    },
    {
        "key": "sortino_ratio",
        "title": "Sortino Ratio",
        "category": "Metrics",
        "definition": "Like the Sharpe Ratio, but only penalises downside volatility. It answers how much return the strategy earns per unit of harmful (negative) daily movement.",
        "formula": "(mean(daily_return - rf_daily) / downside_deviation) * sqrt(252)",
    },
    {
        "key": "calmar_ratio",
        "title": "Calmar Ratio",
        "category": "Metrics",
        "definition": "Annual return divided by maximum drawdown. It compares reward with the worst peak-to-trough loss experienced in the backtest.",
        "formula": "CAGR / abs(Max Drawdown)",
    },
    {
        "key": "max_drawdown",
        "title": "Max Drawdown",
        "category": "Risk",
        "definition": "The largest peak-to-trough decline in equity during the test period. It is reported as a negative percentage and is a key measure of pain tolerance.",
        "formula": "min(Equity / running_peak - 1)",
    },
    {
        "key": "win_rate",
        "title": "Win Rate",
        "category": "Metrics",
        "definition": "Share of active days or trades with positive returns. A high win rate does not automatically imply a profitable strategy if losses are much larger than wins.",
    },
    {
        "key": "profit_factor",
        "title": "Profit Factor",
        "category": "Metrics",
        "definition": "Gross profits divided by gross losses. Above 1.0 means total wins exceed total losses; values above 1.5 are generally strong for daily strategies.",
    },
    {
        "key": "information_ratio",
        "title": "Information Ratio",
        "category": "Metrics",
        "definition": "Active return versus the benchmark divided by tracking error. It measures how consistently the strategy beats its benchmark per unit of relative risk.",
        "formula": "mean(strategy - benchmark) / tracking_error * sqrt(252)",
    },
    {
        "key": "tracking_error",
        "title": "Tracking Error",
        "category": "Metrics",
        "definition": "Annualised volatility of the return difference between the strategy and its benchmark. Low tracking error means returns closely follow the benchmark.",
    },
    {
        "key": "alpha_beta",
        "title": "Alpha & Beta",
        "category": "Metrics",
        "definition": "Beta measures sensitivity to benchmark moves; Alpha is the return left over after adjusting for that market exposure. A market-neutral strategy should target Beta near zero and positive Alpha.",
    },
    {
        "key": "deflated_sharpe",
        "title": "Deflated Sharpe Ratio",
        "category": "Validation",
        "definition": "A Sharpe Ratio adjusted for the number of trials, skewness, kurtosis and sample length. It asks: could this Sharpe have appeared by luck after searching many parameter combinations?",
    },
    {
        "key": "var_cvar",
        "title": "VaR & CVaR",
        "category": "Risk",
        "definition": "Value at Risk is the loss threshold not expected to be exceeded on a given share of days (for example 95%). CVaR (expected shortfall) is the average loss on the worst days beyond that threshold.",
    },
    {
        "key": "ulcer_index",
        "title": "Ulcer Index",
        "category": "Risk",
        "definition": "Measures the depth and duration of drawdowns rather than their speed. Higher values mean the strategy spends more time deep underwater.",
    },
    {
        "key": "turnover",
        "title": "Turnover & Cost Drag",
        "category": "Execution",
        "definition": "Turnover is how much the portfolio is traded per year; cost drag is the annual return lost to commissions, slippage and market impact. High-turnover strategies need a stronger gross edge.",
    },
    # ---------- Backtesting & Validation ----------
    {
        "key": "out_of_sample",
        "title": "In-Sample vs Out-of-Sample",
        "category": "Validation",
        "definition": "In-sample data is used to fit or tune a strategy. Out-of-sample data is held back to test it. Performance that only exists in-sample is likely overfit.",
    },
    {
        "key": "walk_forward",
        "title": "Walk-Forward Analysis",
        "category": "Validation",
        "definition": "Rolls the strategy forward through time: fit parameters on a training window, test on the next unseen window, then move both windows forward. It simulates how a strategy would have been used in real time.",
    },
    {
        "key": "purged_cv",
        "title": "Purged Cross-Validation",
        "category": "Validation",
        "definition": "Cross-validation that removes training observations whose label horizon overlaps the test period. This prevents leaking future information when labels span several days.",
    },
    {
        "key": "embargo",
        "title": "Embargo Window",
        "category": "Validation",
        "definition": "An extra gap of days removed after each test set. It guards against leakage caused by serial correlation between nearby observations.",
    },
    {
        "key": "cpcv",
        "title": "Combinatorial Purged CV (CPCV)",
        "category": "Validation",
        "definition": "Builds many different train/test splits from a small sample and estimates the distribution of out-of-sample performance. It is more robust than a single backtest split.",
    },
    {
        "key": "pbo",
        "title": "Probability of Backtest Overfitting (PBO)",
        "category": "Validation",
        "definition": "Estimates how often the best in-sample parameter set ranks poorly out-of-sample. High PBO means the optimisation result is likely fragile.",
    },
    {
        "key": "monte_carlo",
        "title": "Monte Carlo Simulation",
        "category": "Validation",
        "definition": "Re-shuffles or resamples historical daily returns to generate many alternative equity paths. The 5th-95th percentile fan shows how much the outcome could vary purely from sequence luck.",
    },
    {
        "key": "robustness",
        "title": "Robustness Check",
        "category": "Validation",
        "definition": "Re-tests the strategy with small changes to costs, lookbacks and parameters. A strategy whose edge disappears under tiny changes is not robust.",
    },
    {
        "key": "lookahead_bias",
        "title": "Look-Ahead Bias",
        "category": "Validation",
        "definition": "Using information that was not actually available at the decision time, such as today's close to trade at today's open. It makes backtests look better than live trading.",
    },
    {
        "key": "survivorship_bias",
        "title": "Survivorship Bias",
        "category": "Validation",
        "definition": "Testing only on tickers that exist today, ignoring delisted or failed companies. This overstates historical returns, especially in broad universes.",
    },
    # ---------- Regimes ----------
    {
        "key": "regime_overlay",
        "title": "Regime Overlay",
        "category": "Regimes",
        "definition": "Scales strategy exposure up or down depending on the detected market state. The multiplier is applied to signals or returns after the base strategy is calculated.",
    },
    {
        "key": "volatility_regime",
        "title": "Volatility Regimes",
        "category": "Regimes",
        "definition": "Classifies days into low, normal and high volatility buckets using rolling realised volatility of the benchmark. Simpler and more stable than learned state models.",
    },
    {
        "key": "trend_regime",
        "title": "Trend Regimes",
        "category": "Regimes",
        "definition": "Classifies the market as bull, bear or sideways using moving-average or return trends. Useful for strategies whose edge depends on persistent trends.",
    },
    {
        "key": "hmm",
        "title": "Hidden Markov Model (HMM)",
        "category": "Regimes",
        "definition": "A probabilistic model that infers hidden market states from observed returns and transitions between them. The terminal fits it causally in walk-forward blocks so future data never leaks into today's regime.",
    },
    {
        "key": "gmm",
        "title": "Gaussian Mixture Model (GMM)",
        "category": "Machine Learning",
        "definition": "Clusters observations into Gaussian components. In the ML Alpha strategy it groups feature rows into volatility/regime clusters, and the model trains separate predictors per cluster.",
    },
    {
        "key": "vix_adaptation",
        "title": "VIX Regime Adaptation",
        "category": "Machine Learning",
        "definition": "In the hybrid ensemble, the weights on defensive models are increased when the VIX is elevated. The idea is to shift toward models that behaved better in stressed markets.",
    },
    {
        "key": "regime_shrinkage",
        "title": "Regime Multiplier Shrinkage",
        "category": "Regimes",
        "definition": "Blends per-ticker regime multipliers toward a shared benchmark multiplier. Shrinkage reduces noisy extreme multipliers fitted on short histories.",
    },
    {
        "key": "causal_regimes",
        "title": "Causal Regime Fitting",
        "category": "Regimes",
        "definition": "Regimes are estimated only from data available up to each date and then applied to the next block. This avoids the classic mistake of fitting an HMM on the full sample before backtesting.",
    },
    # ---------- Machine Learning ----------
    {
        "key": "ml_alpha",
        "title": "ML Alpha",
        "category": "Machine Learning",
        "definition": "A supervised learning strategy that predicts forward returns from technical and market features, then converts predictions into long/short signals. Walk-forward splitting and purging protect against leakage.",
    },
    {
        "key": "ensemble",
        "title": "Hybrid Ensemble (XGB + LGB + RF)",
        "category": "Machine Learning",
        "definition": "Combines XGBoost, LightGBM and Random Forest predictions into one signal. Ensembling reduces model-specific noise and usually improves out-of-sample stability.",
    },
    {
        "key": "ensemble_weighting",
        "title": "Ensemble Weighting",
        "category": "Machine Learning",
        "definition": "How the individual models are blended: equal weights, weights based on prior out-of-sample Sharpe, or rank-based weights. Only information available before the test block should be used.",
    },
    {
        "key": "vol_scaling",
        "title": "Volatility Scaling",
        "category": "Machine Learning",
        "definition": "Divides position size by recent realised volatility so each position contributes a similar amount of risk regardless of the regime.",
    },
    {
        "key": "feature_importance",
        "title": "Feature Importance",
        "category": "Machine Learning",
        "definition": "Ranks inputs by how much the fitted model relies on them. High importance can signal genuine predictive power or simply overfitting to noise; cross-check with out-of-sample results.",
    },
    {
        "key": "ml_ranking",
        "title": "Ranking Alpha",
        "category": "Machine Learning",
        "definition": "Ranks the universe by forecast score and goes long the top names and short the bottom names. It focuses on relative ordering rather than the absolute level of predictions.",
    },
    # ---------- Optimisation ----------
    {
        "key": "grid_search",
        "title": "Parameter Grid Search",
        "category": "Optimisation",
        "definition": "Tests a grid of parameter combinations and ranks them by the chosen metric. Dense grids increase the risk of overfitting through multiple testing.",
    },
    {
        "key": "optimisation_metric",
        "title": "Optimisation Metric",
        "category": "Optimisation",
        "definition": "The score used to rank candidate parameter sets. Risk-adjusted metrics such as Sharpe, Sortino or Calmar are usually preferable to raw CAGR because they penalise volatility and drawdown.",
    },
    {
        "key": "walk_forward_optimisation",
        "title": "Walk-Forward Optimisation",
        "category": "Optimisation",
        "definition": "Runs grid search inside a rolling train window and applies the winning parameters to the following unseen test window. It measures whether parameter selection generalises over time.",
    },
    {
        "key": "universe_optimisation",
        "title": "Universe Optimisation",
        "category": "Optimisation",
        "definition": "Optimises one parameter set across all tickers in the universe, equal-weighting the resulting portfolio. It is slower but less likely to fit one stock's idiosyncrasies.",
    },
    {
        "key": "parameter_ranges",
        "title": "Parameter Ranges (Min / Max / Step)",
        "category": "Optimisation",
        "definition": "Bounds and spacing for each strategy parameter searched during optimisation. Wider ranges explore more but increase the multiple-testing burden.",
    },
    # ---------- Portfolio & Execution ----------
    {
        "key": "orchestrator",
        "title": "Multi-Strategy Orchestrator",
        "category": "Portfolio",
        "definition": "Combines several strategies into one portfolio and dynamically rebalances their weights using recent performance. It diversifies signal types and can adapt to changing conditions.",
    },
    {
        "key": "long_short",
        "title": "Long-Short Portfolio",
        "category": "Portfolio",
        "definition": "Takes long positions in strong signals and short positions in weak signals, aiming for market-neutral returns. Gross exposure and short borrow costs matter for realistic results.",
    },
    {
        "key": "beta_neutrality",
        "title": "Beta Neutrality",
        "category": "Portfolio",
        "definition": "Hedges the portfolio's sensitivity to the benchmark so returns come mainly from stock selection or timing rather than market direction.",
    },
    {
        "key": "composite_alpha",
        "title": "Composite Alpha",
        "category": "Portfolio",
        "definition": "Blends multiple alpha signals into one composite score before forming positions. It is a simple way to diversify signal risk without running separate portfolios.",
    },
    {
        "key": "market_impact",
        "title": "Market Impact (Square-Root Model)",
        "category": "Execution",
        "definition": "Models the extra price movement caused by your own order. The square-root form scales impact with the square root of order size relative to average daily volume (ADV).",
        "formula": "impact_cost ∝ coef * sqrt(order_size / ADV)",
    },
    {
        "key": "adv",
        "title": "Average Daily Volume (ADV)",
        "category": "Execution",
        "definition": "Average number of shares traded per day. The max % of ADV control caps how much of a day's liquidity a single order can consume.",
    },
    {
        "key": "transaction_cost",
        "title": "Transaction Costs & Slippage",
        "category": "Execution",
        "definition": "Commission and execution friction charged whenever portfolio weights change. Realistic costs are one of the first things to stress-test in any strategy.",
    },
    # ---------- Live Fund ----------
    {
        "key": "live_paper_fund",
        "title": "Live Paper Fund",
        "category": "Live Fund",
        "definition": "A persistent forward-testing portfolio of enabled strategies with capital weights. It uses daily research bars to simulate the fund without sending real orders to a broker.",
    },
    {
        "key": "live_config",
        "title": "Live Strategy Config",
        "category": "Live Fund",
        "definition": "The saved YAML configuration listing enabled strategies, their capital weights, parameters and regime overlays. Weights must sum to 100% or less, with the remainder held as cash.",
    },
    {
        "key": "regime_overlay_live",
        "title": "Live Regime Overlay",
        "category": "Live Fund",
        "definition": "Per-strategy multipliers applied to live signals for each HMM regime state. They let a strategy take smaller positions in states where it historically struggled.",
    },
    {
        "key": "benchmark",
        "title": "Benchmark",
        "category": "Concepts",
        "definition": "The reference asset used to compute relative metrics such as Alpha, Beta, Information Ratio and regime classification. SPY is the common default for US equity strategies.",
    },
    {
        "key": "risk_free_rate",
        "title": "Risk-Free Rate",
        "category": "Concepts",
        "definition": "The annual return assumed available without risk. It is subtracted from strategy returns when computing Sharpe, Sortino and related metrics.",
    },
]


def get_entries() -> List[Dict[str, str]]:
    """Return glossary topics plus searchable entries for every control tooltip."""
    entries = [dict(topic) for topic in HELP_TOPICS]
    for key, tooltip in TOOLTIP_KEYS.items():
        entries.append({
            "key": f"tooltip:{key}",
            "title": key.replace("_", " ").title(),
            "category": "Control help",
            "definition": tooltip,
        })
    return entries


def categories() -> List[str]:
    return sorted({entry["category"] for entry in get_entries()})


def search_help(query: str = "", category: str = "All") -> List[Dict[str, str]]:
    """Filter glossary entries by category and a case-insensitive text query."""
    query_norm = (query or "").strip().lower()
    selected_category = category or "All"
    results = []
    for entry in get_entries():
        if selected_category != "All" and entry.get("category") != selected_category:
            continue
        if query_norm:
            haystack = " ".join([
                entry.get("key", ""),
                entry.get("title", ""),
                entry.get("category", ""),
                entry.get("definition", ""),
                entry.get("formula", ""),
            ]).lower()
            if query_norm not in haystack:
                continue
        results.append(entry)
    return results


def render_entries_html(entries: List[Dict[str, str]]) -> str:
    if not entries:
        return ""
    cards = []
    for entry in entries:
        category = entry.get("category", "")
        formula = entry.get("formula")
        formula_html = ""
        if formula:
            formula_html = (
                '<div class="qrx-help" style="margin-top:6px;">'
                f'<code style="color:var(--qrx-accent);">{esc(formula)}</code></div>'
            )
        cards.append(
            '<div class="qrx-card qrx-help-entry" style="margin-bottom:10px;padding:13px 15px;">'
            '<div style="display:flex;align-items:center;justify-content:space-between;gap:10px;">'
            f'<div style="font-size:14px;font-weight:700;color:var(--qrx-text);">'
            f'{esc(entry.get("title", ""))}</div>'
            f'{pill(category, "neutral")}</div>'
            f'<div class="qrx-help" style="margin-top:6px;">{esc(entry.get("definition", ""))}</div>'
            f'{formula_html}</div>'
        )
    return "".join(cards)


class HelpPanel:
    """Searchable Help & Concepts panel exposed as a ChromeTabs tab."""

    def __init__(self):
        self._entries = get_entries()
        self.search_input = widgets.Text(
            value="",
            placeholder="Search metrics, concepts and controls (e.g. Sharpe, HMM, walk-forward)…",
            layout=widgets.Layout(flex="1 1 auto", width="auto"),
        )
        self.category_dropdown = widgets.Dropdown(
            options=["All"] + categories(),
            value="All",
            description="Category:",
            style={"description_width": "initial"},
            layout=widgets.Layout(width="240px"),
        )
        self.count_html = widgets.HTML()
        self.results_html = widgets.HTML()
        self.search_input.observe(self._on_filter_change, names="value")
        self.category_dropdown.observe(self._on_filter_change, names="value")

        header = widgets.HTML(
            '<div class="qrx-card" style="margin-bottom:12px;">'
            '<div class="qrx-card-title">Help &amp; Concepts</div>'
            '<div style="font-size:20px;font-weight:700;color:var(--qrx-text);">'
            'Glossary and control reference</div>'
            '<div class="qrx-help" style="margin-top:6px;">'
            'Search for metrics, risk concepts, regime models, validation methods and '
            'optimisation terms. Hover tooltips on controls are mirrored in the '
            '<b>Control help</b> category.</div></div>'
        )
        controls = widgets.HBox(
            [self.search_input, self.category_dropdown],
            layout=widgets.Layout(width="100%", align_items="center"),
        )
        self.widget = widgets.VBox(
            [header, controls, self.count_html, self.results_html],
            layout=widgets.Layout(width="100%"),
        )
        self.widget.add_class("qrx-help-panel")
        self._render()

    def _on_filter_change(self, _change=None) -> None:
        self._render()

    def filtered_entries(self) -> List[Dict[str, str]]:
        return search_help(self.search_input.value, self.category_dropdown.value)

    def _render(self) -> None:
        entries = self.filtered_entries()
        self.count_html.value = (
            f'<div class="qrx-help" style="margin:2px 0 10px 2px;">'
            f'Showing {len(entries)} of {len(self._entries)} entries</div>'
        )
        if entries:
            self.results_html.value = render_entries_html(entries)
        else:
            query = self.search_input.value or ""
            self.results_html.value = (
                '<div class="qrx-empty"><div class="qrx-empty-title">No matching concepts</div>'
                f'<div>Try a different search than “{esc(query)}”. Try Sharpe, HMM, '
                'walk-forward or Monte Carlo.</div></div>'
            )
