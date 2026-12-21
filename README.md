# Strategy Backtester

[![CI](https://github.com/tanguylechap/strategy-backtester/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/tanguylechap/strategy-backtester/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg)

A Python research platform for systematic trading strategies. It covers the
full research loop: fetching and caching market data, generating signals,
backtesting, validating for overfitting, constructing multi-strategy portfolios
with explicit risk gates, and paper-trading the same strategy stack through
Alpaca's paper API. It ships with an interactive Jupyter widget terminal and an
automated test suite.

The installable package and CLI are named `quant_research` / `quant-research`.

## Screenshots
Backtester:
<img width="1291" height="787" alt="image" src="https://github.com/user-attachments/assets/ef48582a-ab98-442a-8fff-bfc8f770197e" />

Live Paper Fund:
<img width="1246" height="783" alt="image" src="https://github.com/user-attachments/assets/64d62a1d-63f3-491f-b2a7-0dbd9a752a6f" />
<img width="1268" height="592" alt="image" src="https://github.com/user-attachments/assets/9a7da090-7c7f-446f-9805-748357e3ea06" />


## Features

- **Backtesting engine** — 13 built-in strategies, single- and multi-ticker
  runs, long/short portfolios, regime overlays, walk-forward optimisation and a
  shared transaction-cost model.
- **ML and cross-sectional alpha** — walk-forward ML alpha with purged
  train/validation splits and ensembles, plus cross-sectional ranking models.
- **Validation suite** — out-of-sample checks, Combinatorial Purged
  Cross-Validation (CPCV), Probability of Backtest Overfitting (PBO), Deflated
  Sharpe Ratio (DSR), regime analysis and GARCH synthetic stress tests.
- **Risk management** — strategy, book and fund limits; pre-trade gates that
  pass, scale or reject exposure; drawdown kill switch; volatility targeting.
- **Multi-strategy fund** — equal-weight, risk-parity, Kelly, inverse-volatility
  and custom allocators, overlays, rebalancing, NAV calculation and reporting.
- **Execution layer** — shared `CostModel`, order/fill `Ledger` and
  `MarketVenue` simulation with parity tests against the legacy simulator.
- **Interactive notebook UI** — ipywidgets + Plotly terminal with
  **Backtester**, **Live Paper Fund** and **Help & Concepts** tabs, dark theme,
  optimisation progress and exports.
- **Live paper trading** — Alpaca paper-only runner for eight equity
  strategies, delayed data, HMM regime overlay and dry-run-by-default safety.
- **Data layer** — yfinance daily prices with a local cache, feature
  engineering and universe helpers; optional Polymarket loaders.

Built-in strategies: Buy & Hold, Moving Average Crossover, RSI Strategy, Mean
Reversion (BB), Momentum, MACD Crossover, Hull Suite, Composite Alpha,
Long-Short Portfolio, ML Alpha, Ranking Alpha, Polymarket Arb and Polymarket
Mean Rev.

## Quickstart

Requires **Python 3.12 or 3.13** (both are tested in CI).

```bash
git clone https://github.com/tanguylechap/strategy-backtester.git
cd strategy-backtester
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"

pytest -q
python -m quant_research --list-strategies
```

### Offline demo (no network)

```bash
python examples/quickstart.py
```

This runs a synthetic multi-ticker Moving Average Crossover backtest and prints
per-ticker and portfolio metrics.

### CLI backtest

The CLI downloads daily data through yfinance on first use. Results are cached
under `cache/`.

```bash
python -m quant_research --list-strategies

python -m quant_research \
  --tickers SPY \
  --strategy "Buy & Hold" \
  --start 2020-01-01 --end 2024-12-31 \
  --capital 100000

python -m quant_research \
  --tickers SPY QQQ AAPL \
  --strategy "Moving Average Crossover" \
  --params '{"short_ma": 20, "long_ma": 50}'

python -m quant_research --tickers SPY --strategy "Buy & Hold" --validate
```

### Jupyter UI

```bash
pip install jupyterlab
jupyter lab
```

In a notebook cell:

```python
from quant_research.ui.notebook import HedgeFundBacktester

HedgeFundBacktester().display_interface()
```

The terminal includes a Backtester tab (data, strategies, parameters, risk
controls, charts, optimisation, validation), a Live Paper Fund tab (paper-trading
configuration and backtest helper) and a Help & Concepts tab.

### Optional extras

```bash
pip install -e ".[ml]"          # xgboost, lightgbm, statsmodels, hmmlearn, arch
pip install -e ".[live]"        # alpaca-py, hmmlearn, joblib
pip install -e ".[data]"        # pandas_ta, pandas-datareader, python-dotenv, pyarrow
pip install -e ".[polymarket]"  # datasets, duckdb, polars, pyarrow
```

## Live paper trading

The `quant_research.live` package talks only to Alpaca's paper endpoint; the
loader rejects any non-paper host, credentials are read from outside the
repository, and the runner is a dry run unless `--submit` is passed.

```bash
pip install -e ".[live]"

# Read-only account, data and universe checks
quant-research-live --account dev

# Dry-run rebalance plan (no orders submitted)
quant-research-paper --account dev

# Submit paper orders
quant-research-paper --account dev --submit
```

Credentials live in `~/.config/quant_research/alpaca_paper.env` (see
`.env.example`) or in environment variables. Never commit real keys. Full setup
instructions, safety notes and configuration options are in
[docs/LIVE_TRADING.md](docs/LIVE_TRADING.md).

## Architecture

```text
Data (yfinance / cache)
        │
        ▼
Feature engineering ──▶ Alpha generators (ML / cross-sectional ranking)
        │                         │
        ▼                         ▼
Strategy engine ◀──── Strategy registry / plugin adapters
        │
        ├──▶ BacktestRunner ──▶ Analytics / metrics
        │          │
        │          ├──▶ Validation (OOS, CPCV, PBO, DSR, regimes, GARCH)
        │          ├──▶ Multi-strategy fund (allocator → overlay → risk gates → NAV)
        │          └──▶ Execution (CostModel, Ledger, MarketVenue)
        │
        ├──▶ Jupyter UI (ipywidgets + Plotly)
        └──▶ Live paper runner (Alpaca paper API, dry-run by default)
```

### Project structure

```text
quant_research/
  alpha/          ML and cross-sectional ranking generators
  analytics/      metrics, regime detection, risk analytics
  backtesting/    runner, optimisation, config/result containers
  config/         YAML defaults, strategy parameters, limits, live config
  core/           plugin base, registry, signal types
  data/           yfinance provider, cache, features, universe, Polymarket loader
  execution/      CostModel, Ledger, MarketVenue, order/portfolio primitives
  fund/           multi-strategy fund, NAV, reporting, portfolio constructor
  live/           Alpaca paper-only broker, data, execution, runner, smoke checks
  plugins/        strategy, data, risk and composer plugin adapters
  risk/           limits, risk gates, policy, fund/strategy risk monitors
  strategies/     strategy implementations, registry, orchestrator, allocators
  ui/             ipywidgets + Plotly notebook terminal
  utils/          time and validation helpers
  validation/     walk-forward, CPCV, PBO, DSR, regimes, synthetic stress
  visualization/  plotting helpers
tests/            automated tests (682 passing, 10 skipped)
examples/         offline quickstart script
scripts/          additional integration scripts
docs/             live-trading guide and screenshots
```

## Testing and quality

- `pytest -q` — 682 passed, 10 skipped (skips are optional `pandas_ta` tests).
- `ruff check quant_research tests` — lint is clean.
- GitHub Actions CI runs lint, CLI smoke, wheel package-data verification and
  the full test suite on Python 3.12 and 3.13 (`.github/workflows/ci.yml`).
- A golden-master test (`tests/test_golden_master.py`) pins backtest numerics
  against a stored baseline, and parity tests lock execution/fund refactors.

## Limitations and disclaimer

This is research and educational software, not a production trading system and
not financial advice. Backtests are simulations based on historical data and
do not guarantee future results. Data is adjusted/yfinance-based and not fully
point-in-time; some fund/portfolio paths are in-sample diagnostics; the live
module is paper-trading only and uses delayed data. Read
[LIMITATIONS.md](LIMITATIONS.md) for the detailed list of modelling caveats.

## License

MIT — see [LICENSE](LICENSE).
