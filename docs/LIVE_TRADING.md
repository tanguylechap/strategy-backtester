# Live paper trading (Alpaca)

The `quant_research.live` package connects the strategy stack to **Alpaca's
paper-trading API**. It is paper-only by construction:

- Credentials are loaded from the environment or from
  `~/.config/quant_research/alpaca_paper.env` (never from the repository).
- `ALPACA_PAPER_BASE_URL` must be `https://paper-api.alpaca.markets`; any other
  host is rejected.
- The runner is a **dry run by default**. Nothing is submitted until `--submit`
  is passed.
- The read-only smoke tool never submits orders.

## 1. Install

```bash
pip install -e ".[live]"
```

The `live` extra installs `alpaca-py`, `hmmlearn` and `joblib`.

## 2. Configure paper credentials

Create the credentials file outside the repository:

```bash
mkdir -p ~/.config/quant_research
cp .env.example ~/.config/quant_research/alpaca_paper.env
# edit ~/.config/quant_research/alpaca_paper.env with your paper keys
```

`dev` and `fund` are two optional paper accounts. Required variables per
account are `ALPACA_PAPER_<ACCOUNT>_KEY_ID` and
`ALPACA_PAPER_<ACCOUNT>_SECRET_KEY`; `ALPACA_PAPER_BASE_URL` is optional and
defaults to the paper endpoint. Environment variables override values from the
file, and `ALPACA_PAPER_ENV_FILE` can point to a different file.

Never commit keys. `.env`, `.env.*` and `*.log` are git-ignored.

## 3. Read-only checks

```bash
quant-research-live --account dev
quant-research-live --account both --skip-market
quant-research-live --account dev --json
```

This prints account status, buying power, positions and delayed-market-data
checks. It never places orders.

## 4. Dry run

```bash
quant-research-paper --account dev
```

The default run computes target weights for the enabled strategies, fetches
delayed bars and prints the rebalancing plan without submitting orders. Useful
options:

```bash
quant-research-paper --account dev --config quant_research/config/live_strategies.yaml
quant-research-paper --account dev --loop --wait-for-open      # every minute while open
quant-research-paper --account dev --cache-dir cache/live --log-file logs/paper.log
```

## 5. Submit paper orders

```bash
quant-research-paper --account dev --submit
```

`--submit` is required to send orders, and the broker wrapper only talks to the
paper endpoint. Start with the smoke tool and a dry run before using `--submit`.

## Strategy configuration

`quant_research/config/live_strategies.yaml` selects the enabled strategies,
their capital weights, parameters and optional HMM regime overlay multipliers.
The same file is edited by the **Live Paper Fund** tab in the notebook UI.

The default live roster contains eight equity strategies: `buy_hold`,
`ma_crossover`, `rsi_strategy`, `mean_reversion`, `momentum`, `macd_crossover`,
`composite` and `long_short`. Polymarket strategies are excluded from live
trading.

## Limitations

This is a research and paper-trading integration, not a production execution
system: it uses delayed market data and minute bars, rebalances with simple
market orders, and does not simulate order-book queues, partial fills or
latency. See [../LIMITATIONS.md](../LIMITATIONS.md) for the full list.
