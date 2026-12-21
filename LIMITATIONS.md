# Project limitations

The platform is a vectorized research backtester. It is not a production
hedge-fund execution system.

## Data and point-in-time realism
- Yahoo Finance prices use current retroactively adjusted data (`auto_adjust=True`).
- The default universe is a static current list; there are no historical constituents or delisted names.
- Fundamentals are current snapshots without filing/publication lag.
- Universe liquidity/price membership uses end-of-bar data; treat it as close-of-day, not intraday PIT.
- Cache entries expire by TTL, but corporate-action revisions are not revalidated automatically.

## Fund and portfolio construction
- `MultiStrategyFund.run()` and `UnifiedPortfolio.run()` currently compute allocation, overlay and risk gates on the full supplied return history and apply constant weights. `FundResult.is_in_sample` and `UnifiedPortfolioResult.report_only/enforced` make this explicit.
- The fast path is an in-sample diagnostic. Causal walk-forward portfolio construction is not implemented.
- Fees, HWM, subscriptions/redemptions, equalization, pod kill/revive and hierarchical NAV are not implemented.

## Execution and costs
- Production strategy paths are vectorized return-drag simulations. The order-level `Ledger` / `MarketVenue` stack exists for parity/API testing and is not the main backtest executor.
- Commission and optional square-root impact are applied through `CostModel`; spread, borrow, cash financing and participation caps are only modeled in `Ledger`.
- Fund/orchestrator capital rescaling makes capital-dependent impact approximate.

## ML / ranking
- Cross-sectional ML does not implement every UI/config option (for example some tuning/regime/pruning paths).
- Ranking `loss_type` controls ensemble validation scoring, not a true pairwise/listwise training objective.
- Sector neutralization needs an injected/cached sector map; the default is offline (`sector_neutral=False`).
- CPCV/DSR/PBO are diagnostics, not a guarantee against overfitting; CPCV trains on non-test folds including future folds, so use walk-forward OOS for strict causality.

## Polymarket
- Polymarket strategies are approximations: binary token returns use percentage returns rather than complementary-contract payoff/collateral/resolution settlement.
- Historical market selection/volume filtering is not fully point-in-time (lifetime volume; unresolved-market selection).
- Orderbook spread/slippage/queue execution is not simulated; stress tests are simplified.

## Live paper trading (Alpaca)
- `quant_research/live/` is a paper-trading integration only: the credential loader rejects any host other than Alpaca's paper endpoint.
- It uses delayed market data and minute bars, rebalances with simple market orders and is a dry run by default (`--submit` is required to send paper orders).
- Order-book queues, partial fills, latency and exchange microstructure are not simulated; this is not a low-latency execution system.
- Credentials are read from the environment or `~/.config/quant_research/alpaca_paper.env` and are never stored in the repository.

## Future work (not implemented)
- PodLedger/Kill-revive, fee/HWM/flow accounting, hierarchical NAV/attribution.
- TimeGAN/diffusion synthetic stress testing (only GARCH prototype exists).
- Multi-asset provider adapters (crypto, futures, options, FRED, EDGAR, etc.).
