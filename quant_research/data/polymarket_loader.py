"""Streaming loader for aliplayer1/polymarket-crypto-updown dataset.
Uses HuggingFace datasets streaming + DuckDB for persistence.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, List, Iterator, Any
from pathlib import Path
import logging

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None

try:
    import duckdb
except ImportError:
    duckdb = None

try:
    import polars as pl
except ImportError:
    pl = None

logger = logging.getLogger(__name__)

# DuckDB HuggingFace extension detection
_HF_EXT_LOADED = False
if duckdb is not None:
    try:
        conn_test = duckdb.connect()
        conn_test.execute("INSTALL hf; LOAD hf;")
        _HF_EXT_LOADED = True
        conn_test.close()
    except Exception:
        pass


class PolymarketLoader:
    """Memory-efficient streaming loader for Polymarket data.

    16GB RAM strategy: NEVER materialize full datasets.
    - markets: ~104K rows -> load fully (~15 MB)
    - prices/orderbook/spot: STREAM via iterators
    """

    DATASET_ID = "aliplayer1/polymarket-crypto-updown"
    CONFIGS = ['markets', 'prices', 'orderbook', 'spot_prices']

    _MARKET_SCHEMA = """
        market_id VARCHAR, question VARCHAR, crypto VARCHAR,
        timeframe VARCHAR, volume DOUBLE, resolution INTEGER,
        start_ts BIGINT, end_ts BIGINT, closed_ts BIGINT,
        condition_id VARCHAR, up_token_id VARCHAR, down_token_id VARCHAR,
        slug VARCHAR, fee_rate_bps INTEGER
    """

    def __init__(self, cache_dir: str = "cache/polymarket"):
        if duckdb is None:
            raise ImportError(
                "PolymarketLoader requires the optional 'polymarket' "
                "dependencies (duckdb, datasets, polars).")
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "polymarket.duckdb"
        self.con = duckdb.connect(str(self.db_path))
        if _HF_EXT_LOADED:
            self.con.execute("INSTALL hf; LOAD hf;")
        self._init_schema()

    def close(self):
        """Close the DuckDB connection."""
        if hasattr(self, 'con') and self.con:
            try:
                self.con.close()
            except Exception:
                pass
            self.con = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
        return False

    # ── Schema ──────────────────────────────────────────────────────

    def _init_schema(self):
        """Create table + views + populate on first init."""
        self.con.execute(f"CREATE TABLE IF NOT EXISTS markets ({self._MARKET_SCHEMA})")
        count = self.con.execute("SELECT COUNT(*) FROM markets").fetchone()[0]
        if count == 0:
            import os
            limit = os.environ.get('POLYMARKET_MAX_MARKETS')
            self._load_markets(max_rows=int(limit) if limit else None)

        if _HF_EXT_LOADED:
            for cfg in ['prices', 'orderbook', 'spot_prices']:
                self.con.execute(f"""
                    CREATE OR REPLACE VIEW v_{cfg} AS
                    SELECT * FROM hf.load_dataset('{self.DATASET_ID}', '{cfg}', split='train')
                """)

    def _load_markets(self, batch_size: int = 5000, max_rows: Optional[int] = None):
        """Load markets table.  Set *max_rows* to limit for testing."""
        if load_dataset is None:
            raise ImportError("PolymarketLoader requires the 'datasets' package.")
        ds = load_dataset(self.DATASET_ID, 'markets', split='train', streaming=True)
        cols = ['market_id', 'question', 'crypto', 'timeframe', 'volume',
                'resolution', 'start_ts', 'end_ts', 'closed_ts',
                'condition_id', 'up_token_id', 'down_token_id', 'slug', 'fee_rate_bps']
        batch = []
        loaded = 0
        for row in ds:
            batch.append(tuple(row[c] for c in cols))
            loaded += 1
            if len(batch) >= batch_size:
                self._insert_markets(batch)
                batch = []
            if max_rows is not None and loaded >= max_rows:
                break
        if batch:
            self._insert_markets(batch)
        if max_rows is not None:
            logger.info("Loaded %d markets (limited to %d)", loaded, max_rows)

    def _insert_markets(self, rows: List[tuple]):
        ph = ','.join(['?'] * len(rows[0]))
        self.con.executemany(f"INSERT INTO markets VALUES ({ph})", rows)

    # ── Market Queries ──────────────────────────────────────────────

    def get_liquid_markets(self,
                           min_volume: float = 1000,
                           assets: Optional[List[str]] = None,
                           timeframes: Optional[List[str]] = None,
                           start_ts: Optional[int] = None,
                           end_ts: Optional[int] = None) -> pl.DataFrame:
        """Filter for unresolved markets with sufficient volume."""
        query = "SELECT * FROM markets WHERE volume > ? AND resolution = -1"
        params: list = [min_volume]

        if assets:
            ph = ','.join(['?'] * len(assets))
            query += f" AND crypto IN ({ph})"
            params.extend(a.upper() for a in assets)
        if timeframes:
            ph = ','.join(['?'] * len(timeframes))
            query += f" AND timeframe IN ({ph})"
            params.extend(timeframes)
        if start_ts is not None:
            query += " AND start_ts >= ?"
            params.append(start_ts)
        if end_ts is not None:
            query += " AND end_ts <= ?"
            params.append(end_ts)

        return self.con.execute(query, params).pl()

    # ── Streaming Iterators ─────────────────────────────────────────

    def stream_prices(self,
                      market_ids: Optional[List[str]] = None,
                      batch_size: int = 10000) -> Iterator[List[dict]]:
        """Stream price history.  Each dict has: market_id, timestamp, up_price, down_price."""
        ds = load_dataset(self.DATASET_ID, 'prices', split='train', streaming=True)
        return self._stream_ids(ds, market_ids, batch_size)

    def stream_orderbook(self,
                         market_ids: Optional[List[str]] = None,
                         token_ids: Optional[List[str]] = None,
                         batch_size: int = 10000) -> Iterator[List[dict]]:
        """Stream orderbook snapshots.

        Each dict has: ts_ms, market_id, token_id, outcome (Up/Down),
        best_bid, best_ask, best_bid_size, best_ask_size.

        When the DuckDB HF extension is available, filtering is pushed down
        into the engine (``v_orderbook`` view) instead of scanning the full
        streaming dataset row by row client-side.
        """
        if _HF_EXT_LOADED:
            where = []
            params = []
            if market_ids is not None:
                ph = ','.join(['?'] * len(market_ids))
                where.append(f"market_id IN ({ph})")
                params.extend(list(market_ids))
            if token_ids is not None:
                ph = ','.join(['?'] * len(token_ids))
                where.append(f"token_id IN ({ph})")
                params.extend(list(token_ids))
            sql = "SELECT * FROM v_orderbook"
            if where:
                sql += " WHERE " + " AND ".join(where)
            pl_df = self.con.execute(sql, params).pl()
            batch = []
            for row in pl_df.iter_rows(named=True):
                batch.append(row)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch
            return

        if market_ids is not None or token_ids is not None:
            logger.warning("HF extension unavailable; orderbook filtering scans the full streaming dataset.")
        ds = load_dataset(self.DATASET_ID, 'orderbook', split='train', streaming=True)
        filter_fn = None
        if market_ids is not None:
            m_set = set(market_ids)
            if token_ids is not None:
                t_set = set(token_ids)
                filter_fn = lambda x, ms=m_set, ts=t_set: x['market_id'] in ms and x['token_id'] in ts
            else:
                filter_fn = lambda x, s=m_set: x['market_id'] in s
        elif token_ids is not None:
            t_set = set(token_ids)
            filter_fn = lambda x, s=t_set: x['token_id'] in s

        if filter_fn:
            ds = ds.filter(filter_fn)
        yield from self._batch_iter(ds, batch_size)

    def stream_spot(self, symbol: Optional[str] = None,
                    batch_size: int = 5000) -> Iterator[List[dict]]:
        ds = load_dataset(self.DATASET_ID, 'spot_prices', split='train', streaming=True)
        if symbol:
            ds = ds.filter(lambda x, s=symbol.lower(): x['symbol'] == s)
        return self._batch_iter(ds, batch_size)

    @staticmethod
    def _stream_ids(ds, market_ids=None, batch_size=10000) -> Iterator[List[dict]]:
        if market_ids is not None:
            m_set = set(market_ids)
            ds = ds.filter(lambda x, s=m_set: x['market_id'] in s)
        return PolymarketLoader._batch_iter(ds, batch_size)

    @staticmethod
    def _batch_iter(ds, batch_size: int) -> Iterator[List[dict]]:
        batch = []
        for row in ds:
            batch.append(dict(row))
            if len(batch) >= batch_size:
                yield batch
                batch = []
        if batch:
            yield batch

    # ── Build backtest DataFrame ────────────────────────────────────

    def build_market_data(self, market_id: str,
                          outcome: str = 'Up',
                          include_orderbook: bool = True) -> pd.DataFrame:
        """Build a single-market DataFrame for backtesting.

        Merges prices with optional orderbook data, indexed by datetime.
        Returns a DataFrame with columns: price, best_bid, best_ask, volume.
        """
        # Prices
        price_batches = self.stream_prices(market_ids=[market_id], batch_size=50000)
        prices = []
        for batch in price_batches:
            prices.extend(batch)
        if not prices:
            return pd.DataFrame()
        df = pd.DataFrame(prices)
        price_col = 'up_price' if outcome == 'Up' else 'down_price'
        df['price'] = df[price_col].astype(float)
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='s')
        df = df.sort_values('timestamp').set_index('timestamp')

        # Orderbook
        if include_orderbook:
            token_col = 'up_token_id' if outcome == 'Up' else 'down_token_id'
            mkt_info = self.con.execute(
                f"SELECT {token_col} FROM markets WHERE market_id = ?", [market_id]
            ).fetchone()
            token_id = mkt_info[0] if mkt_info else None

            if token_id is None:
                logger.warning("No %s found for market %s; skipping orderbook merge.",
                               token_col, market_id)
            else:
                ob_batches = list(self.stream_orderbook(
                    market_ids=[market_id],
                    token_ids=[token_id],
                    batch_size=50000
                ))
                obs = []
                for batch in ob_batches:
                    obs.extend(batch)
                if obs:
                    ob_df = pd.DataFrame(obs)
                    ob_df['timestamp'] = pd.to_datetime(ob_df['ts_ms'], unit='ms')
                    ob_df = ob_df.sort_values('timestamp').set_index('timestamp')
                    ob_reindexed = ob_df[['best_bid', 'best_ask']].reindex(
                        df.index, method='ffill')
                    df['best_bid'] = ob_reindexed['best_bid'].astype(float).ffill()
                    df['best_ask'] = ob_reindexed['best_ask'].astype(float).ffill()

        # Market metadata: volume and per-market fee
        mkt_info = self.con.execute(
            "SELECT volume, fee_rate_bps FROM markets WHERE market_id = ?", [market_id]
        ).fetchone()
        volume = 0.0
        fee_bps = np.nan
        if mkt_info is not None and len(mkt_info) >= 2:
            try:
                volume = float(mkt_info[0]) if mkt_info[0] is not None else 0.0
            except (TypeError, ValueError):
                volume = 0.0
            try:
                fee_bps = float(mkt_info[1]) if mkt_info[1] is not None else np.nan
            except (TypeError, ValueError):
                fee_bps = np.nan
        df['volume'] = volume
        df['fee_rate_bps'] = fee_bps

        return df

    # ── Resolution Info ─────────────────────────────────────────────

    def get_resolutions(self, market_ids: List[str]) -> Any:
        ph = ','.join(['?'] * len(market_ids))
        return self.con.execute(f"""
            SELECT market_id, crypto, resolution, end_ts
            FROM markets WHERE market_id IN ({ph}) AND resolution != -1
        """, market_ids).pl()

    # ── Cost Model ──────────────────────────────────────────────────

    @staticmethod
    def estimate_fees(market_row: dict) -> float:
        fee_bps = market_row.get('fee_rate_bps')
        if fee_bps is None or fee_bps <= 0:
            logger.warning("Missing fee_rate_bps (%s); assuming no trading fee.", fee_bps)
            return 0.0
        return fee_bps / 10000
