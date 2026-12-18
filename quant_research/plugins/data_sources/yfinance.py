from __future__ import annotations

from typing import Dict, List

import pandas as pd

from quant_research.core.plugin_base import DataProviderPlugin
from quant_research.core.registry import register
from quant_research.core.schema_types import ParamDef
from quant_research.data.yfinance_provider import YFinanceProvider as _CoreYFinanceProvider


@register
class YFinanceProvider(DataProviderPlugin):
    name: str = "Yahoo Finance"
    internal_name: str = "yfinance"
    description: str = "Stock data sourced from Yahoo Finance via yfinance."
    tags: List[str] = ["equities", "daily"]

    params_schema: List[ParamDef] = [
        ParamDef(name="use_cache", label="Use cache", dtype=bool, default=True),
        ParamDef(name="max_return_cap", label="Max daily return cap",
                 dtype=float, default=0.5, min=0.1, max=10.0, step=0.1),
        ParamDef(name="verbose", label="Verbose logging", dtype=bool, default=False),
    ]

    def fetch(self, tickers: List[str],
              start_date: str,
              end_date: str,
              **params) -> Dict[str, pd.DataFrame]:
        provider = _CoreYFinanceProvider(cache_dir=params.get("cache_dir"))
        return provider.fetch(
            tickers, start_date, end_date,
            use_cache=params.get("use_cache", True),
            verbose=params.get("verbose", False),
            max_return_cap=params.get("max_return_cap", 0.5),
        )

    def fetch_benchmark(self, ticker: str,
                        start_date: str,
                        end_date: str,
                        **params) -> pd.DataFrame:
        provider = _CoreYFinanceProvider(cache_dir=params.get("cache_dir"))
        return provider.fetch_benchmark(
            ticker, start_date, end_date,
            use_cache=params.get("use_cache", True),
            verbose=params.get("verbose", False),
            max_return_cap=params.get("max_return_cap", 0.5),
        )
