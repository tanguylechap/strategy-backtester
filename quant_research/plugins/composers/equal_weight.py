from __future__ import annotations

from typing import Dict, List

import pandas as pd

from quant_research.core.plugin_base import StrategyComposer
from quant_research.core.registry import register
from quant_research.core.schema_types import ParamDef


def _extract_signal_column(sig_df: pd.DataFrame) -> pd.Series:
    if sig_df.empty:
        return pd.Series(dtype=float)
    if "Signal" in sig_df.columns:
        return sig_df["Signal"]
    return sig_df.iloc[:, 0]


@register
class EqualWeightComposer(StrategyComposer):
    name: str = "Equal Weight Composer"
    internal_name: str = "equal_weight"
    description: str = "Combines multiple strategy signals with equal weights."
    tags: List[str] = ["composer", "ensemble"]

    params_schema: List[ParamDef] = []

    def compose(self, data: Dict[str, pd.DataFrame],
                signals: Dict[str, pd.DataFrame],
                **params) -> pd.DataFrame:
        if not signals:
            raise ValueError("No signals to compose.")

        # Extract only the Signal column from each strategy to avoid
        # multi-column mismatches (e.g. MACD returns extra indicator columns).
        signal_series: Dict[str, pd.Series] = {}
        for name, sig_df in signals.items():
            signal_series[name] = _extract_signal_column(sig_df)

        names = list(signal_series.keys())
        weight = 1.0 / len(names)

        # Build a common index (union of all signal indices)
        common_idx = signal_series[names[0]].index
        for n in names[1:]:
            common_idx = common_idx.union(signal_series[n].index)

        result = None
        for name in names:
            sig = signal_series[name].reindex(common_idx, fill_value=0.0)
            if result is None:
                result = sig * weight
            else:
                result = result + sig * weight

        return result.to_frame("Signal")
