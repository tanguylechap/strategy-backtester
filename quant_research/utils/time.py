"""Shared utility functions."""
import pandas as pd


def strip_timezone(obj):
    """
    Return a copy of ``obj`` with timezone information removed from its index
    and from any datetime-like columns (DataFrame only).

    Works on pandas DataFrame, Series, or DatetimeIndex.
    """
    if hasattr(obj, 'index'):  # DataFrame or Series
        obj = obj.copy()
        if hasattr(obj.index, 'tz') and obj.index.tz is not None:
            obj.index = obj.index.tz_convert('UTC').tz_localize(None)
        if isinstance(obj, pd.DataFrame):
            for col in obj.columns:
                if isinstance(obj[col].dtype, pd.DatetimeTZDtype):
                    obj[col] = obj[col].dt.tz_convert('UTC').dt.tz_localize(None)
        return obj
    elif hasattr(obj, 'tz'):  # DatetimeIndex
        if obj.tz is not None:
            return obj.tz_convert('UTC').tz_localize(None)
        return obj
    return obj