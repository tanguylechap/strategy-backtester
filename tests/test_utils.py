"""Tests for utility functions (strip_timezone)."""

import pandas as pd
import numpy as np


class TestStripTimezone:
    def test_series_tz_aware_to_naive(self):
        idx = pd.date_range("2020-01-01", periods=5, freq="B", tz="US/Eastern")
        s = pd.Series(np.random.randn(5), index=idx)
        from quant_research.utils import strip_timezone
        result = strip_timezone(s)
        assert result.index.tz is None
        assert len(result) == 5

    def test_series_tz_naive_passthrough(self):
        idx = pd.date_range("2020-01-01", periods=5, freq="B")
        s = pd.Series(np.random.randn(5), index=idx)
        from quant_research.utils import strip_timezone
        result = strip_timezone(s)
        assert result.index.tz is None
        pd.testing.assert_series_equal(result, s)

    def test_dataframe_tz_aware_index(self):
        idx = pd.date_range("2020-01-01", periods=5, freq="B", tz="UTC")
        df = pd.DataFrame({"A": np.random.randn(5), "B": np.random.randn(5)}, index=idx)
        from quant_research.utils import strip_timezone
        result = strip_timezone(df)
        assert result.index.tz is None

    def test_dataframe_tz_aware_column(self):
        idx = pd.date_range("2020-01-01", periods=5, freq="B")
        df = pd.DataFrame({
            "A": np.random.randn(5),
            "date_col": pd.date_range("2020-01-01", periods=5, freq="B", tz="Europe/London"),
        }, index=idx)
        from quant_research.utils import strip_timezone
        result = strip_timezone(df)
        assert result.index.tz is None
        assert not isinstance(result["date_col"].dtype, pd.DatetimeTZDtype)

    def test_datetimeindex_tz_aware(self):
        idx = pd.date_range("2020-01-01", periods=5, freq="B", tz="Asia/Tokyo")
        from quant_research.utils import strip_timezone
        result = strip_timezone(idx)
        assert result.tz is None

    def test_datetimeindex_tz_naive(self):
        idx = pd.date_range("2020-01-01", periods=5, freq="B")
        from quant_research.utils import strip_timezone
        result = strip_timezone(idx)
        assert result is idx  # same object returned

    def test_none_returns_none(self):
        from quant_research.utils import strip_timezone
        assert strip_timezone(None) is None
