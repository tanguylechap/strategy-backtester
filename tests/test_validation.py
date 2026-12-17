"""Tests for walk-forward validation and CPCV."""
import numpy as np
import pandas as pd
import pytest
from quant_research.utils.validation import walk_forward_split
from quant_research.validation.cpcv import CPCVValidator


class TestWalkForwardSplit:
    def test_basic_walk_forward(self):
        dates = pd.date_range("2020-01-01", periods=200, freq="B")
        windows = list(walk_forward_split(dates, train_window=60, test_window=20))
        assert len(windows) > 0
        for train, test in windows:
            assert len(train) >= 2
            assert len(test) > 0
            assert train[-1] < test[0]

    def test_purge_greater_than_test_window_supported(self):
        # 21-day forward-return labels need purge > test_window (e.g. 26 vs 21).
        # This was previously silently clamped to test_window // 3, re-introducing
        # label leakage. It must now produce honest, fully purged windows.
        dates = pd.date_range("2020-01-01", periods=200, freq="B")
        windows = list(walk_forward_split(
            dates, train_window=100, test_window=21,
            purge_window=26, embargo_window=5
        ))
        assert len(windows) > 0
        for train, test in windows:
            assert len(train) >= 2
            assert len(test) > 0
            # Gap between last training date and first test date must cover
            # purge + embargo.
            gap = (test[0] - train[-1]).days
            assert gap >= 26 + 5

    def test_purge_exceeding_train_raises(self):
        dates = pd.date_range("2020-01-01", periods=200, freq="B")
        with pytest.raises(ValueError, match="purge_window"):
            list(walk_forward_split(
                dates, train_window=60, test_window=20, purge_window=60))

    def test_embargo_exceeding_test_raises(self):
        dates = pd.date_range("2020-01-01", periods=200, freq="B")
        with pytest.raises(ValueError, match="embargo_window"):
            list(walk_forward_split(
                dates, train_window=60, test_window=20, embargo_window=20))

    def test_insufficient_data(self):
        dates = pd.date_range("2020-01-01", periods=50, freq="B")
        with pytest.raises(ValueError, match="Insufficient data"):
            list(walk_forward_split(dates, train_window=60, test_window=20))

    def test_single_window(self):
        dates = pd.date_range("2020-01-01", periods=100, freq="B")
        windows = list(walk_forward_split(dates, train_window=60, test_window=40))
        assert len(windows) == 1


class TestCPCV:
    def test_generate_paths(self):
        dates = pd.date_range("2020-01-01", periods=252, freq="B")
        cv = CPCVValidator({
            "n_splits": 6,
            "n_folds": 3,
            "purge_days": 5,
            "embargo_days": 3,
            "min_train_days": 60,
            "min_test_days": 10,
        })
        paths = cv.generate_paths(dates)
        assert len(paths) > 0
        for train, test in paths:
            assert len(train) >= 60
            assert len(test) >= 10

    def test_insufficient_data(self):
        dates = pd.date_range("2020-01-01", periods=30, freq="B")
        cv = CPCVValidator({"n_splits": 6, "n_folds": 3})
        paths = cv.generate_paths(dates)
        assert len(paths) == 0  # Not enough data for any valid path

    def test_default_params(self):
        dates = pd.date_range("2020-01-01", periods=1008, freq="B")
        cv = CPCVValidator({})
        paths = cv.generate_paths(dates)
        assert len(paths) > 0
