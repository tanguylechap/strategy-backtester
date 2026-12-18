"""Shared walk‑forward index generator and validation utilities."""
import logging

logger = logging.getLogger(__name__)


def walk_forward_split(dates,
                       train_window: int,
                       test_window: int,
                       purge_window: int = 10,
                       embargo_window: int = 5):
    """
    Generator that yields (train_dates, test_dates) for each walk‑forward window.

    Parameters
    ----------
    dates : pd.DatetimeIndex
        Sorted unique dates of the dataset.
    train_window : int
        Number of dates in the training set.
    test_window : int
        Number of dates in the test set.
    purge_window : int
        Number of dates dropped at the end of the training period (to avoid leakage).
        May exceed ``test_window`` (e.g. 21-day forward-return labels need a purge
        larger than a 21-day test step).
    embargo_window : int
        Number of dates skipped between training end and test start.

    Raises
    ------
    ValueError
        If the purge window would leave fewer than two training rows, if the
        embargo would leave an empty test set, or if there are insufficient
        dates for a single window.

    Yields
    ------
    train_dates : pd.DatetimeIndex
        The training dates for the current window.
    test_dates : pd.DatetimeIndex
        The test dates for the current window.
    """

    # Purge drops rows from the END of the training slice, so the only hard
    # invariant is that at least two training rows survive it. Silent clamping
    # of purge was removed because it re-introduced leakage: for 21-day
    # forward-return labels a purge of 26 was silently shrunk to 7 (< fwd),
    # leaving training labels overlapping the test window.
    if purge_window > train_window - 2:
        raise ValueError(
            f"purge_window ({purge_window}) must leave at least 2 training rows "
            f"(train_window={train_window}). Increase train_window or reduce "
            f"purge_window.")

    if test_window <= 0:
        raise ValueError("test_window must be positive")
    if train_window <= 0:
        raise ValueError("train_window must be positive")
    if purge_window < 0:
        raise ValueError("purge_window must be non-negative")
    if embargo_window < 0:
        raise ValueError("embargo_window must be non-negative")
    if embargo_window >= test_window:
        raise ValueError(
            f"embargo_window ({embargo_window}) must be < test_window "
            f"({test_window}) so the test set is non-empty. Increase test_window "
            f"or reduce embargo_window.")

    if len(dates) < train_window + test_window:
        raise ValueError(f"Insufficient data: need {train_window + test_window} days, have {len(dates)}")

    start = 0
    n_dates = len(dates)
    while start + train_window + test_window <= n_dates:
        train_end = start + train_window
        embargo_end = min(train_end + embargo_window, n_dates)
        # Keep the requested test length; only the final window may be
        # truncated by the end of the dataset.
        test_end = min(embargo_end + test_window, n_dates)

        train_dates = dates[start:train_end - purge_window]
        test_dates = dates[embargo_end:test_end]

        if len(train_dates) >= 2 and len(test_dates) > 0:
            yield train_dates, test_dates
        else:
            logger.warning("Skipping invalid window: train=%d, test=%d",
                          len(train_dates), len(test_dates))

        start += test_window