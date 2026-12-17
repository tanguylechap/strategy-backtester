"""Rebalancing logic for multi-strategy portfolios."""
import logging
from typing import Dict, Optional
from dataclasses import dataclass
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class RebalanceSignal:
    """Signal indicating whether rebalancing is needed."""
    should_rebalance: bool
    reason: str
    current_weights: Dict[str, float]
    target_weights: Dict[str, float]
    deviations: Dict[str, float]


class Rebalancer:
    """Portfolio rebalancing logic.

    Parameters
    ----------
    threshold : float
        Maximum allowed deviation from target weights before rebalancing.
    calendar_freq : str
        Calendar-based rebalancing frequency ('daily', 'weekly', 'monthly').
    min_days_between : int
        Minimum days between rebalances.
    """

    def __init__(self, threshold: float = 0.05, calendar_freq: str = 'monthly',
                 min_days_between: int = 5):
        self.threshold = threshold
        self.calendar_freq = calendar_freq
        self.min_days_between = min_days_between
        self._last_rebalance_date: Optional[datetime] = None

    def should_rebalance(self, current_weights: Dict[str, float],
                         target_weights: Dict[str, float],
                         current_date: Optional[datetime] = None) -> RebalanceSignal:
        """Check if rebalancing is needed.

        Parameters
        ----------
        current_weights : dict
            Current portfolio weights.
        target_weights : dict
            Target portfolio weights.
        current_date : datetime, optional
            Current date for calendar-based checks.

        Returns
        -------
        RebalanceSignal
        """
        all_names = set(list(current_weights.keys()) + list(target_weights.keys()))
        deviations = {}
        max_deviation = 0.0

        for name in all_names:
            current = current_weights.get(name, 0.0)
            target = target_weights.get(name, 0.0)
            deviation = abs(current - target)
            deviations[name] = deviation
            max_deviation = max(max_deviation, deviation)

        if current_date is not None and self._last_rebalance_date is not None:
            days_since = (current_date - self._last_rebalance_date).days
            if days_since < self.min_days_between:
                return RebalanceSignal(
                    should_rebalance=False,
                    reason=f"Only {days_since} days since last rebalance (min: {self.min_days_between})",
                    current_weights=current_weights,
                    target_weights=target_weights,
                    deviations=deviations
                )

        if max_deviation > self.threshold:
            return RebalanceSignal(
                should_rebalance=True,
                reason=f"Max deviation {max_deviation:.4f} exceeds threshold {self.threshold}",
                current_weights=current_weights,
                target_weights=target_weights,
                deviations=deviations
            )

        if current_date is not None:
            if self._should_rebalance_calendar(current_date):
                return RebalanceSignal(
                    should_rebalance=True,
                    reason=f"Calendar rebalance triggered ({self.calendar_freq})",
                    current_weights=current_weights,
                    target_weights=target_weights,
                    deviations=deviations
                )

        return RebalanceSignal(
            should_rebalance=False,
            reason="No rebalancing needed",
            current_weights=current_weights,
            target_weights=target_weights,
            deviations=deviations
        )

    def _should_rebalance_calendar(self, current_date: datetime) -> bool:
        """Check if calendar-based rebalancing should occur."""
        if self._last_rebalance_date is None:
            return True

        days_since = (current_date - self._last_rebalance_date).days

        if self.calendar_freq == 'daily':
            return days_since >= 1
        elif self.calendar_freq == 'weekly':
            return days_since >= 7
        elif self.calendar_freq == 'monthly':
            return days_since >= 30
        elif self.calendar_freq == 'quarterly':
            return days_since >= 90
        else:
            return False

    def record_rebalance(self, date: datetime) -> None:
        """Record that a rebalance occurred."""
        self._last_rebalance_date = date
