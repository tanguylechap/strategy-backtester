"""Small sliding-window rate limiter for Alpaca API calls."""
from __future__ import annotations

import time
from collections import deque
from typing import Callable


class SlidingWindowRateLimiter:
    """Allow at most ``max_calls`` calls in any rolling ``period_seconds`` window."""

    def __init__(
        self,
        max_calls: int = 180,
        period_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if max_calls < 1:
            raise ValueError("max_calls must be >= 1")
        self.max_calls = int(max_calls)
        self.period_seconds = float(period_seconds)
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()

    def wait(self) -> None:
        """Block until the next call is allowed, then record the call."""
        while True:
            now = self._clock()
            while self._calls and now - self._calls[0] >= self.period_seconds:
                self._calls.popleft()
            if len(self._calls) < self.max_calls:
                self._calls.append(now)
                return
            delay = self.period_seconds - (now - self._calls[0])
            self._sleep(max(delay, 0.001))
