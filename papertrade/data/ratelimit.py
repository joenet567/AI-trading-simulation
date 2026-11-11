"""Sliding-window rate limiter for the Alpaca free tier (200 historical calls per minute)."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Any


class RateLimiter:
    """Allow at most ``max_calls`` acquisitions in any ``period`` seconds; block otherwise."""

    def __init__(
        self,
        max_calls: int,
        period: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_calls < 1:
            raise ValueError("max_calls must be >= 1")
        self.max_calls = max_calls
        self.period = period
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()
        self.total_calls = 0

    def acquire(self) -> None:
        with self._lock:
            while True:
                now = self._clock()
                while self._calls and now - self._calls[0] >= self.period:
                    self._calls.popleft()
                if len(self._calls) < self.max_calls:
                    self._calls.append(now)
                    self.total_calls += 1
                    return
                # The small margin guarantees the oldest call has left the window after the
                # sleep; without it, float rounding can leave it a hair inside and spin.
                self._sleep(max(self.period - (now - self._calls[0]), 0.0) + 0.001)

    def wrap(self, func: Callable[..., Any]) -> Callable[..., Any]:
        def limited(*args: Any, **kwargs: Any) -> Any:
            self.acquire()
            return func(*args, **kwargs)

        return limited
