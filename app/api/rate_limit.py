"""In-memory sliding-window rate limiter.

Enough for the single-process public demo: limits reset on restart, which is acceptable for
protecting a free-tier LLM quota. A multi-instance deployment would move this to Redis.
"""

import time
from collections import deque
from collections.abc import Callable


class SlidingWindowLimiter:
    def __init__(
        self, limit: int, window_s: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit = limit
        self.window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def _window(self, key: str) -> deque[float]:
        now = self._clock()
        hits = self._hits.setdefault(key, deque())
        while hits and hits[0] <= now - self.window_s:
            hits.popleft()
        return hits

    def allowed(self, key: str) -> bool:
        return len(self._window(key)) < self.limit

    def record(self, key: str) -> None:
        self._window(key).append(self._clock())
        if len(self._hits) > 10_000:  # forget idle keys so memory stays bounded
            self._hits = {k: v for k, v in self._hits.items() if self._window(k)}

    def retry_after_s(self, key: str) -> int:
        hits = self._window(key)
        if len(hits) < self.limit:
            return 0
        return max(1, round(hits[0] + self.window_s - self._clock()))
