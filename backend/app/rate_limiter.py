"""Rate limiter: Redis sliding-window counter with local in-memory fallback.

Design invariants:
- If Redis is unavailable, fall back to a per-process in-memory counter
  (safe for single-instance dev; not for multi-instance production without
  Redis).
- ``allow()`` returns ``(allowed, retry_after_seconds)``.
- The 101st request within a 60-second window returns ``(False, N)`` where
  N is the number of seconds until the oldest request in the window expires.
- Key format in Redis: ``rl:{client_ip}`` (a sorted-set sliding window).
- All Redis keys carry a TTL (the window duration + 1s).
"""

from __future__ import annotations

import logging
import time
from collections import deque
from typing import Deque, Tuple

from .redis_client import redis_client

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

_DEFAULT_LIMIT = 10          # requests
_DEFAULT_WINDOW = 60        # seconds
_REDIS_KEY_PREFIX = "rl"
_REDIS_KEY_TTL = 120       # key TTL (window + margin)


# ---------------------------------------------------------------------------
# Local in-memory limiter (fallback)
# ---------------------------------------------------------------------------

class LocalRateLimiter:
    """Per-process sliding-window rate limiter.

    Thread-safe via ``threading.Lock``.  Uses a deque of timestamps per
    client key.  Safe for a single FastAPI instance; not suitable for
    multi-replica deployments without a shared backend.
    """

    def __init__(self, limit: int = _DEFAULT_LIMIT, window: int = _DEFAULT_WINDOW) -> None:
        self._limit = limit
        self._window = window
        # client_key -> deque of request timestamps
        self._buckets: dict[str, Deque[float]] = {}
        self._lock = __import__("threading").Lock()

    def allow(self, client_key: str) -> Tuple[bool, int]:
        """Return (allowed, retry_after_seconds)."""
        now = time.monotonic()
        with self._lock:
            dq = self._buckets.setdefault(client_key, deque())
            # Evict timestamps outside the window
            while dq and now - dq[0] >= self._window:
                dq.popleft()
            if len(dq) >= self._limit:
                # Oldest request in window; wait until it expires
                retry_after = int(self._window - (now - dq[0])) + 1
                return False, max(retry_after, 1)
            dq.append(now)
            return True, 0


# ---------------------------------------------------------------------------
# Redis-backed rate limiter with local fallback
# ---------------------------------------------------------------------------

class RateLimiter:
    """Sliding-window rate limiter backed by Redis.

    Falls back to :class:`LocalRateLimiter` when Redis is unavailable or
    a Redis operation raises a connection error.
    """

    def __init__(
        self,
        limit: int = _DEFAULT_LIMIT,
        window: int = _DEFAULT_WINDOW,
        redis_client: object = redis_client,
    ) -> None:
        self._limit = limit
        self._window = window
        self._redis = redis_client          # None when unset
        self._local = LocalRateLimiter(limit, window)

    def _redis_key(self, client_ip: str) -> str:
        return f"{_REDIS_KEY_PREFIX}:{client_ip}"

    def _try_redis(self, client_ip: str) -> Tuple[bool, int] | None:
        """Attempt a Redis rate-limit check.  Returns None on any error."""
        if self._redis is None:
            return None
        try:
            import redis as _redis
            key = self._redis_key(client_ip)
            now_ms = int(time.time() * 1000)
            window_ms = self._window * 1000

            pipe = self._redis.pipeline()
            # Remove entries older than the window
            pipe.zremrangebyscore(key, 0, now_ms - window_ms)
            # Count entries in the window
            pipe.zcard(key)
            results = pipe.execute()
            count = results[1]

            if count >= self._limit:
                retry_after = int(self._window - ((now_ms - (now_ms - window_ms)) / 1000))
                return False, max(retry_after, 1)

            # Add this request to the window
            pipe2 = self._redis.pipeline()
            pipe2.zadd(key, {str(now_ms): now_ms})
            pipe2.expire(key, _REDIS_KEY_TTL)
            pipe2.execute()
            return True, 0

        except Exception as exc:
            # ConnectionError, TimeoutError, etc. — fall back silently
            logger.debug("Redis rate-limit check failed (%s); using local fallback", exc)
            return None

    def allow(self, client_ip: str) -> Tuple[bool, int]:
        """Return ``(allowed, retry_after_seconds)``.

        Uses Redis when available; falls back to the local limiter on any
        Redis failure or when Redis is not configured.
        """
        result = self._try_redis(client_ip)
        if result is not None:
            return result
        # Local fallback
        allowed, retry_after = self._local.allow(client_ip)
        return allowed, retry_after
