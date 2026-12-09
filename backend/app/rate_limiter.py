"""Rate limiter: Redis sliding-window counter with local in-memory fallback.

Design invariants:
- If Redis is unavailable, fall back to a per-process in-memory counter
  (safe for single-instance dev; not for multi-instance production without
  Redis).
- ``allow()`` returns ``(allowed, retry_after_seconds)``.
- The 11th request within a 60-second window returns ``(False, N)`` where
  N is the number of seconds until the oldest request in the window expires.
- Key format in Redis: ``rl:{client_ip}`` (a sorted-set sliding window).
- All Redis keys carry a TTL (the window duration + 1s).
"""

from __future__ import annotations

import logging
import math
import threading
import time
import uuid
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

_SLIDING_WINDOW_SCRIPT = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local ttl_seconds = tonumber(ARGV[4])
local member = ARGV[5]

redis.call("ZREMRANGEBYSCORE", key, "-inf", now_ms - window_ms)
local count = redis.call("ZCARD", key)
if count >= limit then
    local oldest = redis.call("ZRANGE", key, 0, 0, "WITHSCORES")
    if #oldest == 0 then
        return {0, 1}
    end
    local retry_ms = tonumber(oldest[2]) + window_ms - now_ms
    local retry_after = math.max(1, math.ceil(retry_ms / 1000))
    redis.call("EXPIRE", key, ttl_seconds)
    return {0, retry_after}
end

redis.call("ZADD", key, now_ms, member)
redis.call("EXPIRE", key, ttl_seconds)
return {1, 0}
"""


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
        self._lock = threading.Lock()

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
                retry_after = math.ceil(self._window - (now - dq[0]))
                return False, max(retry_after, 1)
            dq.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear all in-memory buckets (used by tests and on config change)."""
        with self._lock:
            self._buckets.clear()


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
            key = self._redis_key(client_ip)
            now_ms = int(time.time() * 1000)
            window_ms = self._window * 1000
            response = self._redis.eval(
                _SLIDING_WINDOW_SCRIPT,
                1,
                key,
                now_ms,
                window_ms,
                self._limit,
                self._window + 1,
                f"{now_ms}:{uuid.uuid4().hex}",
            )
            return bool(int(response[0])), int(response[1])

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

    def reset(self) -> None:
        """Clear the local fallback counters.

        Redis state is namespaced and TTL-scoped, so only the in-memory
        fallback needs explicit clearing. Used by tests to guarantee a clean
        rate-limit window per test.
        """
        self._local.reset()
