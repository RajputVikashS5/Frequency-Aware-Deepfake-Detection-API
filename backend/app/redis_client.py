"""Shared Redis client with bounded connections and short timeouts.

Design invariants:
- If ``REDIS_URL`` is unset, ``redis_client`` is ``None``.
- All operations use a 0.2-second timeout so a slow or unreachable Redis
  never blocks the API event loop.
- Every key written to Redis carries a TTL (enforced at the key-helper level).
- No image bytes or personal data is ever stored in Redis — only counters
  and cached inference scores keyed by model_version_id and content hash.

The ``redis`` package is imported lazily so this module can be imported
even when Redis is not installed.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from .config import settings

logger = logging.getLogger(__name__)

# Short timeouts so Redis never blocks the API.
_CONNECT_TIMEOUT = 0.2
_READ_TIMEOUT = 0.2
_SOCKET_TIMEOUT = 0.2


def _build_client(redis_url: str):
    """Build a lazy Redis client from the URL."""
    # Lazy import so this module works without the redis package
    import redis

    try:
        client = redis.Redis.from_url(
            redis_url,
            socket_connect_timeout=_CONNECT_TIMEOUT,
            socket_timeout=_READ_TIMEOUT,
            socket_keepalive=True,
            decode_responses=True,
            max_connections=settings.redis_max_connections,
        )
        return client
    except Exception as exc:
        logger.warning("Redis client initialization failed (%s)", type(exc).__name__)
        return None


def create_redis_client(url: Optional[str] = None):
    """Return a Redis client for the given URL, or None.

    ``url`` defaults to ``settings.redis_url``.  Returns ``None`` when the
    URL is empty or the connection cannot be established.
    """
    if url is None:
        url = getattr(settings, "redis_url", "")
    if not url:
        return None
    return _build_client(url)


# Process-wide client (None when Redis is not configured)
redis_client: Any = create_redis_client()


def close_redis_client() -> None:
    """Close the shared Redis client and its connection pool."""
    if redis_client is not None:
        redis_client.close()
