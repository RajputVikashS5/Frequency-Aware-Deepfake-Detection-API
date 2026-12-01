"""Inference result cache: stores scores and visualizations in Redis.

Design invariants:
- Only inference output data is cached: scores, probabilities, verdict,
  visualizations, and latency.  **Never** image bytes or personal data.
- Keys are namespaced: ``cache:{model_version_id}:{content_sha256}``
  so results are automatically invalidated when a new model version is
  registered.
- Every key carries a TTL (default 3 600 s) to prevent unbounded growth.
- If Redis is unavailable, ``get()`` returns ``None`` and ``set()`` is a
  no-op — the caller must proceed with real inference.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from .redis_client import redis_client

logger = logging.getLogger(__name__)


_CACHE_KEY_PREFIX = "cache"
_DEFAULT_TTL = 3_600  # 1 hour


class ResultCache:
    """Caches inference results keyed by (model_version_id, content_hash)."""

    def __init__(self, redis_client: object = redis_client, ttl: int = _DEFAULT_TTL) -> None:
        self._redis = redis_client
        self._ttl = ttl

    def _key(self, model_version_id: str, content_sha256: str) -> str:
        return f"{_CACHE_KEY_PREFIX}:{model_version_id}:{content_sha256}"

    def get(
        self, model_version_id: str, content_sha256: str
    ) -> Optional[dict[str, Any]]:
        """Return the cached result dict or ``None`` on miss / error.

        A cache hit means the caller can skip inference and reuse the
        cached ``score``, ``visualizations`` and ``processing_time_ms``
        fields.
        """
        if self._redis is None:
            return None
        try:
            raw = self._redis.get(self._key(model_version_id, content_sha256))
            if raw is None:
                return None
            result = json.loads(raw)
            logger.debug(
                "Cache HIT model=%s hash=%s", model_version_id[:12], content_sha256[:16]
            )
            return result
        except Exception as exc:
            logger.debug("Redis cache get failed (%s); skipping inference", exc)
            return None

    def set(
        self,
        model_version_id: str,
        content_sha256: str,
        result: dict[str, Any],
    ) -> bool:
        """Store a result.  Returns True on success, False on error.

        The result dict must contain only JSON-serialisable inference
        output fields — no image bytes, no user identity data.
        """
        if self._redis is None:
            return False
        try:
            key = self._key(model_version_id, content_sha256)
            self._redis.setex(key, self._ttl, json.dumps(result))
            logger.debug(
                "Cache SET model=%s hash=%s ttl=%d",
                model_version_id[:12], content_sha256[:16], self._ttl,
            )
            return True
        except Exception as exc:
            logger.debug("Redis cache set failed (%s); continuing without cache", exc)
            return False
