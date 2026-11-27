"""Redis caching layer for prediction results and rate limiting."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any, Optional

import redis
from redis.connection import ConnectionPool

from .config import settings

logger = logging.getLogger(__name__)


class RedisCache:
    """Redis cache manager for prediction caching and rate limiting."""

    def __init__(self) -> None:
        self.redis_url = getattr(settings, "redis_url", "redis://localhost:6379/0")
        self.cache_ttl = getattr(settings, "redis_cache_ttl", 3600)  # 1 hour default
        self.max_connections = getattr(settings, "redis_max_connections", 50)
        self._pool: ConnectionPool | None = None
        self._client: redis.Redis | None = None
        self._enabled = True

    def _get_client(self) -> redis.Redis:
        """Get or create Redis client with connection pooling."""
        if self._client is None:
            try:
                self._pool = ConnectionPool.from_url(
                    self.redis_url,
                    max_connections=self.max_connections,
                    decode_responses=False,
                )
                self._client = redis.Redis(connection_pool=self._pool)
                # Test connection
                self._client.ping()
                logger.info(f"Redis client initialized: {self.redis_url}")
            except (redis.ConnectionError, redis.RedisError) as exc:
                logger.warning(f"Redis connection failed: {exc}. Running without cache.")
                self._enabled = False
                raise
        return self._client

    @property
    def enabled(self) -> bool:
        """Check if Redis is enabled and available."""
        if not self._enabled:
            return False
        try:
            self._get_client()
            return True
        except (redis.ConnectionError, redis.RedisError):
            return False

    def _make_key(self, prefix: str, identifier: str) -> str:
        """Create cache key with namespace."""
        return f"deepfake:{prefix}:{identifier}"

    def get_prediction_by_hash(self, sha256_hash: str) -> Optional[dict[str, Any]]:
        """
        Retrieve cached prediction by image hash.

        Args:
            sha256_hash: SHA256 hash of the image

        Returns:
            Cached prediction data or None if not found
        """
        if not self.enabled:
            return None

        try:
            client = self._get_client()
            key = self._make_key("prediction", sha256_hash)
            cached = client.get(key)

            if cached:
                logger.debug(f"Cache HIT: {sha256_hash[:16]}...")
                return json.loads(cached)
            else:
                logger.debug(f"Cache MISS: {sha256_hash[:16]}...")
                return None
        except (redis.RedisError, json.JSONDecodeError) as exc:
            logger.error(f"Redis get error: {exc}")
            return None

    def cache_prediction(
        self, sha256_hash: str, prediction_data: dict[str, Any], ttl: Optional[int] = None
    ) -> bool:
        """
        Cache prediction result by image hash.

        Args:
            sha256_hash: SHA256 hash of the image
            prediction_data: Prediction result to cache
            ttl: Time-to-live in seconds (default: self.cache_ttl)

        Returns:
            True if successfully cached, False otherwise
        """
        if not self.enabled:
            return False

        try:
            client = self._get_client()
            key = self._make_key("prediction", sha256_hash)
            value = json.dumps(prediction_data)
            ttl = ttl or self.cache_ttl

            client.setex(key, ttl, value)
            logger.debug(f"Cached prediction: {sha256_hash[:16]}... (TTL: {ttl}s)")
            return True
        except (redis.RedisError, TypeError) as exc:
            logger.error(f"Redis set error: {exc}")
            return False

    def invalidate_prediction(self, sha256_hash: str) -> bool:
        """
        Invalidate cached prediction.

        Args:
            sha256_hash: SHA256 hash of the image

        Returns:
            True if successfully invalidated, False otherwise
        """
        if not self.enabled:
            return False

        try:
            client = self._get_client()
            key = self._make_key("prediction", sha256_hash)
            deleted = client.delete(key)
            logger.debug(f"Invalidated prediction: {sha256_hash[:16]}...")
            return bool(deleted)
        except redis.RedisError as exc:
            logger.error(f"Redis delete error: {exc}")
            return False

    def increment_metric(self, metric_name: str, amount: int = 1) -> Optional[int]:
        """
        Increment a metric counter.

        Args:
            metric_name: Name of the metric
            amount: Amount to increment by

        Returns:
            New value after increment or None on error
        """
        if not self.enabled:
            return None

        try:
            client = self._get_client()
            key = self._make_key("metric", metric_name)
            new_value = client.incrby(key, amount)
            return int(new_value)
        except redis.RedisError as exc:
            logger.error(f"Redis increment error: {exc}")
            return None

    def get_metric(self, metric_name: str) -> Optional[int]:
        """
        Get current value of a metric counter.

        Args:
            metric_name: Name of the metric

        Returns:
            Current metric value or None if not found
        """
        if not self.enabled:
            return None

        try:
            client = self._get_client()
            key = self._make_key("metric", metric_name)
            value = client.get(key)
            return int(value) if value else 0
        except (redis.RedisError, ValueError) as exc:
            logger.error(f"Redis get metric error: {exc}")
            return None

    def get_cache_stats(self) -> dict[str, Any]:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache stats
        """
        if not self.enabled:
            return {
                "enabled": False,
                "status": "unavailable",
            }

        try:
            client = self._get_client()
            info = client.info("stats")

            total_commands = info.get("total_commands_processed", 0)
            keyspace_hits = info.get("keyspace_hits", 0)
            keyspace_misses = info.get("keyspace_misses", 0)

            total_requests = keyspace_hits + keyspace_misses
            hit_rate = (keyspace_hits / total_requests * 100) if total_requests > 0 else 0.0

            return {
                "enabled": True,
                "status": "connected",
                "total_commands": total_commands,
                "keyspace_hits": keyspace_hits,
                "keyspace_misses": keyspace_misses,
                "hit_rate_percent": round(hit_rate, 2),
                "memory_used_mb": round(info.get("used_memory", 0) / 1024 / 1024, 2),
            }
        except redis.RedisError as exc:
            logger.error(f"Redis stats error: {exc}")
            return {
                "enabled": True,
                "status": "error",
                "error": str(exc),
            }

    def check_health(self) -> dict[str, bool | str]:
        """
        Check Redis connection health.

        Returns:
            Dictionary with health status
        """
        try:
            client = self._get_client()
            client.ping()
            return {
                "healthy": True,
                "status": "connected",
                "redis_url": self.redis_url.split("@")[-1],  # Hide credentials
            }
        except redis.RedisError as exc:
            return {
                "healthy": False,
                "status": "disconnected",
                "error": str(exc),
            }

    def close(self) -> None:
        """Close Redis connection pool."""
        if self._client is not None:
            self._client.close()
            logger.info("Redis connection closed")
        if self._pool is not None:
            self._pool.disconnect()
            self._pool = None
            self._client = None


# Global Redis cache instance
redis_cache = RedisCache()
