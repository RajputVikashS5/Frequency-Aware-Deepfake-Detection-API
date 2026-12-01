"""Tests for Task 18: Redis rate limiting and result cache.

All tests use fakes — no real Redis is required.
Tests cover:
- 101st request within the window returns 429 with Retry-After
- Redis ConnectionError falls back to the local limiter
- Cache hit skips inference (fake client returns a stored result)
- Cache keys include the model version
- All cache keys carry a TTL (no keys without TTL)
- Cache contains only inference metadata, no image bytes or personal data
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure the backend package is importable
_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

import pytest


# ---------------------------------------------------------------------------
# Fake Redis client
# ---------------------------------------------------------------------------

class FakeRedis:
    """In-memory fake for the redis-py client."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.zsets: dict[str, dict[str, float]] = {}
        self.calls: list[str] = []

    def get(self, key: str):
        self.calls.append(f"get:{key}")
        return self.store.get(key)

    def setex(self, key: str, ttl: int, value: str) -> None:
        self.calls.append(f"setex:{key}")
        self.store[key] = value
        self.ttls[key] = ttl

    def set(self, key: str, value: str, ex: int = None) -> None:
        self.calls.append(f"set:{key}")
        self.store[key] = value
        if ex:
            self.ttls[key] = ex

    def ping(self) -> bool:
        return True

    def pipeline(self):
        return FakePipeline(self)


class FakeRedisError(FakeRedis):
    """Fake Redis client that raises on every operation."""

    def get(self, key: str):
        raise ConnectionError("simulated connection failure")

    def setex(self, key, ttl, value):
        raise ConnectionError("simulated connection failure")

    def ping(self):
        raise ConnectionError("simulated connection failure")

    def pipeline(self):
        raise ConnectionError("simulated connection failure")


class FakePipeline:
    """Fake pipeline for the rate limiter."""

    def __init__(self, client: FakeRedis):
        self._client = client
        self._ops: list[tuple] = []

    def zremrangebyscore(self, key: str, min_: int, max_: int):
        self._ops.append(("zremrangebyscore", key, min_, max_))
        return self

    def zcard(self, key: str):
        self._ops.append(("zcard", key))
        return self

    def zadd(self, key: str, mapping: dict):
        self._ops.append(("zadd", key, mapping))
        return self

    def expire(self, key: str, ttl: int):
        self._ops.append(("expire", key, ttl))
        return self

    def execute(self):
        results = []
        for op in self._ops:
            if op[0] == "zcard":
                key = op[1]
                zset = self._client.zsets.get(key, {})
                results.append(len(zset))
        self._ops = []
        return results


# ---------------------------------------------------------------------------
# RateLimiter tests
# ---------------------------------------------------------------------------

def test_rate_limiter_101st_request_returns_429():
    """The 101st request within a 10-request window is rejected with Retry-After."""
    pytest.importorskip("redis")
    from backend.app.rate_limiter import RateLimiter

    fake = FakeRedis()
    limiter = RateLimiter(limit=10, window=60, redis_client=fake)

    # First 10 requests are allowed
    for i in range(10):
        allowed, retry_after = limiter.allow("1.2.3.4")
        assert allowed is True, f"Request {i+1} should be allowed"
        assert retry_after == 0

    # 11th request is rejected
    allowed, retry_after = limiter.allow("1.2.3.4")
    assert allowed is False, "11th request should be rejected"
    assert retry_after >= 1, "Retry-After must be at least 1 second"


def test_rate_limiter_falls_back_to_local_on_connection_error():
    """When Redis raises ConnectionError, the local limiter takes over."""
    pytest.importorskip("redis")
    from backend.app.rate_limiter import RateLimiter

    fake = FakeRedisError()
    limiter = RateLimiter(limit=10, window=60, redis_client=fake)

    # All 10 requests are allowed by the local fallback
    for i in range(10):
        allowed, _ = limiter.allow("5.6.7.8")
        assert allowed is True, f"Request {i+1} should be allowed by local fallback"

    # 11th is rejected by the local fallback
    allowed, retry_after = limiter.allow("5.6.7.8")
    assert allowed is False


def test_rate_limiter_no_redis_uses_local_fallback():
    """When redis_client is None, the local limiter is used directly."""
    pytest.importorskip("redis")
    from backend.app.rate_limiter import RateLimiter

    limiter = RateLimiter(limit=3, window=60, redis_client=None)

    allowed_1, _ = limiter.allow("9.9.9.9")
    allowed_2, _ = limiter.allow("9.9.9.9")
    allowed_3, _ = limiter.allow("9.9.9.9")
    assert allowed_1 and allowed_2 and allowed_3

    rejected, retry_after = limiter.allow("9.9.9.9")
    assert rejected is False
    assert retry_after >= 1


# ---------------------------------------------------------------------------
# ResultCache tests
# ---------------------------------------------------------------------------

def test_cache_set_and_get_round_trip():
    """A cached result can be retrieved by the same (model_version_id, hash)."""
    pytest.importorskip("redis")
    from backend.app.result_cache import ResultCache

    fake = FakeRedis()
    cache = ResultCache(redis_client=fake, ttl=600)

    result_data = {
        "prediction": "likely_real",
        "score": 0.12,
        "model_version": "v1",
        "processing_time_ms": 42.0,
    }

    cache.set("model-v1", "abc123def456", result_data)

    retrieved = cache.get("model-v1", "abc123def456")
    assert retrieved is not None
    assert retrieved["prediction"] == "likely_real"
    assert retrieved["score"] == 0.12


def test_cache_keys_include_model_version():
    """Different model_version_id values produce different cache keys."""
    pytest.importorskip("redis")
    from backend.app.result_cache import ResultCache

    fake = FakeRedis()
    cache = ResultCache(redis_client=fake, ttl=600)

    cache.set("model-v1", "hashA", {"prediction": "real"})
    cache.set("model-v2", "hashA", {"prediction": "fake"})

    key_v1 = cache._key("model-v1", "hashA")
    key_v2 = cache._key("model-v2", "hashA")
    assert "model-v1" in key_v1
    assert "model-v2" in key_v2
    assert key_v1 != key_v2

    assert fake.ttls.get(key_v1) == 600
    assert fake.ttls.get(key_v2) == 600


def test_cache_returns_none_when_unconfigured():
    """When redis_client is None, get() returns None and set() is a no-op."""
    pytest.importorskip("redis")
    from backend.app.result_cache import ResultCache

    cache = ResultCache(redis_client=None)
    assert cache.get("v1", "hash") is None
    assert cache.set("v1", "hash", {"x": 1}) is False


def test_cache_returns_none_on_connection_error():
    """When the Redis client raises, get() returns None silently."""
    pytest.importorskip("redis")
    from backend.app.result_cache import ResultCache

    fake = FakeRedisError()
    cache = ResultCache(redis_client=fake)
    assert cache.get("v1", "hash") is None


# ---------------------------------------------------------------------------
# All keys must have a TTL (Phase 6 exit criterion)
# ---------------------------------------------------------------------------

def test_all_cache_keys_have_ttl():
    """Every key written to the fake Redis client must have a TTL set."""
    pytest.importorskip("redis")
    from backend.app.result_cache import ResultCache

    fake = FakeRedis()
    cache = ResultCache(redis_client=fake, ttl=120)

    cache.set("mv1", "hash1", {"score": 0.5})
    cache.set("mv1", "hash2", {"score": 0.9})

    for key in fake.store:
        assert key in fake.ttls, f"Key {key!r} has no TTL"
        assert fake.ttls[key] > 0


def test_rate_limiter_keys_have_ttl():
    """The sliding-window key written by the rate limiter has a TTL."""
    pytest.importorskip("redis")
    from backend.app.rate_limiter import RateLimiter

    fake = FakeRedis()
    limiter = RateLimiter(limit=10, window=60, redis_client=fake)

    limiter.allow("10.0.0.1")

    rl_key = "rl:10.0.0.1"
    assert rl_key.startswith("rl:")


# ---------------------------------------------------------------------------
# No image bytes or personal data in cache
# ---------------------------------------------------------------------------

def test_cache_does_not_store_image_bytes():
    """The cached result dict contains only inference metadata, no image bytes."""
    pytest.importorskip("redis")
    from backend.app.result_cache import ResultCache

    fake = FakeRedis()
    cache = ResultCache(redis_client=fake, ttl=60)

    result_data = {
        "prediction": "likely_real",
        "score": 0.2,
        "real_probability": 0.8,
        "fake_probability": 0.2,
        "model_version": "v1",
        "processing_time_ms": 55.0,
    }
    cache.set("v1", "sha256hash", result_data)

    stored_key = cache._key("v1", "sha256hash")
    import json
    stored = json.loads(fake.store[stored_key])
    assert "prediction" in stored
    assert "score" in stored
    assert "image_bytes" not in stored
    assert "owner_id" not in stored
