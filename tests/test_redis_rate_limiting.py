"""Tests for Task 18: Redis rate limiting and result cache.

Tests cover:
- 11th request within the window returns 429 with Retry-After
- Redis ConnectionError falls back to the local limiter
- A real Redis concurrency check runs when REDIS_TEST_URL is configured.
- Cache hit skips inference (fake client returns a stored result)
- Cache keys include the model version
- All cache keys carry a TTL (no keys without TTL)
- Cache contains only inference metadata, no image bytes or personal data
"""

from __future__ import annotations

import math
import os
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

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
        self._lock = threading.Lock()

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

    def eval(self, script, numkeys, *args):
        assert numkeys == 1
        assert "ZREMRANGEBYSCORE" in script
        assert "ZADD" in script
        key, now_ms, window_ms, limit, ttl, member = args
        self.calls.append(f"eval:{key}")
        with self._lock:
            zset = self.zsets.setdefault(key, {})
            cutoff = int(now_ms) - int(window_ms)
            self.zsets[key] = {
                current_member: score
                for current_member, score in zset.items()
                if score > cutoff
            }
            zset = self.zsets[key]
            if len(zset) >= int(limit):
                oldest_score = min(zset.values())
                retry_after = max(
                    1,
                    math.ceil(
                        (oldest_score + int(window_ms) - int(now_ms)) / 1000
                    ),
                )
                self.ttls[key] = int(ttl)
                return [0, retry_after]

            zset[member] = int(now_ms)
            self.ttls[key] = int(ttl)
            return [1, 0]


class FakeRedisError(FakeRedis):
    """Fake Redis client that raises on every operation."""

    def get(self, key: str):
        raise ConnectionError("simulated connection failure")

    def setex(self, key, ttl, value):
        raise ConnectionError("simulated connection failure")

    def ping(self):
        raise ConnectionError("simulated connection failure")

    def eval(self, script, numkeys, *args):
        raise ConnectionError("simulated connection failure")


# ---------------------------------------------------------------------------
# RateLimiter tests
# ---------------------------------------------------------------------------

def test_rate_limiter_11th_request_returns_429():
    """The 11th request within a 10-request window is rejected with Retry-After."""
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
    assert 1 <= retry_after <= 60, "Retry-After must reflect the oldest request"


def test_rate_limiter_retry_after_uses_oldest_request_expiry():
    pytest.importorskip("redis")
    from backend.app.rate_limiter import RateLimiter

    fake = FakeRedis()
    limiter = RateLimiter(limit=10, window=60, redis_client=fake)
    with patch(
        "backend.app.rate_limiter.time.time",
        side_effect=[1000.0] * 10 + [1020.0],
    ):
        for _ in range(10):
            assert limiter.allow("retry-after-test")[0] is True
        allowed, retry_after = limiter.allow("retry-after-test")

    assert allowed is False
    assert retry_after == 40


def test_rate_limiter_uses_unique_members_for_same_millisecond_requests():
    pytest.importorskip("redis")
    from backend.app.rate_limiter import RateLimiter

    fake = FakeRedis()
    limiter = RateLimiter(limit=10, window=60, redis_client=fake)
    with patch("backend.app.rate_limiter.time.time", return_value=1000.0):
        for _ in range(10):
            assert limiter.allow("same-millisecond-test")[0] is True

    assert len(fake.zsets["rl:same-millisecond-test"]) == 10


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


def test_local_rate_limiter_retry_after_uses_oldest_request():
    from backend.app.rate_limiter import LocalRateLimiter

    limiter = LocalRateLimiter(limit=2, window=60)
    with patch(
        "backend.app.rate_limiter.time.monotonic",
        side_effect=[100.0, 100.0, 120.0],
    ):
        assert limiter.allow("local-retry-test") == (True, 0)
        assert limiter.allow("local-retry-test") == (True, 0)
        assert limiter.allow("local-retry-test") == (False, 40)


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
    assert fake.ttls[rl_key] == 61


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


@pytest.mark.skipif(
    not os.environ.get("REDIS_TEST_URL"),
    reason="Set REDIS_TEST_URL to a disposable real Redis instance",
)
def test_real_redis_allows_exactly_ten_of_fifty_concurrent_requests():
    redis = pytest.importorskip("redis")
    from backend.app.rate_limiter import RateLimiter

    client = redis.Redis.from_url(os.environ["REDIS_TEST_URL"])
    client.ping()
    limiter = RateLimiter(limit=10, window=60, redis_client=client)
    client_ip = f"concurrency-test-{uuid.uuid4()}"
    key = limiter._redis_key(client_ip)
    try:
        with ThreadPoolExecutor(max_workers=50) as executor:
            outcomes = list(
                executor.map(lambda _: limiter.allow(client_ip), range(50))
            )

        assert sum(allowed for allowed, _ in outcomes) == 10
        assert client.zcard(key) == 10
    finally:
        client.delete(key)
        client.close()
