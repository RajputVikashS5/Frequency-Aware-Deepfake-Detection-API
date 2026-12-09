"""Shared pytest fixtures for the SpectraGuard test suite.

The application builds process-wide rate limiters (a slowapi ``Limiter`` and
a Redis-backed ``RateLimiter`` with an in-memory fallback) that are keyed by
client IP. ``fastapi.testclient.TestClient`` sends every request from
``127.0.0.1``, so without a reset the ~10/min limit leaks between tests and
later requests return ``429`` instead of the status code the test is
actually asserting. This autouse fixture restores a clean window before each
test so that limits under test behave deterministically.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture(autouse=True)
def _reset_rate_limiters():
    """Reset both the slowapi limiter and the custom RateLimiter fallback."""
    try:
        main = importlib.import_module("backend.app.main")
    except Exception:
        yield
        return

    slowapi = getattr(main, "limiter", None)
    storage = getattr(slowapi, "_storage", None) if slowapi is not None else None
    if storage is not None and hasattr(storage, "reset"):
        storage.reset()

    custom = getattr(main, "rate_limiter", None)
    if custom is not None and hasattr(custom, "reset"):
        custom.reset()

    yield
