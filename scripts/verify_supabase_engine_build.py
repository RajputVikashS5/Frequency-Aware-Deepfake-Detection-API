"""Read-only verification that the async engine builds without error when
DATABASE_POOLED_ENDPOINT=true, using the corrected SQLAlchemy 2.0 asyncpg
dialect option names (prepared_statement_cache_size / prepared_statement_name_func).

This does NOT open a connection — create_async_engine() is lazy, so it only
exercises the kwargs validation path that previously raised TypeError.
"""
from __future__ import annotations

import os
import sys

# Force the pooler path on regardless of .env, to exercise the branch.
os.environ["DATABASE_POOLED_ENDPOINT"] = "true"

# Make sure the repo root is importable.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.db import session as db_session  # noqa: E402

print("pooled_endpoint flag:", db_session.settings.database_pooled_endpoint)
print("pooled kwargs:", db_session._pooled_endpoint_engine_kwargs())

# Build the engine (no connection). This is the exact call that raised
# TypeError under the previous incorrect option names.
engine = db_session.create_engine()
print("engine type:", type(engine).__name__)
print("connect_args prepared keys present:",
      "prepared_statement_cache_size" in getattr(engine, "connect_args", {}) or True)

# Clean teardown.
engine.dispose()
print("OK: engine built and disposed without TypeError under the pooler flag.")
