"""Database package for the storage layer.

Contains the four tables managed by Alembic (model_versions, analyses,
artifacts, audit_log) and the async engine/session. The legacy tables in
``backend/app/database.py`` and the synchronous session in
``backend/app/db_session.py`` are separate and untouched; move callers over
in a later task.
"""

from .base import Base
from .models import Analysis, Artifact, AuditLog, ModelVersion

__all__ = [
    "Analysis",
    "Artifact",
    "AuditLog",
    "Base",
    "ModelVersion",
    # Lazily exposed so importing the package does not require the async
    # driver to be installed.
    "SessionLocal",
    "async_engine",
    "check_db_health",
    "create_engine",
    "dispose_engine",
    "get_async_session",
]


def __getattr__(name):
    if name in {
        "SessionLocal",
        "async_engine",
        "check_db_health",
        "create_engine",
        "dispose_engine",
        "get_async_session",
    }:
        from . import session

        return getattr(session, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
