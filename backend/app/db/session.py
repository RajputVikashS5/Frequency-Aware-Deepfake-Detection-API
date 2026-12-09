"""Async SQLAlchemy engine and session factory for the storage layer.

The engine is configured from ``backend.app.settings`` and carries the
required pool and timeout settings from the start:

- ``pool_pre_ping`` (from settings, default True)
- ``pool_recycle`` (from settings, default 1800)
- ``pool_timeout=10``
- ``connect_args timeout=5`` (connection establishment timeout)
- ``connect_args command_timeout=10`` (statement execution timeout)
- ``connect_args["ssl"]`` — an ``ssl.SSLContext`` built from the TLS settings
  (verify-full or dev-only disable).  ``disable`` is only used when
  ``APP_ENV`` is ``dev``.

If ``database_pooled_endpoint`` is true the engine is created with the asyncpg
transaction-mode options (``prepared_statement_name`` and
``statement_cache_size``). Those options are only applied when both
SQLAlchemy and asyncpg are installed; if either is missing the engine raises
``PooledEndpointError`` (D5).

Keep ``pool_pre_ping``, ``pool_recycle``, ``pool_timeout`` and the connect
and command timeouts.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from typing import Optional

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from ..settings import settings
from ..ssl_ctx import build_ssl_context

logger = logging.getLogger(__name__)


class PooledEndpointError(RuntimeError):
    """Raised when ``database_pooled_endpoint`` is true but the asyncpg
    transaction-mode connect options cannot be applied (missing packages)."""


def _pooled_endpoint_engine_kwargs() -> dict[str, object]:
    """Return the ``create_async_engine`` kwargs required by a transaction-mode
    connection pooler (pgbouncer / RDS Proxy / Supavisor).

    Per D5: when ``database_pooled_endpoint`` is true the asyncpg dialect
    must be given a per-connection prepared-statement name and a disabled
    statement cache so that reusing a pooled connection does not collide on
    prepared statements. The SQLAlchemy 2.0 asyncpg dialect consumes these
    via the ``connect_args`` dict as ``prepared_statement_cache_size`` and
    ``prepared_statement_name_func`` (see the dialect source); we apply them
    when both SQLAlchemy and asyncpg are installed; otherwise we raise a
    clear error (D5: "If they are not installed, raise the error and say so").

    Returns an empty dict when the flag is off (no-op).
    """
    if not settings.database_pooled_endpoint:
        return {}

    sqlalchemy_available = False
    try:
        import sqlalchemy  # noqa: F401
        sqlalchemy_available = True
    except Exception:
        pass

    asyncpg_available = False
    try:
        import asyncpg  # noqa: F401
        asyncpg_available = True
    except Exception:
        pass

    if not (sqlalchemy_available and asyncpg_available):
        missing = [m for m, ok in (("SQLAlchemy", sqlalchemy_available),
                                    ("asyncpg", asyncpg_available)) if not ok]
        raise PooledEndpointError(
            "DATABASE_POOLED_ENDPOINT=true requires the asyncpg "
            "transaction-mode connect options (prepared_statement_cache_size "
            "and prepared_statement_name_func, per the SQLAlchemy asyncpg "
            "dialect), which can only be applied when both "
            "SQLAlchemy and asyncpg are installed. Missing: "
            + ", ".join(missing)
            + ". Install them (pinned in requirements.txt) or set "
            "DATABASE_POOLED_ENDPOINT=false if you are not connecting "
            "through a transaction-mode pooler."
        )

    # Both installed: apply the documented transaction-mode options.
    # A fixed prepared-statement name and a disabled statement cache are the
    # documented settings for routing asyncpg through a transaction-mode
    # pooler; see the SQLAlchemy PostgreSQL/asyncpg dialect reference.
    # SQLAlchemy 2.0 uses prepared_statement_cache_size and
    # prepared_statement_name_func for the asyncpg dialect. Each call must
    # produce a *globally unique* prepared-statement name; reusing a name
    # across calls causes DuplicatePreparedStatementError in transaction-mode
    # poolers (Supavisor).
    import uuid as _uuid
    return {
        "prepared_statement_cache_size": 0,
        "prepared_statement_name_func": lambda: (
            f"deepfake_pooled_{_uuid.uuid4().hex[:16]}"
        ),
    }


def _async_url(url: str) -> str:
    """Ensure the URL uses the asyncpg driver for create_async_engine."""
    if url.startswith("postgresql+asyncpg://"):
        return url
    if url.startswith("postgresql://"):
        return url.replace("postgresql://", "postgresql+asyncpg://", 1)
    return url


def create_engine(url: Optional[str] = None) -> "AsyncEngine":
    """Build the async engine with the required pool/timeout/SSL settings."""
    # database_url is a SecretStr; extract the real value for the engine.
    database_url = _async_url(url or settings.database_url.get_secret_value())

    ssl_context = build_ssl_context(
        mode=settings.effective_ssl_mode,
        ca_file=settings.database_ssl_ca_file,
    )

    connect_args: dict[str, object] = {
        "timeout": 5,
        "command_timeout": 10,
    }
    if ssl_context is not None:
        connect_args["ssl"] = ssl_context

    # Pooled-endpoint asyncpg options (D5): raises PooledEndpointError when the
    # flag is on and asyncpg/SQLAlchemy are missing. These are asyncpg
    # create_pool options, so they must go into connect_args — create_engine
    # rejects them as engine-level kwargs (STOR-004).
    connect_args.update(_pooled_endpoint_engine_kwargs())

    engine = create_async_engine(
        database_url,
        pool_size=settings.database_pool_size,
        max_overflow=settings.database_max_overflow,
        pool_pre_ping=settings.database_pool_pre_ping,
        pool_recycle=settings.database_pool_recycle,
        pool_timeout=10,
        connect_args=connect_args,
        echo=settings.database_echo,
    )

    logger.info(
        "Async database engine created: pool_size=%s max_overflow=%s "
        "pool_timeout=10 connect_timeout=5 command_timeout=10 ssl_mode=%s "
        "pooled_endpoint=%s",
        settings.database_pool_size,
        settings.database_max_overflow,
        settings.database_ssl_mode or "disable",
        settings.database_pooled_endpoint,
    )
    return engine


# Process-wide engine and session factory. No connection is made until
# first use.
async_engine: "AsyncEngine" = create_engine()

SessionLocal: "async_sessionmaker[AsyncSession]" = async_sessionmaker(
    bind=async_engine,
    class_=AsyncSession,
    autoflush=False,
    expire_on_commit=False,
)


async def get_async_session() -> "AsyncIterator[AsyncSession]":
    """FastAPI dependency yielding a session that commits on success.

    Usage::

        @app.get("/api/v1/analytics")
        async def analytics(session: AsyncSession = Depends(get_async_session)):
            ...
    """
    session = SessionLocal()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()


async def check_db_health() -> dict[str, object]:
    """Check database connection health without a session.

    Returns a dict with ``healthy`` (bool) and either ``status``/``error``.
    """
    try:
        async with async_engine.connect() as connection:
            await connection.execute(text("SELECT 1"))
        return {"healthy": True, "status": "connected"}
    except Exception as exc:  # pragma: no cover - depends on live DB
        logger.error("Database health check failed (%s)", type(exc).__name__)
        return {
            "healthy": False,
            "status": "disconnected",
            "error": type(exc).__name__,
        }


async def dispose_engine() -> None:
    """Dispose of the process engine (call on application shutdown)."""
    await async_engine.dispose()
    logger.info("Async database engine disposed")