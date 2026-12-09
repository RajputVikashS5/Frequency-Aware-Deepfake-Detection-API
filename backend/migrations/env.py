"""Alembic environment for the async storage-layer migrations.

Run from the backend/ directory so that ``prepend_sys_path = ..`` in
alembic.ini exposes the repository root and ``backend.app`` imports work.

The database URL is read from ``DatabaseSettings`` (NOT the full
``Settings``), so running migrations requires only database variables and
never demands storage or Redis settings.

Only the four storage-layer tables are managed; the pre-existing legacy
tables are deliberately excluded so autogenerate never proposes to drop
them.

Roles are NOT created by this environment (see D4). Role creation and
grants live in deploy/sql/grants.sql.
"""

from __future__ import annotations

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

from backend.app.db.base import Base
from backend.app.db.session import _pooled_endpoint_engine_kwargs
from backend.app.ssl_ctx import build_ssl_context
from backend.app.settings import build_database_settings
from backend.migrations.resolve_url import resolve_migrate_url

# This is the Alembic Config object, which provides
# access to the values within the .ini file in use.
config = context.config

# Interpret the config file for Python logging.
if config.config_file_name is not None:
    fileConfig(config.config_file_name, disable_existing_loggers=False)

# MetaData object for 'autogenerate' support. Only the four new tables are
# registered on this Base (backend/app/db/base.py).
target_metadata = Base.metadata

# Alembic manages ONLY these four tables. The pre-existing legacy tables
# (predictions, model_results, task_detections, model_performance_logs,
# system_metrics, audit_logs) were created outside of Alembic; without this
# filter, autogenerate would propose dropping them because they are absent
# from our metadata.
MANAGED_TABLES = {"model_versions", "analyses", "artifacts", "audit_log"}


def include_object(object, name, type_, reflected=False, compare_to=None):
    """Restrict Alembic to the four storage-layer tables.

    Returns True only for the managed tables and the indexes/constraints
    that belong to them.
    """
    if type_ == "table":
        return name in MANAGED_TABLES
    # Indexes and table-bound constraints carry a reference to their table.
    table = getattr(object, "table", None)
    table_name = getattr(table, "name", None) or getattr(object, "table_name", None)
    return table_name in MANAGED_TABLES


def _read_database_url() -> str:
    """Return the URL Alembic should use, preferring the migration URL.

    Reads from DatabaseSettings only — never touches storage or Redis
    settings.

    ``migration_database_url`` takes priority when set; otherwise
    ``database_url`` is used. Outside dev, an unset migration URL is refused
    (the application role must not run migrations). Percent-encoded
    credentials are preserved as-is because the resolved URL is passed
    directly to the async engine, not through configparser, and the scheme is
    adapted to asyncpg.
    """
    settings = build_database_settings()
    return resolve_migrate_url(
        database_url=settings.database_url.get_secret_value(),
        migration_database_url=settings.migration_database_url.get_secret_value(),
        app_env=settings.app_env,
    )


def _ssl_connect_args() -> dict[str, object]:
    """Build connect_args with the SSL context for the migration engine.

    Uses the same ``build_ssl_context`` as db/session.py (D2). Outside dev,
    TLS is never disabled: if the effective mode would be ``disable``, it is
    upgraded to ``verify-full``.
    """
    settings = build_database_settings()
    ssl_mode = settings.effective_ssl_mode
    ca_file = settings.database_ssl_ca_file

    # Outside dev, migrations never run with TLS disabled.
    if settings.app_env.strip().lower() != "dev" and ssl_mode == "disable":
        ssl_mode = "verify-full"

    connect_args: dict[str, object] = {
        "timeout": 5,
        "command_timeout": 10,
    }
    ctx = build_ssl_context(ssl_mode, ca_file=ca_file)
    if ctx is not None:
        connect_args["ssl"] = ctx

    # Merge in pooled-endpoint options if enabled (D5)
    if settings.database_pooled_endpoint:
        connect_args.update(_pooled_endpoint_engine_kwargs())

    return connect_args


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode (emit SQL to stdout)."""
    url = _read_database_url()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        include_object=include_object,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Configure the context with an async connection's sync facade."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        include_object=include_object,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Run migrations in 'online' mode using an async engine."""
    configuration = config.get_section(config.config_ini_section, {})
    configuration["sqlalchemy.url"] = _read_database_url()

    connectable = async_engine_from_config(
        configuration,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        connect_args=_ssl_connect_args(),
    )

    try:
        async with connectable.connect() as connection:
            await connection.run_sync(do_run_migrations)
    finally:
        await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()