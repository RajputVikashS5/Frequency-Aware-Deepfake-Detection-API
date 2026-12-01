"""Pure Alembic URL resolution for the storage-layer migrations.

This module has no dependency on Alembic, SQLAlchemy, or the settings object
so that its behaviour can be unit-tested without a database. It is called
from ``backend/migrations/env.py`` to decide which URL the online migration
run uses and to escape ``%`` for the configparser-based alembic.ini.

Rules
-----
- Prefer ``migration_database_url`` over ``database_url`` when the former is
  set (the migration run uses the owner role, not the application role).
- Escape every literal ``%`` as ``%%`` (alembic.ini is a configparser file).
- Refuse to run when ``app_env`` is not ``dev`` and ``migration_database_url``
  is unset: the running application role must not be used for migrations.
- Adapt the scheme to ``postgresql+asyncpg://`` for the async dialect.
"""

from __future__ import annotations


class MigrationUrlError(RuntimeError):
    """Raised when migrations cannot run safely."""


def resolve_migrate_url(
    database_url: str,
    migration_database_url: str,
    app_env: str,
) -> str:
    """Return the URL Alembic should use for an online run.

    ``database_url`` and ``migration_database_url`` are plain strings
    (already unwrapped from ``SecretStr`` by the caller).

    Raises ``MigrationUrlError`` outside dev when no migration URL is set,
    so the application role is never used for schema changes.
    """
    env = (app_env or "dev").strip().lower()

    if migration_database_url:
        url = migration_database_url
    else:
        if env != "dev":
            raise MigrationUrlError(
                f"APP_ENV='{env}': MIGRATION_DATABASE_URL is not set. "
                "The running application role must not be used for migrations; "
                "set MIGRATION_DATABASE_URL to the owner-role URL."
            )
        url = database_url

    # Adapt the scheme for the asyncpg dialect.
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)

    # alembic.ini is a configparser file; a literal '%' must be written '%%'.
    url = url.replace("%", "%%")

    return url
