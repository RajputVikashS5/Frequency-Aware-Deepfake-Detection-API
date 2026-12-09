#!/usr/bin/env python
"""Retention job: delete expired analysis rows and their stored objects.

This script is the source of truth for data retention. It deletes artifact
objects before database rows and is safe to retry after partial object cleanup.
A second successful run finds no expired rows and writes another
``retention.run_complete`` audit entry with ``deleted_count=0``.

Do NOT schedule this job automatically — it must be run deliberately by an
operator or an external cron/cloud scheduler.

Usage:
    python scripts/retention_job.py
    python scripts/retention_job.py --days 60
    python scripts/retention_job.py --dry-run

Environment variables required:
    DATABASE_URL          PostgreSQL connection string (must not use default credentials
                         outside dev)
    APP_ENV               dev | staging | prod

Optional:
    METADATA_RETENTION_DAYS   Retention period in days (default: 30)

The script connects to the database using the async engine from
``backend.app.db.session`` and uses the app-role's DML permissions on the
``analyses`` table (SELECT + INSERT + UPDATE + DELETE are available to the
app role; the ``model_versions`` table is read-only for the app role).
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from pathlib import Path

# Ensure the backend package is importable regardless of CWD
_repo_root = str(Path(__file__).resolve().parents[1])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

logger = logging.getLogger(__name__)


async def _run(retention_days: int) -> int:
    """Run the retention job. Returns the number of rows deleted."""
    from backend.app.config import settings
    from backend.app.history_service import delete_expired, write_retention_audit
    from backend.app.db.session import SessionLocal

    async with SessionLocal() as session:
        deleted = await delete_expired(
            session,
            retention_days=retention_days,
            settings=settings,
        )
        await write_retention_audit(
            session, retention_days=retention_days, deleted_count=deleted
        )
        await session.commit()
        return deleted


async def _dry_run(retention_days: int) -> None:
    """Report what would be deleted without modifying the database."""
    from datetime import datetime, timedelta
    from sqlalchemy import func, select
    from backend.app.db.models import Analysis
    from backend.app.db.session import SessionLocal

    cutoff = datetime.utcnow() - timedelta(days=retention_days)
    async with SessionLocal() as session:
        result = await session.execute(
            select(func.count(Analysis.id)).where(Analysis.created_at < cutoff)
        )
        count = result.scalar() or 0
    print(
        f"[dry-run] Would delete {count} analysis record(s) older than "
        f"{retention_days} days (cutoff: {cutoff.isoformat()})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the metadata retention job")
    parser.add_argument(
        "--days",
        type=int,
        default=int(os.getenv("METADATA_RETENTION_DAYS", "30")),
        help="Retention period in days (default: METADATA_RETENTION_DAYS or 30)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print what would be deleted without making any changes",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    if args.dry_run:
        asyncio.run(_dry_run(args.days))
    else:
        deleted = asyncio.run(_run(args.days))
        print(f"Retention job complete: deleted {deleted} analysis record(s)")
        print(
            "NOTE: A bucket lifecycle rule (if configured in cloud storage) "
            "is only a backstop; this job is the authoritative retention path."
        )


if __name__ == "__main__":
    main()
