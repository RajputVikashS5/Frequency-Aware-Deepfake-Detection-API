"""Ownership-checked history service for the storage-layer analysis records.

Implements phases 7 and 8 of the hybrid storage guide.

Design invariants:
- User reads use ``scoped()`` with a required owner ID, so records belonging
  to another owner are invisible and produce 404, never 403. Cross-owner
  reads are exposed only through explicitly named admin query functions.
- All queries use ``selectinload`` to preload the ``artifacts`` relationship
  (async SQLAlchemy cannot lazy-load; the guide's phase 7 correction).
- Deletion removes object-store files before the DB row; if file deletion
  fails the row stays and the caller returns 502.
- ``log_admin_read`` writes an audit entry when an admin reads a record
  owned by a different user.

This module has no dependency on the legacy synchronous database layer.
SQLAlchemy, the db.models and db.session modules are imported lazily inside
the functions that use them so this module can be imported even when those
packages are not installed.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import hashlib
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Optional

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncSession


# ---------------------------------------------------------------------------
# scoped helpers
# ---------------------------------------------------------------------------

def scoped(query: Any, owner_id: str) -> Any:
    """Apply a required owner predicate to a ``select`` or ``delete`` statement."""
    if not owner_id or not owner_id.strip():
        raise ValueError("owner_id is required for history queries")

    from .db.models import Analysis

    return query.where(Analysis.owner_id == owner_id)


def encode_analysis_cursor(created_at: datetime, analysis_id: str) -> str:
    """Encode the stable descending-pagination key as an opaque URL-safe token."""
    payload = json.dumps(
        {"created_at": created_at.isoformat(), "id": analysis_id},
        separators=(",", ":"),
    ).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")


def decode_analysis_cursor(cursor: str) -> tuple[datetime, str]:
    """Decode a pagination cursor containing both sort fields."""
    try:
        padded_cursor = cursor + "=" * (-len(cursor) % 4)
        payload = json.loads(
            base64.urlsafe_b64decode(padded_cursor.encode("ascii"))
        )
        if not isinstance(payload, dict):
            raise ValueError("Cursor payload must be an object")
        created_at = datetime.fromisoformat(payload["created_at"])
        analysis_id = payload["id"]
        if not isinstance(analysis_id, str) or not analysis_id:
            raise ValueError("Cursor ID must be a non-empty string")
    except (
        binascii.Error,
        UnicodeDecodeError,
        json.JSONDecodeError,
        KeyError,
        TypeError,
    ) as exc:
        raise ValueError("Invalid analysis cursor") from exc
    return created_at, analysis_id


def _analysis_list_statement(limit: int) -> Any:
    from sqlalchemy import select as sa_select
    from sqlalchemy.orm import selectinload
    from .db.models import Analysis

    return (
        sa_select(Analysis)
        .options(selectinload(Analysis.artifacts))
        .order_by(Analysis.created_at.desc(), Analysis.id.desc())
        .limit(limit + 1)
    )


async def _fetch_analysis_page(
    session: AsyncSession,
    stmt: Any,
    limit: int,
    cursor: Optional[str],
    verdict: Optional[str],
) -> tuple[list[Any], Optional[str]]:
    from sqlalchemy import and_, or_
    from .db.models import Analysis

    if cursor is not None:
        cursor_dt, cursor_id = decode_analysis_cursor(cursor)
        stmt = stmt.where(
            or_(
                Analysis.created_at < cursor_dt,
                and_(
                    Analysis.created_at == cursor_dt,
                    Analysis.id < cursor_id,
                ),
            )
        )
    if verdict is not None:
        stmt = stmt.where(Analysis.verdict == verdict)

    result = await session.execute(stmt)
    rows = list(result.scalars().all())

    has_next = len(rows) > limit
    if has_next:
        rows = rows[:limit]
        next_cursor = (
            encode_analysis_cursor(rows[-1].created_at, str(rows[-1].id))
            if rows
            else None
        )
    else:
        next_cursor = None

    return rows, next_cursor


# ---------------------------------------------------------------------------
# Query functions
# ---------------------------------------------------------------------------

async def list_analyses(
    session: AsyncSession,
    owner_id: str,
    limit: int = 50,
    cursor: Optional[str] = None,
    verdict: Optional[str] = None,
) -> tuple[list[Any], Optional[str]]:
    """Return a page of ``Analysis`` rows plus the cursor for the next page.

    Keyset pagination: ``cursor`` encodes both ``created_at`` and ``id`` of
    the last item in the previous page, matching the descending sort order.

    Returns ``(rows, next_cursor)``. ``next_cursor`` is ``None`` when there
    are no more rows.
    """
    stmt = scoped(_analysis_list_statement(limit), owner_id)
    return await _fetch_analysis_page(session, stmt, limit, cursor, verdict)


async def list_all_analyses(
    session: AsyncSession,
    limit: int = 50,
    cursor: Optional[str] = None,
    verdict: Optional[str] = None,
) -> tuple[list[Any], Optional[str]]:
    """List all analyses for use by a route that has verified the admin role."""
    return await _fetch_analysis_page(
        session,
        _analysis_list_statement(limit),
        limit,
        cursor,
        verdict,
    )


def _analysis_detail_statement(analysis_id: str) -> Any:
    from sqlalchemy import select as sa_select
    from sqlalchemy.orm import selectinload
    from .db.models import Analysis

    return (
        sa_select(Analysis)
        .options(selectinload(Analysis.artifacts))
        .where(Analysis.id == analysis_id)
    )


async def get_analysis(
    session: AsyncSession,
    analysis_id: str,
    owner_id: str,
) -> Optional[Any]:
    """Fetch an ``Analysis`` by ID scoped to the required owner.

    Returns ``None`` if the record does not exist OR if it belongs to a
    different owner — both cases map to HTTP 404, never 403.
    """
    stmt = scoped(_analysis_detail_statement(analysis_id), owner_id)
    result = await session.execute(stmt)
    return result.scalar_one_or_none()


async def get_analysis_for_admin(
    session: AsyncSession,
    analysis_id: str,
) -> Optional[Any]:
    """Fetch any analysis; call only after verifying the admin role."""
    result = await session.execute(_analysis_detail_statement(analysis_id))
    return result.scalar_one_or_none()


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------

class DeleteResult:
    """Result of a delete operation."""

    NOT_FOUND = "not_found"
    DELETED = "deleted"
    STORAGE_ERROR = "storage_error"

    def __init__(self, status: str, errors: Optional[list[str]] = None) -> None:
        self.status = status
        self.errors: list[str] = errors or []

    @property
    def http_code(self) -> int:
        return {
            self.NOT_FOUND: 404,
            self.DELETED: 200,
            self.STORAGE_ERROR: 502,
        }[self.status]


class ObjectStorageDeletionError(RuntimeError):
    """Raised when object cleanup is incomplete; DB references must be retained."""

    def __init__(self, errors: list[str]) -> None:
        super().__init__("One or more object-store deletions failed")
        self.errors = errors


def _object_entries(record: Any) -> list[tuple[str, str, str]]:
    """Enumerate artifact keys and the legacy retained-input key before cleanup."""
    from .storage import image_key

    analysis_id = str(record.id)
    entries: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for artifact in getattr(record, "artifacts", []) or []:
        key = artifact.storage_key
        if key and key not in seen:
            entries.append(
                (analysis_id, f"artifact {artifact.id}", key)
            )
            seen.add(key)

    filename = getattr(record, "input_filename", None)
    if filename:
        legacy_key = image_key(
            owner_id=getattr(record, "owner_id", None) or "anonymous",
            analysis_id=analysis_id,
            filename=filename,
        )
        if legacy_key not in seen:
            entries.append((analysis_id, "legacy input upload", legacy_key))

    return entries


def _configured_storage_backend(settings: Any) -> str:
    value = (
        getattr(settings, "file_storage_type", None)
        or getattr(settings, "storage_backend", "")
    )
    backend = str(value).strip().lower()
    return "s3" if backend == "hybrid" else backend


async def _delete_objects_before_rows(
    records: list[Any],
    settings: Any,
) -> None:
    """Delete every known object or raise before any corresponding DB rows change."""
    entries = [
        entry
        for record in records
        for entry in _object_entries(record)
    ]
    if not entries:
        return
    if settings is None:
        raise ObjectStorageDeletionError(["Object store settings are required"])

    configured_backend = _configured_storage_backend(settings)
    if configured_backend not in {"s3", "local"}:
        raise ObjectStorageDeletionError(["Configured object store is unavailable"])

    for record in records:
        for artifact in getattr(record, "artifacts", []) or []:
            artifact_backend = getattr(artifact, "storage_backend", configured_backend)
            if artifact_backend != configured_backend:
                raise ObjectStorageDeletionError(
                    [f"Artifact {artifact.id} uses unavailable backend {artifact_backend!r}"]
                )

    try:
        from .storage import build_store

        store = build_store(settings)
    except Exception as exc:
        logger.warning(
            "Could not initialize object store for cleanup: %s",
            type(exc).__name__,
        )
        raise ObjectStorageDeletionError(
            [f"Object store initialization failed ({type(exc).__name__})"]
        ) from exc

    errors: list[str] = []
    for analysis_id, label, key in entries:
        try:
            await store.delete(key)
        except Exception as exc:
            errors.append(f"{label} deletion failed ({type(exc).__name__})")
            logger.warning(
                "Object deletion failed analysis_id=%s item=%s key_hash=%s error=%s",
                analysis_id,
                label,
                hashlib.sha256(key.encode("utf-8")).hexdigest()[:12],
                type(exc).__name__,
            )

    if errors:
        raise ObjectStorageDeletionError(errors)


async def delete_analysis(
    session: AsyncSession,
    analysis_id: str,
    owner_id: str,
    settings: Any = None,
) -> DeleteResult:
    """Delete an analysis record and its associated object-store files.

    Steps:
    1. Fetch the record scoped to the required ``owner_id``.
    2. Delete each artifact file from the object store.
    3. If any file deletion fails, return ``STORAGE_ERROR``; the DB row stays.
    4. Delete the DB row (artifacts cascade-delete via FK).
    5. Return ``DELETED``.
    """
    record = await get_analysis(session, analysis_id, owner_id)
    if record is None:
        return DeleteResult(DeleteResult.NOT_FOUND)

    try:
        await _delete_objects_before_rows([record], settings)
    except ObjectStorageDeletionError as exc:
        logger.warning(
            "Object cleanup incomplete for analysis %s; database rows retained",
            analysis_id,
        )
        return DeleteResult(DeleteResult.STORAGE_ERROR, exc.errors)

    await session.delete(record)
    await session.flush()
    logger.info("Deleted analysis %s", analysis_id)
    return DeleteResult(DeleteResult.DELETED)


# ---------------------------------------------------------------------------
# Admin-read audit
# ---------------------------------------------------------------------------

async def log_admin_read(
    session: AsyncSession,
    *,
    analysis_id: str,
    record_owner: Optional[str],
    reader_owner: Optional[str],
) -> None:
    """Write an ``analysis.read`` audit entry when a reader views a record
    owned by a different user (admin-read auditing, phase 8).

    No entry is written when the reader is the record's owner or when the
    record has no owner.
    """
    if reader_owner is None or reader_owner == record_owner:
        return  # own read or no-auth read — no audit entry needed

    from .db.repository import log_audit_event

    await log_audit_event(
        session,
        event_type="analysis.read",
        event_action="read",
        owner_id=record_owner,
        resource_type="analysis",
        resource_id=analysis_id,
        details={"reader_owner": reader_owner},
        success=True,
    )


# ---------------------------------------------------------------------------
# Retention helpers (used by scripts/retention_job.py)
# ---------------------------------------------------------------------------

async def delete_expired(
    session: AsyncSession,
    retention_days: int,
    settings: Any,
    owner_id: Optional[str] = None,
) -> int:
    """Delete expired objects before their Analysis and Artifact rows.

    When ``owner_id`` is supplied, limit the run to that owner. Omitting it
    preserves the full retention-job behavior.

    Returns the number of rows deleted.  This function is idempotent:
    a second run finds nothing to delete and returns 0. If an object delete
    fails, no database rows are removed so the job can safely be retried.
    """
    from sqlalchemy import select as sa_select
    from sqlalchemy.orm import selectinload
    from .db.models import Analysis

    cutoff = datetime.now(timezone.utc) - timedelta(days=retention_days)
    stmt = (
        sa_select(Analysis)
        .options(selectinload(Analysis.artifacts))
        .where(Analysis.created_at < cutoff)
    )
    if owner_id is not None:
        if not owner_id.strip():
            raise ValueError("owner_id must not be empty")
        stmt = stmt.where(Analysis.owner_id == owner_id)
    result = await session.execute(stmt)
    records = list(result.scalars().all())
    if not records:
        return 0

    await _delete_objects_before_rows(records, settings)
    for record in records:
        await session.delete(record)
    await session.flush()
    count = len(records)
    logger.info("Retention: deleted %d expired analysis row(s)", count)
    return count


async def write_retention_audit(
    session: AsyncSession,
    retention_days: int,
    deleted_count: int,
) -> None:
    """Write the ``retention.run_complete`` audit entry."""
    from .db.repository import log_audit_event

    await log_audit_event(
        session,
        event_type="retention.run_complete",
        event_action="delete",
        details={"retention_days": retention_days, "deleted_count": deleted_count},
        success=True,
    )
    await session.flush()
