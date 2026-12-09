"""Ownership-checked history routes for the storage-layer analyses.

Endpoints:
    GET    /api/v1/analyses           — list analyses (paginated, scoped)
    GET    /api/v1/analyses/{id}      — fetch a single analysis (scoped)
    DELETE /api/v1/analyses/{id}      — delete analysis and files (scoped)

Security rules:
- User queries are scoped to the subject of a verified bearer JWT. Records
  belonging to another user return 404, never 403.
- An admin with the verified ``admin`` role can read any record; reading
  another user's record writes an ``analysis.read`` audit entry. Admins
  cannot delete another user's record.
- File deletion removes object-store files before deleting the DB row.
  If file deletion fails the row stays and the endpoint returns 502.
- The ``cursor`` parameter is validated: an invalid cursor returns 400.
"""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from ..auth import AuthenticatedPrincipal, get_current_principal, is_admin
from ..config import settings
from ..db.session import get_async_session
from ..history_service import (
    DeleteResult,
    delete_analysis,
    decode_analysis_cursor,
    get_analysis,
    get_analysis_for_admin,
    list_analyses,
    list_all_analyses,
    log_admin_read,
)
from ..storage import build_store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["analyses"])


def _require_uuid(analysis_id: str) -> str:
    """Return ``analysis_id`` if it is a valid UUID, else raise 404.

    The ``Analysis.id`` column is a UUID. A non-UUID path value (e.g. a
    client-side ``active-...`` handle that was never persisted) must map to
    404 instead of a 500 from the database rejecting the cast.
    """
    try:
        uuid.UUID(analysis_id)
    except (ValueError, TypeError):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis {analysis_id!r} not found",
        )
    return analysis_id


def _serialize_artifact(artifact) -> dict:
    return {
        "id": artifact.id,
        "artifact_type": artifact.artifact_type,
        "storage_backend": artifact.storage_backend,
        "content_type": artifact.content_type,
        "width": artifact.width,
        "height": artifact.height,
        "filesize_bytes": artifact.filesize_bytes,
        "created_at": artifact.created_at.isoformat(),
    }


def _serialize_analysis(analysis) -> dict:
    return {
        "id": analysis.id,
        "created_at": analysis.created_at.isoformat(),
        "owner_id": analysis.owner_id,
        "input_filename": analysis.input_filename,
        "input_sha256": analysis.input_sha256,
        "input_width": analysis.input_width,
        "input_height": analysis.input_height,
        "input_filesize_kb": getattr(analysis, "input_filesize_kb", None),
        "input_content_type": analysis.input_content_type,
        "prediction": analysis.prediction,
        "score": analysis.score,
        "real_probability": analysis.real_probability,
        "fake_probability": analysis.fake_probability,
        "verdict": analysis.verdict,
        "in_domain": analysis.in_domain,
        "domain_warning": analysis.domain_warning,
        "processing_time_ms": analysis.processing_time_ms,
        "face_detected": analysis.face_detected,
        "status": analysis.status,
        "artifacts": [_serialize_artifact(a) for a in getattr(analysis, "artifacts", [])],
    }


@router.get("/analyses")
async def list_history(
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    limit: int = Query(default=50, ge=1, le=100),
    cursor: Optional[str] = Query(default=None),
    verdict: Optional[str] = Query(default=None),
    session: AsyncSession = Depends(get_async_session),
):
    """List analysis records for the authenticated caller.

    Keyset pagination: pass the ``next_cursor`` from the previous response
    as the ``cursor`` query parameter.
    """
    if cursor is not None:
        try:
            decode_analysis_cursor(cursor)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid cursor: must be an encoded analysis cursor",
            ) from exc

    if is_admin(principal):
        rows, next_cursor = await list_all_analyses(
            session, limit=limit, cursor=cursor, verdict=verdict
        )
    else:
        rows, next_cursor = await list_analyses(
            session,
            owner_id=principal.subject,
            limit=limit,
            cursor=cursor,
            verdict=verdict,
        )

    return {
        "analyses": [_serialize_analysis(r) for r in rows],
        "next_cursor": next_cursor,
    }


@router.get("/analyses/{analysis_id}")
async def get_history_detail(
    analysis_id: str,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    session: AsyncSession = Depends(get_async_session),
):
    """Fetch a single analysis by ID.

    Returns 404 if the record does not exist OR if it belongs to someone
    else (owner isolation: never returns 403).
    """
    _require_uuid(analysis_id)
    admin = is_admin(principal)
    if admin:
        record = await get_analysis_for_admin(session, analysis_id)
    else:
        record = await get_analysis(
            session, analysis_id, owner_id=principal.subject
        )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis {analysis_id!r} not found",
        )

    # Admin-read audit: if an admin reads another user's record, log it
    if admin and record.owner_id != principal.subject:
        await log_admin_read(
            session,
            analysis_id=analysis_id,
            record_owner=record.owner_id,
            reader_owner=principal.subject,
        )
        await session.commit()

    return _serialize_analysis(record)


@router.get(
    "/analyses/{analysis_id}/artifacts/{artifact_id}/presigned-url"
)
async def get_artifact_presigned_url(
    analysis_id: str,
    artifact_id: str,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    session: AsyncSession = Depends(get_async_session),
):
    """Return a short-lived URL for an artifact owned by the caller."""
    _require_uuid(analysis_id)
    admin = is_admin(principal)
    if admin:
        record = await get_analysis_for_admin(session, analysis_id)
    else:
        record = await get_analysis(
            session, analysis_id, owner_id=principal.subject
        )
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis {analysis_id!r} not found",
        )

    if admin and record.owner_id != principal.subject:
        await log_admin_read(
            session,
            analysis_id=analysis_id,
            record_owner=record.owner_id,
            reader_owner=principal.subject,
        )
        await session.commit()

    artifact = next(
        (item for item in record.artifacts if str(item.id) == artifact_id),
        None,
    )
    if artifact is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact {artifact_id!r} not found",
        )

    configured_backend = (
        getattr(settings, "file_storage_type", None)
        or getattr(settings, "storage_backend", "")
    ).strip().lower()
    if configured_backend == "hybrid":
        configured_backend = "s3"
    if artifact.storage_backend != configured_backend:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Artifact storage backend is unavailable",
        )

    expires_in = int(getattr(settings, "s3_presigned_url_seconds", 300))
    if expires_in <= 0 or expires_in > 900:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Artifact URL lifetime is not configured safely",
        )
    try:
        url = await build_store(settings).presigned_url(
            artifact.storage_key,
            expires_in=expires_in,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Artifact URL could not be generated",
        ) from exc
    if url is None:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="The configured storage backend does not support presigned URLs",
        )

    return {
        "artifact_id": artifact.id,
        "url": url,
        "expires_in": expires_in,
    }


@router.delete("/analyses/{analysis_id}")
async def delete_history_item(
    analysis_id: str,
    principal: AuthenticatedPrincipal = Depends(get_current_principal),
    session: AsyncSession = Depends(get_async_session),
):
    """Delete an analysis record and its files from the object store.

    Returns:
    - 200 on success
    - 404 if not found or belongs to someone else
    - 502 if file deletion from the object store fails (DB row stays)
    """
    _require_uuid(analysis_id)
    result = await delete_analysis(
        session,
        analysis_id=analysis_id,
        owner_id=principal.subject,
        settings=settings,
    )

    if result.status == DeleteResult.NOT_FOUND:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Analysis {analysis_id!r} not found",
        )

    if result.status == DeleteResult.STORAGE_ERROR:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                f"Failed to delete files from object storage for analysis {analysis_id!r}; "
                "database record was NOT deleted to preserve consistency. "
                f"Errors: {result.errors}"
            ),
        )

    await session.commit()
    return {"status": "deleted", "id": analysis_id}
