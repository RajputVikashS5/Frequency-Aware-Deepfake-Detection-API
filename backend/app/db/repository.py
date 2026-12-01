"""Async repository functions for the storage-layer tables.

All functions operate on the four new tables managed by ``backend/app/db/``
(models: model_versions, analyses, artifacts, audit_log).  They use the
async session from ``backend.app.db.session`` and never touch the legacy
synchronous models in ``backend/app/database.py``.

Runtime app-role permissions:
- model_versions: SELECT only; owner-role tooling performs registrations
- analyses: full DML
- audit_log: INSERT + SELECT only (append-only trigger prevents UPDATE/DELETE)

The owner-only model-version upsert is used by the deployment registration
command; normal app startup uses the read-only lookup.
"""

from __future__ import annotations

import uuid
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from .models import Analysis, Artifact, ModelVersion


def new_id() -> str:
    """Return a fresh UUID4 string for use as a primary key."""
    return str(uuid.uuid4())


async def upsert_model_version(
    session: AsyncSession,
    *,
    checkpoint_hash: str,
    checkpoint_path: str,
    checkpoint_filename: str,
    task: str,
    architecture: Optional[str] = None,
    model_input_size: Optional[int] = None,
    source_resolution: Optional[int] = None,
    label_map: Optional[dict[str, Any]] = None,
    dataset: Optional[str] = None,
    dataset_version: Optional[str] = None,
    training_epoch: Optional[int] = None,
    val_accuracy: Optional[float] = None,
) -> ModelVersion:
    """Insert a new model_version or return the existing one for the given hash.

    Uses PostgreSQL ON CONFLICT DO NOTHING on the unique checkpoint_hash index
    so the call is idempotent across runs. This write operation is for the
    owner-role registration tool; the app role has SELECT only.

    Returns the ``ModelVersion`` ORM object.
    """
    new_id_val = new_id()
    stmt = (
        pg_insert(ModelVersion)
        .values(
            id=new_id_val,
            checkpoint_hash=checkpoint_hash,
            checkpoint_path=checkpoint_path,
            checkpoint_filename=checkpoint_filename,
            task=task,
            architecture=architecture,
            model_input_size=model_input_size,
            source_resolution=source_resolution,
            label_map=label_map,
            dataset=dataset,
            dataset_version=dataset_version,
            training_epoch=training_epoch,
            val_accuracy=val_accuracy,
        )
        .on_conflict_do_nothing(index_elements=["checkpoint_hash"])
    )
    result = await session.execute(stmt)
    await session.flush()

    if result.rowcount:
        # We just inserted — fetch the row by the new id.
        mv = await session.get(ModelVersion, new_id_val)
    else:
        # Already existed — fetch by checkpoint_hash.
        row = await session.execute(
            select(ModelVersion).where(ModelVersion.checkpoint_hash == checkpoint_hash)
        )
        mv = row.scalar_one()

    return mv


async def get_model_version_by_hash(
    session: AsyncSession, checkpoint_hash: str
) -> Optional[ModelVersion]:
    """Return the model_version row for a checkpoint SHA-256 hash, or None."""
    result = await session.execute(
        select(ModelVersion).where(ModelVersion.checkpoint_hash == checkpoint_hash)
    )
    return result.scalar_one_or_none()


async def create_analysis(
    session: AsyncSession,
    *,
    analysis_id: str,
    owner_id: Optional[str] = None,
    input_filename: str,
    input_sha256: Optional[str] = None,
    input_width: Optional[int] = None,
    input_height: Optional[int] = None,
    input_filesize_kb: Optional[float] = None,
    input_content_type: Optional[str] = None,
    model_version_id: Optional[str] = None,
    prediction: Optional[str] = None,
    score: Optional[float] = None,
    real_probability: Optional[float] = None,
    fake_probability: Optional[float] = None,
    verdict: str,
    in_domain: Optional[bool] = None,
    domain_warning: Optional[str] = None,
    processing_time_ms: Optional[float] = None,
    face_detected: Optional[bool] = None,
    face_bounding_box: Optional[dict[str, Any]] = None,
    forensic_metadata: Optional[dict[str, Any]] = None,
    spectral_profile: Optional[list[Any]] = None,
) -> Analysis:
    """Insert a completed analysis record with full provenance.

    The caller is responsible for committing the session.  This function
    only adds the record and flushes so the row is visible within the same
    transaction.
    """
    record = Analysis(
        id=analysis_id,
        owner_id=owner_id,
        input_filename=input_filename,
        input_sha256=input_sha256,
        input_width=input_width,
        input_height=input_height,
        input_filesize_kb=input_filesize_kb,
        input_content_type=input_content_type,
        model_version_id=model_version_id,
        prediction=prediction,
        score=score,
        real_probability=real_probability,
        fake_probability=fake_probability,
        verdict=verdict,
        in_domain=in_domain,
        domain_warning=domain_warning,
        processing_time_ms=processing_time_ms,
        face_detected=face_detected,
        face_bounding_box=face_bounding_box,
        forensic_metadata=forensic_metadata,
        spectral_profile=spectral_profile,
        status="completed",
    )
    session.add(record)
    await session.flush()
    return record


async def create_artifact(
    session: AsyncSession,
    *,
    analysis_id: str,
    artifact_type: str,
    storage_backend: str,
    storage_key: str,
    content_type: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
    filesize_bytes: Optional[int] = None,
    description: Optional[str] = None,
) -> Artifact:
    """Insert artifact metadata in the caller's transaction."""
    artifact = Artifact(
        analysis_id=analysis_id,
        artifact_type=artifact_type,
        storage_backend=storage_backend,
        storage_key=storage_key,
        content_type=content_type,
        width=width,
        height=height,
        filesize_bytes=filesize_bytes,
        description=description,
    )
    session.add(artifact)
    await session.flush()
    return artifact


async def get_analysis_by_id(
    session: AsyncSession, analysis_id: str
) -> Optional[Analysis]:
    """Return the analysis record with the given id, or None."""
    return await session.get(Analysis, analysis_id)


async def log_audit_event(
    session: AsyncSession,
    *,
    event_type: str,
    event_action: str,
    owner_id: Optional[str] = None,
    client_ip: Optional[str] = None,
    user_agent: Optional[str] = None,
    resource_type: Optional[str] = None,
    resource_id: Optional[str] = None,
    details: Optional[dict[str, Any]] = None,
    success: bool = True,
    error_message: Optional[str] = None,
    request_id: Optional[str] = None,
) -> None:
    """Insert an append-only audit_log row.

    The audit_log table has a BEFORE UPDATE OR DELETE trigger that raises an
    exception; INSERT is permitted.  The app role has INSERT+SELECT on
    audit_log and no UPDATE/DELETE rights.
    """
    from .models import AuditLog

    entry = AuditLog(
        id=new_id(),
        event_type=event_type,
        event_action=event_action,
        owner_id=owner_id,
        client_ip=client_ip,
        user_agent=user_agent,
        resource_type=resource_type,
        resource_id=resource_id,
        details=details,
        success=success,
        error_message=error_message,
        request_id=request_id,
    )
    session.add(entry)
    await session.flush()
