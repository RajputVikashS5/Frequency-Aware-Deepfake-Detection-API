"""Persistence service for the storage layer (Task 16).

Provides two entry points:

- ``load_model_versions()``: called at application startup when
  ``persistence_enabled=True``. It safely loads configured checkpoints,
  computes their hashes, and reads matching rows from ``model_versions``.
  It performs no writes; startup fails if a checkpoint has not been
  registered by the owner role.
- ``register_model_versions()``: deployment/bootstrap operation run as
  ``deepfake_owner`` after migrations and grants. It safely loads configured
  checkpoints and upserts their rows. The app role must never call it.

- ``persist_analysis()``: commits the ``Analysis`` record before the API
  response is returned. It reports database failures so the response cannot
  claim persistence or expose an ID for a missing row.
- ``spawn_retained_upload()``: schedules the optional image upload after the
  row is committed. Upload failures are logged and do not undo the row.

The DB dependencies (sqlalchemy, db.session, db.repository) are imported
lazily inside the functions that use them so this module can be imported
even when those packages are not installed.  When ``persistence_enabled``
is False the lazy imports are never executed and no DB work happens.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from pathlib import Path
from typing import Any, Optional

from .input_contract import InputContract
from .model_registry import ModelRegistry
from .storage import build_store, image_key

try:
    from backend.training.checkpoint_io import checkpoint_metadata, load_checkpoint
except ModuleNotFoundError:
    from training.checkpoint_io import checkpoint_metadata, load_checkpoint

logger = logging.getLogger(__name__)
_retained_upload_tasks: set[asyncio.Task[None]] = set()


class CheckpointLoadError(RuntimeError):
    """A configured checkpoint failed the safe-load check at startup.

    Raised during startup lookup or owner-role registration when a configured
    checkpoint cannot be safely loaded.
    """

    def __init__(self, checkpoint_path: str, reason: str) -> None:
        super().__init__(
            f"Checkpoint safe-load check failed for {checkpoint_path!r}: {reason}"
        )
        self.checkpoint_path = checkpoint_path
        self.reason = reason


class ModelVersionNotRegisteredError(RuntimeError):
    """Raised when an app-startup checkpoint has no owner-registered row."""


class ModelVersionRegistrationError(RuntimeError):
    """Raised when model registration is attempted without the owner role."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sha256_of(path: Path) -> str:
    """Return the SHA-256 hex digest of the file at ``path``."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect_checkpoint_data(
    registries: list[ModelRegistry],
) -> list[dict[str, Any]]:
    """Collect checkpoint metadata for every configured checkpoint.

    Returns a list of dicts, one per checkpoint, with keys:
      ``model_version_str``  – matches ``InferenceResult.model_version``
      ``checkpoint_path``    – absolute path string
      ``checkpoint_hash``    – SHA-256 hex digest
      ``task``               – detection task from checkpoint metadata
      ``architecture``       – string from the inference class
      ``model_input_size``   – int or None
      ``source_resolution``  – int or None
      ``label_map``          – dict or None
      ``dataset``            – string or None
      ``dataset_version``    – string or None
    """
    results: list[dict[str, Any]] = []
    for registry in registries:
        for key, model in registry.models.items():
            path: Optional[Path] = model.checkpoint_path
            if path is None or not path.is_file():
                continue

            # Load with the safe loader; this is the checkpoint that the
            # app actually uses at inference time.
            payload = load_checkpoint(path)  # raises ValueError on failure
            meta = checkpoint_metadata(payload)
            contract = InputContract.from_meta(meta)

            # model_version_str matches InferenceResult.model_version
            model_version_str = f"{key}:{path.stem}"
            results.append(
                {
                    "model_version_str": model_version_str,
                    "checkpoint_path": str(path),
                    "checkpoint_hash": _sha256_of(path),
                    "task": contract.task,
                    "architecture": getattr(model, "architecture", None),
                    "model_input_size": (
                        int(contract.model_input_size[0])
                        if contract.model_input_size
                        else None
                    ),
                    "source_resolution": (
                        int(contract.source_resolution[0])
                        if contract.source_resolution
                        else None
                    ),
                    "label_map": meta.get("label_map"),
                    "dataset": meta.get("dataset"),
                    "dataset_version": meta.get("dataset_version"),
                }
            )
    return results


# ---------------------------------------------------------------------------
# Model-version metadata collection and database operations
# ---------------------------------------------------------------------------

def _collect_checkpoint_data_or_raise(
    registries: list[ModelRegistry],
) -> list[dict[str, Any]]:
    try:
        return _collect_checkpoint_data(registries)
    except (ValueError, OSError, KeyError, TypeError, EOFError) as exc:
        for registry in registries:
            for model in registry.models.values():
                if model.checkpoint_path and model.checkpoint_path.is_file():
                    raise CheckpointLoadError(
                        checkpoint_path=str(model.checkpoint_path),
                        reason=f"{type(exc).__name__}: {exc}",
                    ) from exc
        raise CheckpointLoadError(
            checkpoint_path="(unknown)", reason=f"{type(exc).__name__}: {exc}"
        ) from exc


async def load_model_versions(
    registries: list[ModelRegistry],
) -> dict[str, str]:
    """Read model-version IDs for configured checkpoints without writing.

    Every configured checkpoint must have been registered by the owner-role
    deployment step. Raises ``ModelVersionNotRegisteredError`` otherwise.
    """
    from .db.repository import get_model_version_by_hash
    from .db.models import ModelVersion
    from .db.session import SessionLocal

    data = _collect_checkpoint_data_or_raise(registries)

    version_map: dict[str, str] = {}
    async with SessionLocal() as session:
        if not data:
            from sqlalchemy import select

            await session.execute(select(ModelVersion.id).limit(0))
        else:
            for row in data:
                model_version = await get_model_version_by_hash(
                    session, checkpoint_hash=row["checkpoint_hash"]
                )
                if model_version is None:
                    raise ModelVersionNotRegisteredError(
                        f"Checkpoint {row['checkpoint_path']!r} has no model_versions "
                        "row. Run `python scripts/register_model_versions.py` with "
                        "MIGRATION_DATABASE_URL configured for deepfake_owner before "
                        "starting the app."
                    )
                version_map[row["model_version_str"]] = str(model_version.id)

    logger.info("Loaded %d owner-registered model version(s)", len(version_map))
    return version_map


async def register_model_versions(
    registries: list[ModelRegistry],
) -> dict[str, str]:
    """Upsert checkpoint metadata using ``deepfake_owner`` only.

    This is a deployment/bootstrap operation, not an app-startup function.
    Run it after migrations and grants, before starting the application.
    """
    from sqlalchemy import text

    from .db.repository import upsert_model_version
    from .db.session import SessionLocal

    data = _collect_checkpoint_data_or_raise(registries)

    version_map: dict[str, str] = {}
    async with SessionLocal() as session:
        role_result = await session.execute(text("SELECT current_user"))
        database_role = role_result.scalar_one()
        if database_role != "deepfake_owner":
            raise ModelVersionRegistrationError(
                "Model-version registration requires database role "
                f"'deepfake_owner'; connected as {database_role!r}."
            )

        for row in data:
            model_version = await upsert_model_version(
                session,
                checkpoint_hash=row["checkpoint_hash"],
                checkpoint_path=row["checkpoint_path"],
                checkpoint_filename=Path(row["checkpoint_path"]).name,
                task=row["task"],
                architecture=row.get("architecture"),
                model_input_size=row.get("model_input_size"),
                source_resolution=row.get("source_resolution"),
                label_map=row.get("label_map"),
                dataset=row.get("dataset"),
                dataset_version=row.get("dataset_version"),
            )
            version_map[row["model_version_str"]] = str(model_version.id)
        await session.commit()

    logger.info(
        "Registered %d model version(s) in model_versions table", len(version_map)
    )
    return version_map


# ---------------------------------------------------------------------------
# Analysis-row persistence and optional retained-image upload
# ---------------------------------------------------------------------------

def _analysis_record_fields(
    response: Any,
    model_version_map: dict[str, str],
    *,
    owner_id: Optional[str],
    content_type: str,
    width: int,
    height: int,
) -> dict[str, Any]:
    """Extract the fields needed for an Analysis row from the response."""
    metadata = response.metadata  # DiagnosticMetadata
    model_version_str = response.model_version  # e.g. "rgb:checkpoint_stem"

    return {
        "owner_id": owner_id,
        "input_filename": metadata.filename,
        "input_sha256": metadata.sha256,
        "input_width": width,
        "input_height": height,
        "input_filesize_kb": metadata.filesize_kb,
        "input_content_type": content_type,
        "model_version_id": (
            model_version_map.get(model_version_str)
            if model_version_str
            else None
        ),
        "prediction": response.prediction,
        "score": response.score,
        "real_probability": response.real_probability,
        "fake_probability": response.fake_probability,
        "verdict": response.verdict_state,
        "in_domain": response.in_domain,
        "domain_warning": response.domain_warning,
        "processing_time_ms": response.processing_time_ms,
        "face_detected": metadata.face_detected,
        "face_bounding_box": metadata.bounding_box if metadata.face_detected else None,
        "forensic_metadata": None,
        "spectral_profile": response.spectral_profile,
    }


async def persist_analysis(
    analysis_id: str,
    response: Any,
    model_version_map: dict[str, str],
    owner_id: Optional[str] = None,
    *,
    content_type: str,
    width: int,
    height: int,
    content_bytes: bytes,
    settings: Any,
) -> bool:
    """Commit an Analysis row and optional upload metadata in one transaction."""
    try:
        from .db.repository import create_analysis
        from .db.repository import create_artifact
        from .db.session import SessionLocal

        fields = _analysis_record_fields(
            response,
            model_version_map,
            owner_id=owner_id,
            content_type=content_type,
            width=width,
            height=height,
        )
        async with SessionLocal() as session:
            await create_analysis(
                session,
                analysis_id=analysis_id,
                **fields,
            )
            if settings.retain_uploads_default:
                configured_backend = (
                    getattr(settings, "file_storage_type", "s3") or "s3"
                ).strip().lower()
                storage_backend = "s3" if configured_backend == "hybrid" else configured_backend
                if storage_backend not in {"s3", "local"}:
                    raise ValueError(
                        f"Unsupported artifact storage backend {storage_backend!r}"
                    )
                await create_artifact(
                    session,
                    analysis_id=analysis_id,
                    artifact_type="uploaded_image",
                    storage_backend=storage_backend,
                    storage_key=image_key(
                        owner_id=owner_id or "anonymous",
                        analysis_id=analysis_id,
                        filename=response.metadata.filename,
                    ),
                    content_type=content_type,
                    width=width,
                    height=height,
                    filesize_bytes=len(content_bytes),
                    description="Original uploaded image",
                )
            await session.commit()
    except Exception as exc:
        logger.warning(
            "Failed to commit Analysis row %s; response will not include its ID: %s: %s",
            analysis_id,
            type(exc).__name__,
            exc,
        )
        return False

    return True


async def persist_retained_upload(
    analysis_id: str,
    filename: str,
    content_bytes: bytes,
    content_type: str,
    settings: Any,
    owner_id: Optional[str] = None,
) -> None:
    """Upload a retained image without changing the committed Analysis row."""
    try:
        store = build_store(settings)
        key = image_key(
            owner_id=owner_id or "anonymous",
            analysis_id=analysis_id,
            filename=filename,
        )
        await store.put(key, content_bytes, content_type)
        logger.info("Stored uploaded image for analysis %s", analysis_id)
    except Exception as exc:
        logger.warning(
            "Analysis %s was committed, but retained image upload failed: %s: %s",
            analysis_id,
            type(exc).__name__,
            exc,
        )


def spawn_retained_upload(
    analysis_id: str,
    filename: str,
    content_bytes: Optional[bytes],
    content_type: str,
    settings: Any,
    owner_id: Optional[str] = None,
) -> None:
    """Schedule an optional retained-image upload after its Analysis row commits."""
    if not settings.retain_uploads_default or content_bytes is None:
        return

    task = asyncio.create_task(
        persist_retained_upload(
            analysis_id,
            filename,
            content_bytes,
            content_type,
            settings,
            owner_id=owner_id,
        )
    )
    _retained_upload_tasks.add(task)
    task.add_done_callback(_retained_upload_tasks.discard)
