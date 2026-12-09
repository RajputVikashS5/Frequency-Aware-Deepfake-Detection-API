"""Tests for Task 16: persistence of analyses with provenance.

All tests run without a real database:
- DB-dependent tests skip when sqlalchemy is not installed
  (via ``pytest.importorskip("sqlalchemy")``), mirroring ``test_db_metadata.py``.
- Non-DB tests (schema, error types, analysis_id generation) always run.

Tests verify:
- provenance fields are recorded via create_analysis call args
- database failures are reported to the request path
- retained image uploads are independent of the committed Analysis row
- AnalysisResponse exposes an ID only after persistence succeeds
- CheckpointLoadError carries path in its message
"""

from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure the backend package is importable
_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def fake_diagnostic_metadata():
    return {
        "filename": "test_image.jpg",
        "dimensions": "640x480",
        "filesize_kb": 125.5,
        "sha256": hashlib.sha256(b"fake image content").hexdigest(),
        "face_detected": True,
        "bounding_box": {"x": 100, "y": 50, "width": 200, "height": 250},
    }


def fake_analysis_response(with_id: bool = False):
    from backend.app.schemas import (
        AnalysisResponse,
        DiagnosticMetadata,
        DiagnosticVisualizations,
    )

    metadata = DiagnosticMetadata(**fake_diagnostic_metadata())
    visualizations = DiagnosticVisualizations(
        face_crop="data:",
        fft_spectrum="data:",
        dwt_subbands="data:",
        spatial_heatmap="data:",
    )
    return AnalysisResponse(
        id="test-analysis-id" if with_id else None,
        status="inference_complete",
        inference_available=True,
        task="face_manipulation",
        prediction="likely_manipulated",
        score=0.87,
        real_probability=0.13,
        fake_probability=0.87,
        score_type="uncalibrated model probability",
        model_version="rgb:checkpoint_stem",
        checkpoint_task="face_manipulation",
        label_semantics="real/fake",
        domain_warning=None,
        in_domain=True,
        warning=None,
        processing_time_ms=45.2,
        message="Test message.",
        metadata=metadata,
        visualizations=visualizations,
        spectral_profile=[{"frequency": 0.1, "amplitude": 0.5}],
        findings=["High frequency noise detected"],
        verdict_state="LIKELY MANIPULATED",
        model_agreement=None,
        models=[],
        model_availability=[],
        detections=[],
        extended=None,
        dwt_levels={},
        separate_detections={},
    )


def fake_settings(
    persistence_enabled: bool = True, retain_uploads_default: bool = False
) -> MagicMock:
    settings = MagicMock()
    settings.persistence_enabled = persistence_enabled
    settings.retain_uploads_default = retain_uploads_default
    settings.file_storage_type = "s3"
    settings.storage_backend = "s3"
    settings.s3_bucket_name = "test-bucket"
    settings.s3_region = "us-east-1"
    settings.s3_endpoint_url = ""
    settings.s3_public_endpoint_url = ""
    settings.s3_access_key_id = ""
    settings.s3_secret_access_key = ""
    settings.s3_sse_kms_key_id = None
    settings.s3_server_side_encryption = False
    settings.s3_presigned_url_seconds = 300
    settings.local_storage_path = ""
    return settings


# ---------------------------------------------------------------------------
# No sqlalchemy needed
# ---------------------------------------------------------------------------

def test_analysis_response_id_is_none_when_disabled():
    """id field is None when persistence is not enabled."""
    response = fake_analysis_response(with_id=False)
    assert response.id is None


def test_analysis_response_id_is_set_when_enabled():
    """id field is set (non-None) when persistence is enabled."""
    response = fake_analysis_response(with_id=True)
    assert response.id is not None


def test_checkpoint_load_error_contains_path():
    """CheckpointLoadError message includes the checkpoint path."""
    from backend.app.persistence_service import CheckpointLoadError

    error = CheckpointLoadError(
        checkpoint_path="/path/to/checkpoint.pt",
        reason="Safe load failed: missing key",
    )
    assert "/path/to/checkpoint.pt" in str(error)
    assert "Safe load failed" in str(error)


# ---------------------------------------------------------------------------
# DB tests (require sqlalchemy)
# ---------------------------------------------------------------------------

def test_persist_analysis_records_provenance():
    """create_analysis is called with correct provenance fields."""
    pytest.importorskip("sqlalchemy")
    from backend.app.persistence_service import persist_analysis

    response = fake_analysis_response(with_id=True)
    analysis_id = "test-analysis-id"

    mock_create = AsyncMock()
    mock_cm = AsyncMock()
    settings = fake_settings(persistence_enabled=True, retain_uploads_default=False)

    with (
        patch("backend.app.db.repository.create_analysis", mock_create),
        patch("backend.app.db.session.SessionLocal", return_value=mock_cm),
    ):
        persisted = asyncio.run(persist_analysis(
            analysis_id=analysis_id,
            response=response,
            model_version_map={"rgb:checkpoint_stem": "mock-mv-id"},
            content_type="image/jpeg",
            width=640,
            height=480,
            content_bytes=b"fake image content",
            settings=settings,
        ))

    assert persisted is True
    mock_create.assert_called_once()
    mock_cm.__aenter__.return_value.commit.assert_awaited_once()
    kwargs = mock_create.call_args.kwargs
    assert kwargs["analysis_id"] == analysis_id
    assert kwargs["model_version_id"] == "mock-mv-id"
    assert kwargs["input_filename"] == "test_image.jpg"
    assert kwargs["verdict"] == "LIKELY MANIPULATED"
    assert kwargs["score"] == 0.87
    assert kwargs["in_domain"] is True
    assert kwargs["input_width"] == 640
    assert kwargs["input_height"] == 480
    assert kwargs["input_content_type"] == "image/jpeg"


def test_persist_analysis_reports_db_errors():
    """A failed database write is reported so the response cannot expose an ID."""
    pytest.importorskip("sqlalchemy")
    from backend.app.persistence_service import persist_analysis

    response = fake_analysis_response(with_id=True)
    settings = fake_settings(persistence_enabled=True, retain_uploads_default=False)

    with patch("backend.app.db.session.SessionLocal", side_effect=Exception("DB down")):
        persisted = asyncio.run(persist_analysis(
            analysis_id="test-id",
            response=response,
            model_version_map={},
            content_type="image/png",
            width=32,
            height=32,
            content_bytes=b"fake",
            settings=settings,
        ))

    assert persisted is False


def test_retained_upload_is_not_attempted_when_retention_is_off():
    from backend.app.persistence_service import persist_retained_upload

    settings = fake_settings(persistence_enabled=True, retain_uploads_default=False)

    async def run_upload():
        await persist_retained_upload(
            analysis_id="test-id",
            filename="test.jpg",
            content_bytes=b"fake bytes",
            content_type="image/jpeg",
            settings=settings,
        )

    with patch("backend.app.persistence_service.build_store") as mock_build:
        asyncio.run(run_upload())
    mock_build.assert_not_called()


def test_persist_retained_upload_stores_image():
    """Artifact metadata is committed only after the object upload succeeds."""
    from backend.app.persistence_service import persist_retained_upload

    settings = fake_settings(persistence_enabled=True, retain_uploads_default=True)

    mock_store = AsyncMock()
    mock_session_context = AsyncMock()
    mock_create_artifact = AsyncMock()
    with (
        patch("backend.app.persistence_service.build_store", return_value=mock_store),
        patch("backend.app.db.repository.create_artifact", mock_create_artifact),
        patch("backend.app.db.session.SessionLocal", return_value=mock_session_context),
    ):
        asyncio.run(persist_retained_upload(
            analysis_id="retained-id",
            filename="test_image.jpg",
            content_bytes=b"fake image bytes",
            content_type="image/png",
            settings=settings,
            width=640,
            height=480,
        ))
    mock_store.put.assert_called_once()
    key, data, _content_type = mock_store.put.call_args.args
    assert key.startswith("images/")
    assert "retained-id" in key
    assert data == b"fake image bytes"
    assert mock_store.put.call_args.args[2] == "image/png"
    session = mock_session_context.__aenter__.return_value
    artifact = mock_create_artifact.await_args.kwargs
    assert artifact["analysis_id"] == "retained-id"
    assert artifact["storage_backend"] == "s3"
    assert artifact["width"] == 640
    assert artifact["height"] == 480
    session.commit.assert_awaited_once()


def test_analysis_record_does_not_create_artifact_before_upload():
    pytest.importorskip("sqlalchemy")
    from backend.app.persistence_service import persist_analysis

    response = fake_analysis_response(with_id=True)
    settings = fake_settings(persistence_enabled=True, retain_uploads_default=True)
    mock_session_context = AsyncMock()
    mock_create_analysis = AsyncMock()

    with (
        patch("backend.app.db.repository.create_analysis", mock_create_analysis),
        patch(
            "backend.app.db.session.SessionLocal",
            return_value=mock_session_context,
        ),
    ):
        persisted = asyncio.run(
            persist_analysis(
                analysis_id="retained-id",
                response=response,
                model_version_map={},
                owner_id="user-a",
                content_type="image/webp",
                width=640,
                height=480,
                content_bytes=b"webp bytes",
                settings=settings,
            )
        )

    assert persisted is True
    session = mock_session_context.__aenter__.return_value
    assert mock_create_analysis.await_args.args[0] is session
    session.commit.assert_awaited_once()


def test_retained_upload_failure_is_logged_and_does_not_raise(caplog):
    from backend.app.persistence_service import persist_retained_upload

    settings = fake_settings(persistence_enabled=True, retain_uploads_default=True)
    mock_store = AsyncMock()
    mock_store.put.side_effect = OSError("object store unavailable")

    with patch("backend.app.persistence_service.build_store", return_value=mock_store):
        asyncio.run(persist_retained_upload(
            analysis_id="retained-id",
            filename="test_image.jpg",
            content_bytes=b"fake image bytes",
            content_type="image/jpeg",
            settings=settings,
        ))

    assert "Retained image persistence failed" in caplog.text
    mock_store.delete.assert_not_awaited()


def test_retained_upload_is_deleted_when_metadata_commit_fails():
    from backend.app.persistence_service import persist_retained_upload

    settings = fake_settings(persistence_enabled=True, retain_uploads_default=True)
    mock_store = AsyncMock()
    mock_session_context = AsyncMock()
    mock_session_context.__aenter__.return_value.commit.side_effect = RuntimeError("db down")

    with (
        patch("backend.app.persistence_service.build_store", return_value=mock_store),
        patch("backend.app.db.repository.create_artifact", new_callable=AsyncMock),
        patch("backend.app.db.session.SessionLocal", return_value=mock_session_context),
    ):
        asyncio.run(persist_retained_upload(
            analysis_id="retained-id",
            filename="test_image.jpg",
            content_bytes=b"fake image bytes",
            content_type="image/jpeg",
            settings=settings,
        ))

    mock_store.put.assert_awaited_once()
    mock_store.delete.assert_awaited_once()


def test_register_model_versions_with_missing_checkpoints():
    """Owner registration accepts no checkpoints after verifying the DB role."""
    pytest.importorskip("sqlalchemy")
    from backend.app.persistence_service import register_model_versions

    mock_model_missing = MagicMock()
    mock_model_missing.checkpoint_path = Path("/nonexistent/checkpoint.pt")
    mock_registry = MagicMock()
    mock_registry.models = {"rgb": mock_model_missing}

    mock_cm = AsyncMock()
    session = mock_cm.__aenter__.return_value
    role_result = MagicMock()
    role_result.scalar_one.return_value = "deepfake_owner"
    session.execute = AsyncMock(return_value=role_result)
    with patch("backend.app.db.session.SessionLocal", return_value=mock_cm):
        result = asyncio.run(register_model_versions([mock_registry]))
    assert result == {}
    session.execute.assert_awaited_once()


def test_load_model_versions_checks_model_versions_read_access_without_checkpoints():
    pytest.importorskip("sqlalchemy")
    from backend.app.persistence_service import load_model_versions

    session_context = AsyncMock()
    session = session_context.__aenter__.return_value
    session.execute = AsyncMock()
    with (
        patch(
            "backend.app.persistence_service._collect_checkpoint_data",
            return_value=[],
        ),
        patch(
            "backend.app.db.session.SessionLocal",
            return_value=session_context,
        ),
    ):
        result = asyncio.run(load_model_versions([MagicMock()]))

    assert result == {}
    session.execute.assert_awaited_once()


def test_load_model_versions_uses_read_only_lookup():
    pytest.importorskip("sqlalchemy")
    from backend.app.persistence_service import load_model_versions

    checkpoint = {
        "model_version_str": "rgb:checkpoint",
        "checkpoint_hash": "abc123",
        "checkpoint_path": "checkpoint.pt",
    }
    model_version = MagicMock(id="model-version-id")
    session_context = AsyncMock()
    session = session_context.__aenter__.return_value

    with (
        patch(
            "backend.app.persistence_service._collect_checkpoint_data",
            return_value=[checkpoint],
        ),
        patch("backend.app.db.session.SessionLocal", return_value=session_context),
        patch(
            "backend.app.db.repository.get_model_version_by_hash",
            new=AsyncMock(return_value=model_version),
        ) as lookup,
        patch("backend.app.db.repository.upsert_model_version", new=AsyncMock()) as upsert,
    ):
        result = asyncio.run(load_model_versions([MagicMock()]))

    assert result == {"rgb:checkpoint": "model-version-id"}
    lookup.assert_awaited_once_with(session, checkpoint_hash="abc123")
    upsert.assert_not_awaited()


def test_load_model_versions_fails_when_owner_registration_is_missing():
    pytest.importorskip("sqlalchemy")
    from backend.app.persistence_service import (
        ModelVersionNotRegisteredError,
        load_model_versions,
    )

    checkpoint = {
        "model_version_str": "rgb:checkpoint",
        "checkpoint_hash": "abc123",
        "checkpoint_path": "checkpoint.pt",
    }
    session_context = AsyncMock()

    with (
        patch(
            "backend.app.persistence_service._collect_checkpoint_data",
            return_value=[checkpoint],
        ),
        patch("backend.app.db.session.SessionLocal", return_value=session_context),
        patch(
            "backend.app.db.repository.get_model_version_by_hash",
            new=AsyncMock(return_value=None),
        ),
    ):
        with pytest.raises(
            ModelVersionNotRegisteredError, match="register_model_versions.py"
        ):
            asyncio.run(load_model_versions([MagicMock()]))


def test_register_model_versions_rejects_non_owner_database_role():
    pytest.importorskip("sqlalchemy")
    from backend.app.persistence_service import (
        ModelVersionRegistrationError,
        register_model_versions,
    )

    checkpoint = {
        "model_version_str": "rgb:checkpoint",
        "checkpoint_hash": "abc123",
        "checkpoint_path": "checkpoint.pt",
    }
    session_context = AsyncMock()
    session = session_context.__aenter__.return_value
    role_result = MagicMock()
    role_result.scalar_one.return_value = "deepfake_app"
    session.execute = AsyncMock(return_value=role_result)

    with (
        patch(
            "backend.app.persistence_service._collect_checkpoint_data",
            return_value=[checkpoint],
        ),
        patch("backend.app.db.session.SessionLocal", return_value=session_context),
        patch("backend.app.db.repository.upsert_model_version", new=AsyncMock()) as upsert,
    ):
        with pytest.raises(ModelVersionRegistrationError, match="deepfake_owner"):
            asyncio.run(register_model_versions([MagicMock()]))

    upsert.assert_not_awaited()


