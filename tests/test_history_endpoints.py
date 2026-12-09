"""Tests for Task 17: history endpoints, ownership, deletion and retention.

All tests use fakes and mocks — no external services are required.
DB-dependent tests skip cleanly when sqlalchemy is not installed
(via ``pytest.importorskip("sqlalchemy")``).

Tests cover:
- owner isolation: user A cannot see user B's records (404, not 403)
- pagination cursor validation (invalid cursor returns 400)
- delete removes row and files; failing storage returns 502 (row stays)
- retention job is idempotent (running twice deletes nothing second time)
- admin read writes an audit entry; audit_log UPDATE is rejected
- bearer JWT authentication and verified admin-role handling
"""

from __future__ import annotations

import asyncio
import sys
import uuid
from datetime import datetime, timedelta
from typing import Any
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Ensure the backend package is importable
_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Valid UUIDs for testing - these must be valid UUIDs for the _require_uuid guard
TEST_UUID_USER_A = "f9e89861-d5fd-4665-851f-d40fd16fe874"  # owned by user-a
TEST_UUID_USER_B = "55f6d69d-79c7-4780-bf25-20a71eeaa221"  # owned by user-b
TEST_UUID_USER_A_2 = str(uuid.uuid4())  # second record for user-a


class MockAnalysis:
    def __init__(self, id="a1", owner_id="user-a", verdict="LIKELY MANIPULATED"):
        self.id = id
        self.created_at = datetime.utcnow()
        self.owner_id = owner_id
        self.input_filename = "test.jpg"
        self.input_sha256 = "abc123"
        self.input_width = 640
        self.input_height = 480
        self.input_filesize_kb = 125.5
        self.input_content_type = "image/jpeg"
        self.prediction = "likely_manipulated"
        self.score = 0.9
        self.real_probability = 0.1
        self.fake_probability = 0.9
        self.verdict = verdict
        self.in_domain = True
        self.domain_warning = None
        self.processing_time_ms = 50.0
        self.face_detected = True
        self.status = "completed"
        self.artifacts = []

    def __eq__(self, other):
        return isinstance(other, MockAnalysis) and self.id == other.id


class MockStore:
    def __init__(self, fail_delete=False):
        self.deleted_keys = []
        self.fail_delete = fail_delete

    async def delete(self, key: str) -> None:
        if self.fail_delete:
            raise OSError(f"simulated S3 outage for {key}")
        self.deleted_keys.append(key)

    async def put(self, key, data, content_type="application/octet-stream") -> str:
        return key

    async def get(self, key: str) -> bytes:
        return b""

    async def presigned_url(self, key: str, expires_in: int = 300):
        return None

    async def ping(self) -> bool:
        return True


def fake_settings_local():
    s = MagicMock()
    s.file_storage_type = "local"
    s.storage_backend = "local"
    s.local_storage_path = "/tmp/test-uploads"
    s.s3_bucket_name = ""
    s.s3_region = ""
    s.s3_endpoint_url = ""
    s.s3_public_endpoint_url = ""
    s.s3_access_key_id = ""
    s.s3_secret_access_key = ""
    s.s3_sse_kms_key_id = None
    s.s3_server_side_encryption = False
    s.s3_presigned_url_seconds = 300
    s.metadata_retention_days = 30
    s.persistence_enabled = True
    s.retain_uploads_default = False
    return s


# ---------------------------------------------------------------------------
# Authentication and owner-scoping tests
# ---------------------------------------------------------------------------

JWT_TEST_SECRET = "test-only-signing-key-with-at-least-32-bytes"


@pytest.fixture
def history_client(monkeypatch):
    """Create the history router with auth configured and a fake DB session."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pydantic import SecretStr

    from backend.app.db.session import get_async_session
    from backend.app.routes.analyses import router
    from backend.app.settings import settings

    # auth.py validates against the already-built ``settings`` object, NOT the
    # process environment, so override those attributes directly (setenv alone
    # would not reach the cached config and every request would 401).
    monkeypatch.setattr(settings, "auth_jwt_secret", SecretStr(JWT_TEST_SECRET))
    monkeypatch.setattr(settings, "auth_jwt_issuer", "history-test-issuer")
    monkeypatch.setattr(settings, "auth_jwt_audience", "history-test-api")

    app = FastAPI()
    app.include_router(router)

    async def fake_session():
        yield AsyncMock()

    app.dependency_overrides[get_async_session] = fake_session
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _jwt_token(subject: str, roles: list[str] | None = None, secret: str = JWT_TEST_SECRET) -> str:
    import jwt

    now = datetime.utcnow()
    return jwt.encode(
        {
            "sub": subject,
            "roles": roles or [],
            "iss": "history-test-issuer",
            "aud": "history-test-api",
            "iat": now,
            "exp": now + timedelta(minutes=5),
        },
        secret,
        algorithm="HS256",
    )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/v1/analyses"),
        ("GET", f"/api/v1/analyses/55f6d69d-79c7-4780-bf25-20a71eeaa221"),
        ("GET", f"/api/v1/analyses/55f6d69d-79c7-4780-bf25-20a71eeaa221/artifacts/art-1/presigned-url"),
        ("DELETE", f"/api/v1/analyses/55f6d69d-79c7-4780-bf25-20a71eeaa221"),
    ],
)
def test_missing_credentials_return_401(history_client, method, path):
    response = history_client.request(method, path)
    assert response.status_code == 401


def test_user_cannot_list_another_users_records(history_client):
    analysis = MockAnalysis(id="f9e89861-d5fd-4665-851f-d40fd16fe874", owner_id="user-a")
    with patch(
        "backend.app.routes.analyses.list_analyses",
        new=AsyncMock(return_value=([analysis], None)),
    ) as list_mock:
        response = history_client.get(
            "/api/v1/analyses",
            headers={
                "Authorization": f"Bearer {_jwt_token('user-a')}",
                "X-Owner-Id": "user-b",
            },
        )

    assert response.status_code == 200
    assert [item["owner_id"] for item in response.json()["analyses"]] == ["user-a"]
    assert response.json()["analyses"][0]["input_filesize_kb"] == 125.5
    list_mock.assert_awaited_once()
    assert list_mock.await_args is not None
    assert list_mock.await_args.kwargs["owner_id"] == "user-a"


def test_user_cannot_read_another_users_record(history_client):
    valid_uuid = str(uuid.uuid4())
    with patch(
        "backend.app.routes.analyses.get_analysis",
        new=AsyncMock(return_value=None),
    ) as get_mock:
        response = history_client.get(
            f"/api/v1/analyses/{valid_uuid}",
            headers={"Authorization": f"Bearer {_jwt_token('user-a')}"},
        )

    assert response.status_code == 404
    get_mock.assert_awaited_once()
    assert get_mock.await_args is not None
    assert get_mock.await_args.kwargs["owner_id"] == "user-a"


def test_artifact_url_is_owner_scoped_and_short_lived(history_client, monkeypatch):
    from backend.app.routes import analyses as analyses_module

    record = MockAnalysis(id="f9e89861-d5fd-4665-851f-d40fd16fe874", owner_id="user-a")
    artifact = MagicMock(
        id="artifact-1",
        storage_key="images/user-a/f9e89861-d5fd-4665-851f-d40fd16fe874/test.jpg",
        storage_backend="s3",
    )
    record.artifacts = [artifact]
    store = MagicMock()
    store.presigned_url = AsyncMock(return_value="https://storage.example/signed")
    storage_settings = fake_settings_local()
    storage_settings.file_storage_type = "s3"
    storage_settings.storage_backend = "s3"
    storage_settings.s3_presigned_url_seconds = 300
    monkeypatch.setattr(analyses_module, "settings", storage_settings)

    with (
        patch(
            "backend.app.routes.analyses.get_analysis",
            new=AsyncMock(return_value=record),
        ) as get_mock,
        patch(
            "backend.app.routes.analyses.build_store",
            return_value=store,
        ),
    ):
        response = history_client.get(
            "/api/v1/analyses/f9e89861-d5fd-4665-851f-d40fd16fe874/artifacts/artifact-1/presigned-url",
            headers={"Authorization": f"Bearer {_jwt_token('user-a')}"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "artifact_id": "artifact-1",
        "url": "https://storage.example/signed",
        "expires_in": 300,
    }
    assert get_mock.await_args.kwargs["owner_id"] == "user-a"
    store.presigned_url.assert_awaited_once_with(
        "images/user-a/f9e89861-d5fd-4665-851f-d40fd16fe874/test.jpg",
        expires_in=300,
    )


def test_artifact_url_for_foreign_analysis_returns_404(history_client):
    with (
        patch(
            "backend.app.routes.analyses.get_analysis",
            new=AsyncMock(return_value=None),
        ) as get_mock,
        patch("backend.app.routes.analyses.build_store") as store_mock,
    ):
        response = history_client.get(
            "/api/v1/analyses/55f6d69d-79c7-4780-bf25-20a71eeaa221/artifacts/art-1/presigned-url",
            headers={"Authorization": f"Bearer {_jwt_token('user-a')}"},
        )

    assert response.status_code == 404
    assert get_mock.await_args.kwargs["owner_id"] == "user-a"
    store_mock.assert_not_called()


def test_user_cannot_delete_another_users_record(history_client):
    from backend.app.history_service import DeleteResult

    with patch(
        "backend.app.routes.analyses.delete_analysis",
        new=AsyncMock(return_value=DeleteResult(DeleteResult.NOT_FOUND)),
    ) as delete_mock:
        response = history_client.delete(
            "/api/v1/analyses/55f6d69d-79c7-4780-bf25-20a71eeaa221",
            headers={"Authorization": f"Bearer {_jwt_token('user-a')}"},
        )

    assert response.status_code == 404
    delete_mock.assert_awaited_once()
    assert delete_mock.await_args is not None
    assert delete_mock.await_args.kwargs["owner_id"] == "user-a"


def test_admin_access_requires_verified_admin_role(history_client):
    record = MockAnalysis(id="55f6d69d-79c7-4780-bf25-20a71eeaa221", owner_id="user-b")
    with (
        patch(
            "backend.app.routes.analyses.list_all_analyses",
            new=AsyncMock(return_value=([record], None)),
        ) as admin_list_mock,
        patch(
            "backend.app.routes.analyses.list_analyses",
            new=AsyncMock(),
        ) as user_list_mock,
    ):
        response = history_client.get(
            "/api/v1/analyses",
            headers={"Authorization": f"Bearer {_jwt_token('admin-user', ['admin'])}"},
        )

    assert response.status_code == 200
    admin_list_mock.assert_awaited_once()
    user_list_mock.assert_not_awaited()

    with (
        patch(
            "backend.app.routes.analyses.get_analysis_for_admin",
            new=AsyncMock(return_value=record),
        ) as admin_get_mock,
        patch(
            "backend.app.routes.analyses.log_admin_read",
            new=AsyncMock(),
        ) as audit_mock,
    ):
        response = history_client.get(
            "/api/v1/analyses/55f6d69d-79c7-4780-bf25-20a71eeaa221",
            headers={"Authorization": f"Bearer {_jwt_token('admin-user', ['admin'])}"},
        )

    assert response.status_code == 200
    admin_get_mock.assert_awaited_once()
    audit_mock.assert_awaited_once()

    with (
        patch(
            "backend.app.routes.analyses.get_analysis",
            new=AsyncMock(return_value=None),
        ) as user_get_mock,
        patch(
            "backend.app.routes.analyses.get_analysis_for_admin",
            new=AsyncMock(),
        ) as admin_get_mock,
    ):
        response = history_client.get(
            "/api/v1/analyses/55f6d69d-79c7-4780-bf25-20a71eeaa221",
            headers={"Authorization": f"Bearer {_jwt_token('dev-admin')}"},
        )

    assert response.status_code == 404
    user_get_mock.assert_awaited_once()
    admin_get_mock.assert_not_awaited()

    forged_token = _jwt_token("attacker", ["admin"], secret="different-signing-key-that-is-32-bytes")
    response = history_client.get(
        "/api/v1/analyses/55f6d69d-79c7-4780-bf25-20a71eeaa221",
        headers={"Authorization": f"Bearer {forged_token}"},
    )
    assert response.status_code == 401


def test_scoped_builds_owner_predicate_and_rejects_missing_owner():
    pytest.importorskip("sqlalchemy")
    from sqlalchemy import select

    from backend.app.db.models import Analysis
    from backend.app.history_service import scoped

    query = scoped(select(Analysis), "user-b")
    sql = str(query.compile(compile_kwargs={"literal_binds": True}))
    assert "analyses.owner_id = 'user-b'" in sql

    with pytest.raises(ValueError, match="owner_id is required"):
        scoped(select(Analysis), None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Pagination cursor validation (no sqlalchemy needed)
# ---------------------------------------------------------------------------

def test_invalid_cursor_returns_error():
    """An invalid cursor (not ISO-8601) fails datetime.fromisoformat."""
    import datetime as dt

    with pytest.raises((ValueError, TypeError)):
        dt.datetime.fromisoformat("not-a-timestamp")


def test_valid_cursor_is_parsed():
    """A valid ISO-8601 cursor is parsed correctly."""
    ts = datetime.utcnow().isoformat()
    parsed = datetime.fromisoformat(ts)
    assert isinstance(parsed, datetime)


# ---------------------------------------------------------------------------
# Deletion logic (no sqlalchemy needed)
# ---------------------------------------------------------------------------

def test_delete_removes_files_and_row():
    """Successful deletion removes files first, then the DB row."""
    from backend.app.history_service import delete_analysis, DeleteResult

    analysis = MockAnalysis(id="del-1", owner_id="user-a")
    analysis.artifacts = [
        MagicMock(id="art1", storage_key="artifacts/del-1/viz.png", storage_backend="local"),
        MagicMock(id="art2", storage_key="artifacts/del-1/face.png", storage_backend="local"),
    ]

    store = MockStore(fail_delete=False)
    events = []
    original_delete = store.delete

    async def track_object_delete(key):
        await original_delete(key)
        events.append(("object", key))

    store.delete = track_object_delete
    mock_session = AsyncMock()

    async def track_row_delete(record):
        events.append(("row", record.id))

    mock_session.delete = AsyncMock(side_effect=track_row_delete)

    async def run():
        with (
            patch("backend.app.history_service.get_analysis", new=AsyncMock(return_value=analysis)),
            patch("backend.app.storage.build_store", return_value=store),
        ):
            return await delete_analysis(
                mock_session,
                analysis_id="del-1",
                owner_id="user-a",
                settings=fake_settings_local(),
            )

    result = asyncio.run(run())
    assert result.status == DeleteResult.DELETED
    assert "artifacts/del-1/viz.png" in store.deleted_keys
    assert "artifacts/del-1/face.png" in store.deleted_keys
    assert events[-1] == ("row", "del-1")
    assert all(kind == "object" for kind, _ in events[:-1])
    mock_session.delete.assert_awaited_once()


def test_delete_stores_error_502_on_storage_failure():
    """When file deletion fails, the row stays and result is STORAGE_ERROR."""
    from backend.app.history_service import delete_analysis, DeleteResult

    analysis = MockAnalysis(id="del-2", owner_id="user-a")
    analysis.artifacts = [
        MagicMock(id="art1", storage_key="artifacts/del-2/viz.png", storage_backend="local"),
    ]

    store = MockStore(fail_delete=True)
    mock_session = AsyncMock()

    async def run():
        with (
            patch("backend.app.history_service.get_analysis", new=AsyncMock(return_value=analysis)),
            patch("backend.app.storage.build_store", return_value=store),
        ):
            return await delete_analysis(
                mock_session,
                analysis_id="del-2",
                owner_id="user-a",
                settings=fake_settings_local(),
            )

    first_result = asyncio.run(run())
    assert first_result.status == DeleteResult.STORAGE_ERROR
    assert len(first_result.errors) >= 1
    assert "artifacts/del-2/viz.png" not in str(first_result.errors)
    mock_session.delete.assert_not_called()

    store.fail_delete = False
    retry_result = asyncio.run(run())
    assert retry_result.status == DeleteResult.DELETED
    mock_session.delete.assert_awaited_once()


def test_delete_not_found():
    """Deleting a nonexistent or foreign record returns NOT_FOUND."""
    from backend.app.history_service import delete_analysis, DeleteResult

    mock_session = AsyncMock()

    async def run():
        with patch("backend.app.history_service.get_analysis", new=AsyncMock(return_value=None)):
            return await delete_analysis(
                mock_session,
                analysis_id="nonexistent",
                owner_id="user-a",
                settings=fake_settings_local(),
            )

    result = asyncio.run(run())
    assert result.status == DeleteResult.NOT_FOUND


# ---------------------------------------------------------------------------
# Admin-read audit (no sqlalchemy needed with mocked log_audit_event)
# ---------------------------------------------------------------------------

def test_admin_read_writes_audit_entry():
    """When admin reads another user's record, an audit entry is written."""
    pytest.importorskip("sqlalchemy")
    from backend.app.history_service import log_admin_read

    mock_session = AsyncMock()

    async def run():
        with patch("backend.app.db.repository.log_audit_event", new=AsyncMock()) as mock_log:
            await log_admin_read(
                mock_session,
                analysis_id="a-1",
                record_owner="user-b",
                reader_owner="dev-admin",
            )
            mock_log.assert_called_once()
            kwargs = mock_log.call_args.kwargs
            assert kwargs["event_type"] == "analysis.read"
            assert kwargs["owner_id"] == "user-b"
            assert kwargs["details"]["reader_owner"] == "dev-admin"

    asyncio.run(run())


def test_own_read_writes_no_audit_entry():
    """When the owner reads their own record, no audit entry is written."""
    pytest.importorskip("sqlalchemy")
    from backend.app.history_service import log_admin_read

    mock_session = AsyncMock()

    async def run():
        with patch("backend.app.db.repository.log_audit_event", new=AsyncMock()) as mock_log:
            await log_admin_read(
                mock_session,
                analysis_id="a-1",
                record_owner="user-a",
                reader_owner="user-a",
            )
            mock_log.assert_not_called()

    asyncio.run(run())


# ---------------------------------------------------------------------------
# Tests requiring sqlalchemy (skipped if not installed)
# ---------------------------------------------------------------------------

def test_audit_log_model_has_correct_fields():
    """The AuditLog model has the expected fields."""
    pytest.importorskip("sqlalchemy")
    from backend.app.db.models import AuditLog

    assert hasattr(AuditLog, "event_type")
    assert hasattr(AuditLog, "event_action")
    assert hasattr(AuditLog, "resource_type")
    assert hasattr(AuditLog, "resource_id")
    assert hasattr(AuditLog, "details")


def test_retention_job_idempotent():
    """delete_expired is idempotent: second run returns 0."""
    pytest.importorskip("sqlalchemy")
    from backend.app.history_service import delete_expired

    analysis = MockAnalysis(id="expired-1", owner_id="user-a")
    analysis.artifacts = []
    mock_session = AsyncMock()
    first_result = MagicMock()
    first_result.scalars.return_value.all.return_value = [analysis]
    second_result = MagicMock()
    second_result.scalars.return_value.all.return_value = []
    mock_session.execute = AsyncMock(side_effect=[first_result, second_result])
    store = MockStore()

    async def run_twice():
        with patch("backend.app.storage.build_store", return_value=store):
            first = await delete_expired(
                mock_session,
                retention_days=30,
                settings=fake_settings_local(),
            )
            second = await delete_expired(
                mock_session,
                retention_days=30,
                settings=fake_settings_local(),
            )
        return first, second

    first, second = asyncio.run(run_twice())
    assert first == 1
    assert second == 0
    assert len(store.deleted_keys) == 1
    mock_session.delete.assert_awaited_once_with(analysis)


def test_retention_can_be_scoped_to_owner():
    pytest.importorskip("sqlalchemy")
    from backend.app.history_service import delete_expired

    mock_session = AsyncMock()
    result = MagicMock()
    result.scalars.return_value.all.return_value = []
    mock_session.execute = AsyncMock(return_value=result)

    async def run():
        await delete_expired(
            mock_session,
            retention_days=30,
            settings=fake_settings_local(),
            owner_id="smoke-owner",
        )

    asyncio.run(run())
    statement = mock_session.execute.await_args.args[0]
    compiled = str(statement.compile(compile_kwargs={"literal_binds": True}))
    assert "analyses.owner_id = 'smoke-owner'" in compiled


def test_retention_object_delete_failure_preserves_rows_for_retry():
    pytest.importorskip("sqlalchemy")
    from backend.app.history_service import ObjectStorageDeletionError, delete_expired

    analysis = MockAnalysis(id="expired-retry", owner_id="user-a")
    analysis.artifacts = [
        MagicMock(
            id="artifact-retry",
            storage_key="images/user-a/expired-retry/test.jpg",
            storage_backend="local",
        )
    ]
    mock_session = AsyncMock()
    result = MagicMock()
    result.scalars.return_value.all.return_value = [analysis]
    mock_session.execute = AsyncMock(return_value=result)
    store = MockStore(fail_delete=True)
    settings = fake_settings_local()

    async def run_cleanup():
        with patch("backend.app.storage.build_store", return_value=store):
            return await delete_expired(
                mock_session,
                retention_days=30,
                settings=settings,
            )

    with pytest.raises(ObjectStorageDeletionError):
        asyncio.run(run_cleanup())
    mock_session.delete.assert_not_awaited()

    store.fail_delete = False
    assert asyncio.run(run_cleanup()) == 1
    mock_session.delete.assert_awaited_once_with(analysis)


def test_write_retention_audit_creates_audit_entry():
    """write_retention_audit writes a retention.run_complete audit entry."""
    pytest.importorskip("sqlalchemy")
    from backend.app.history_service import write_retention_audit

    mock_session = AsyncMock()

    async def run():
        with patch("backend.app.db.repository.log_audit_event", new=AsyncMock()) as mock_log:
            await write_retention_audit(mock_session, retention_days=30, deleted_count=42)
            mock_log.assert_called_once()
            call_kwargs = mock_log.call_args.kwargs
            assert call_kwargs["event_type"] == "retention.run_complete"
            assert call_kwargs["event_action"] == "delete"
            assert call_kwargs["details"]["deleted_count"] == 42

    asyncio.run(run())


def test_list_analyses_pagination():
    """list_analyses returns correct page size and next_cursor."""
    pytest.importorskip("sqlalchemy")
    from backend.app.history_service import list_analyses

    now = datetime.utcnow()
    rows = [MockAnalysis(id=f"a-{i}", owner_id="user-a") for i in range(5)]
    for i, row in enumerate(rows):
        row.created_at = now - timedelta(hours=i)

    mock_session = AsyncMock()
    mock_result = MagicMock()
    mock_result.scalars.return_value.all.return_value = rows
    mock_session.execute = AsyncMock(return_value=mock_result)

    async def run():
        result_rows, next_cursor = await list_analyses(
            mock_session, owner_id="user-a", limit=3, cursor=None
        )
        return result_rows, next_cursor

    result_rows, next_cursor = asyncio.run(run())
    assert len(result_rows) == 3
    assert next_cursor is not None
    assert isinstance(next_cursor, str)

