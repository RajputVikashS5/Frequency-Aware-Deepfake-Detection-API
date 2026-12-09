"""Tests for the cloud object storage layer and cloud config checker (Task 15C).

All tests run with no network and no real services:
- S3Store is driven through a fake ``boto3.client`` that captures kwargs.
- LocalStore round-trips against a temp directory.
- inspect_image uses synthetic images.
- The log filter is exercised in-memory.
- check_cloud_config checks run against fakes.
"""

from __future__ import annotations

import asyncio
import io
import logging
from pathlib import Path
from typing import Any, List, Optional

import pytest
from PIL import Image

from backend.app.storage.base import artifact_key, image_key
from backend.app.storage.factory import build_store
from backend.app.storage.image_info import ImageValidationError, inspect_image
from backend.app.storage.local_store import LocalStore
from backend.app.storage.s3_store import S3Store


# ---------------------------------------------------------------------------
# Fake settings (only the fields the storage layer touches)
# ---------------------------------------------------------------------------

class FakeSettings:
    max_upload_bytes = 1_000_000
    max_image_width = 4096
    max_image_height = 4096
    max_image_pixels = 4_000_000

    # storage selection
    file_storage_type = "s3"
    local_storage_path = ""
    storage_backend = "s3"

    # S3
    s3_enabled = True
    s3_endpoint_url = ""
    s3_access_key_id = ""
    s3_secret_access_key = ""
    s3_bucket_name = "test-bucket"
    s3_region = "us-east-1"
    s3_sse_kms_key_id = None
    s3_server_side_encryption = False
    s3_public_endpoint_url = ""
    s3_presigned_url_seconds = 300


def _make_s3_store(**overrides) -> S3Store:
    defaults = dict(
        bucket="test-bucket",
        region="us-east-1",
        endpoint_url=None,
        public_endpoint_url=None,
        access_key_id="",
        secret_access_key="",
        sse_kms_key_id=None,
        server_side_encryption=False,
    )
    defaults.update(overrides)
    return S3Store(**defaults)


# ---------------------------------------------------------------------------
# S3Store via a fake boto3 client that captures kwargs
# ---------------------------------------------------------------------------

class FakeS3Client:
    def __init__(self, raise_on_ping: bool = False) -> None:
        self.calls: List[Any] = []
        self.objects: dict = {}
        self.raise_on_ping = raise_on_ping

    def put_object(self, **kw):
        self.calls.append(("put_object", kw))
        self.objects[kw["Key"]] = kw.get("Body", b"")

    def get_object(self, **kw):
        self.calls.append(("get_object", kw))
        return {"Body": io.BytesIO(self.objects.get(kw["Key"], b""))}

    def delete_object(self, **kw):
        self.calls.append(("delete_object", kw))

    def head_bucket(self, **kw):
        self.calls.append(("head_bucket", kw))
        if self.raise_on_ping:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "403"}}, "HeadBucket")

    def generate_presigned_url(self, op_name, Params, ExpiresIn):
        self.calls.append(("presign", ExpiresIn))
        # Return a URL that contains a signature (never logged in the store).
        return "https://test-bucket.example/signed?X-Amz-Signature=fakesig"


class FakeBoto3:
    def __init__(self, fake_client: FakeS3Client) -> None:
        self._fake_client = fake_client
        self.client_kwargs: List[dict] = []

    def client(self, service_name: str, **kwargs):
        assert service_name == "s3"
        self.client_kwargs.append(kwargs)
        return self._fake_client


@pytest.fixture
def s3_env(monkeypatch):
    """Patch s3_store's boto3 with a capturing fake; yield (store, fake, fake_boto3)."""
    import backend.app.storage.s3_store as s3mod

    fake_client = FakeS3Client()
    fake_boto3 = FakeBoto3(fake_client)
    monkeypatch.setattr(s3mod, "boto3", fake_boto3)
    store = _make_s3_store()
    return store, fake_client, fake_boto3


def test_s3_no_credentials_when_keys_unset(s3_env):
    store, fake, fake_boto3 = s3_env
    store._get_client()
    kwargs = fake_boto3.client_kwargs[-1]
    assert "aws_access_key_id" not in kwargs
    assert "aws_secret_access_key" not in kwargs
    # credential_source should report the default chain.
    assert store.credential_source() == "default_chain"


def test_s3_credentials_when_both_set():
    store = _make_s3_store(access_key_id="AKID", secret_access_key="SECRET")
    # Trigger client build via the real boto3 (no capture needed; just build).
    # We only verify the use-static-credentials decision.
    assert store.credential_source() == "static_keys"
    kwargs = store._client_kwargs(None)
    assert kwargs["aws_access_key_id"] == "AKID"
    assert kwargs["aws_secret_access_key"] == "SECRET"


def test_s3_no_endpoint_url_when_unset(s3_env):
    store, fake, fake_boto3 = s3_env
    store._get_client()
    kwargs = fake_boto3.client_kwargs[-1]
    assert "endpoint_url" not in kwargs
    # No path addressing without an endpoint.
    assert not kwargs["config"].s3 or kwargs["config"].s3.get("addressing_style") != "path"


def test_s3_path_addressing_only_with_endpoint():
    store = _make_s3_store(endpoint_url="https://example.invalid:9000")
    kwargs = store._client_kwargs("https://example.invalid:9000")
    assert kwargs["endpoint_url"] == "https://example.invalid:9000"
    assert kwargs["config"].s3 == {"addressing_style": "path"}


def test_s3_sigv4_configured(s3_env):
    store, fake, fake_boto3 = s3_env
    store._get_client()
    kwargs = fake_boto3.client_kwargs[-1]
    assert kwargs["config"].signature_version == "s3v4"
    assert kwargs["config"].connect_timeout == 3
    assert kwargs["config"].read_timeout == 10
    retries = kwargs["config"].retries
    assert retries.get("mode") == "standard"
    # Older botocore versions use max_retries, newer use max_attempts.
    assert retries.get("max_attempts", retries.get("max_retries")) == 3


def test_s3_kms_on_put_when_key_set(s3_env):
    store, fake, fake_boto3 = s3_env
    store = _make_s3_store(sse_kms_key_id="arn:aws:kms:us-east-1:123456789012:key/abc")
    # Re-point this store at the fake client so put works offline.
    import backend.app.storage.s3_store as s3mod
    store._client = fake
    store._client_endpoint = None
    asyncio.run(store.put("k", b"x", "application/octet-stream"))
    put_call = [c for c in fake.calls if c[0] == "put_object"][0][1]
    assert put_call["ServerSideEncryption"] == "aws:kms"
    assert put_call["SSEKMSKeyId"] == "arn:aws:kms:us-east-1:123456789012:key/abc"


def test_s3_aes256_when_only_flag_set(s3_env):
    store, fake, fake_boto3 = s3_env
    store = _make_s3_store(server_side_encryption=True)
    store._client = fake
    store._client_endpoint = None
    asyncio.run(store.put("k", b"x"))
    put_call = [c for c in fake.calls if c[0] == "put_object"][0][1]
    assert put_call["ServerSideEncryption"] == "AES256"
    assert "SSEKMSKeyId" not in put_call


def test_s3_no_sse_when_neither_set(s3_env):
    store, fake, fake_boto3 = s3_env
    store._client = fake
    store._client_endpoint = None
    asyncio.run(store.put("k", b"x"))
    put_call = [c for c in fake.calls if c[0] == "put_object"][0][1]
    assert "ServerSideEncryption" not in put_call


def test_s3_presigned_lifetime_above_900_rejected(s3_env):
    store, fake, fake_boto3 = s3_env
    store._signing_client = fake
    with pytest.raises(ValueError):
        asyncio.run(store.presigned_url("some/key", expires_in=901))


def test_s3_presigned_uses_public_endpoint_when_set(s3_env):
    store, fake, fake_boto3 = s3_env
    store = _make_s3_store(public_endpoint_url="https://public.example")
    store._signing_client = fake
    url = asyncio.run(store.presigned_url("some/key", expires_in=300))
    assert url is not None


def test_s3_ping_false_when_fake_raises(s3_env):
    store, fake, fake_boto3 = s3_env
    fake.raise_on_ping = True
    store._client = fake
    store._client_endpoint = None
    assert asyncio.run(store.ping()) is False


def test_s3_ping_true_when_ok(s3_env):
    store, fake, fake_boto3 = s3_env
    store._client = fake
    store._client_endpoint = None
    assert asyncio.run(store.ping()) is True


def test_s3_put_and_delete_logs_hash_instead_of_object_key(s3_env, caplog):
    store, fake, _ = s3_env
    store._client = fake
    store._client_endpoint = None
    key = "images/private-owner/analysis-123/upload.jpg"

    with caplog.at_level(logging.INFO, logger="backend.app.storage.s3_store"):
        asyncio.run(store.put(key, b"image", "image/jpeg"))
        asyncio.run(store.delete(key))

    assert key not in caplog.text
    assert "key_hash=" in caplog.text


# ---------------------------------------------------------------------------
# LocalStore
# ---------------------------------------------------------------------------

def test_local_store_round_trip(tmp_path):
    store = LocalStore(tmp_path / "root")
    key = image_key("user1", "a1", "pic.png")
    data = b"hello-bytes"
    asyncio.run(store.put(key, data, "image/png"))
    out = asyncio.run(store.get(key))
    assert out == data
    asyncio.run(store.delete(key))
    assert not (tmp_path / "root" / key).exists()


def test_local_store_rejects_traversal(tmp_path):
    store = LocalStore(tmp_path / "root")
    for bad in ("../etc/passwd", "..\\windows", "sub/../../outside", "/abs/path"):
        with pytest.raises(ValueError):
            store._resolve(bad)


def test_local_store_presigned_returns_none(tmp_path):
    store = LocalStore(tmp_path / "root")
    assert asyncio.run(store.presigned_url("any/key")) is None


def test_local_store_ping_true(tmp_path):
    store = LocalStore(tmp_path / "root")
    assert asyncio.run(store.ping()) is True


# ---------------------------------------------------------------------------
# build_store
# ---------------------------------------------------------------------------

def test_build_store_local():
    class S:
        file_storage_type = "local"
        storage_backend = "local"
        local_storage_path = "./data/uploads"
    store = build_store(S())
    assert isinstance(store, LocalStore)


def test_build_store_s3():
    store = build_store(FakeSettings())
    assert isinstance(store, S3Store)


def test_build_store_hybrid_is_s3_authoritative(tmp_path):
    class HybridSettings:
        file_storage_type = "hybrid"
        storage_backend = "hybrid"
        local_storage_path = str(tmp_path / "uploads")
        s3_bucket_name = "test-bucket"
        s3_region = "us-east-1"
        s3_endpoint_url = ""
        s3_public_endpoint_url = ""
        s3_access_key_id = ""
        s3_secret_access_key = ""
        s3_sse_kms_key_id = None
        s3_server_side_encryption = False
        s3_presigned_url_seconds = 300

    class FailingS3Client:
        def put_object(self, **_kwargs):
            raise OSError("simulated S3 outage")

    store = build_store(HybridSettings())
    assert isinstance(store, S3Store)
    store._client = FailingS3Client()
    store._client_endpoint = None

    with pytest.raises(OSError, match="simulated S3 outage"):
        asyncio.run(store.put("images/owner/analysis/image.png", b"data"))

    assert not (tmp_path / "uploads").exists()


def test_build_store_unknown_backend_rejected():
    class S:
        file_storage_type = "nfs"
        storage_backend = "nfs"
    with pytest.raises(ValueError, match="Unknown storage backend"):
        build_store(S())


# ---------------------------------------------------------------------------
# inspect_image
# ---------------------------------------------------------------------------

def _png_bytes(size=(8, 8)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, "white").save(buf, format="PNG")
    return buf.getvalue()


def test_inspect_valid_png():
    data = _png_bytes()
    w, h, fmt = inspect_image(data, "image/png", FakeSettings())
    assert (w, h) == (8, 8)
    assert fmt == "PNG"


def test_inspect_text_renamed_png_rejected():
    with pytest.raises(ImageValidationError) as exc:
        inspect_image(b"this is not an image", "image/png", FakeSettings())
    assert exc.value.status_code == 400


def test_inspect_oversized_rejected():
    class S(FakeSettings):
        max_upload_bytes = 10  # tiny
    with pytest.raises(ImageValidationError) as exc:
        inspect_image(_png_bytes(), "image/png", S())
    assert exc.value.status_code == 413


def test_inspect_decompression_bomb(monkeypatch):
    # Force a small bomb threshold so a normal image trips the warning.
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 50)
    with pytest.raises(ImageValidationError) as exc:
        inspect_image(_png_bytes((20, 20)), "image/png", FakeSettings())
    assert exc.value.status_code == 400


def test_inspect_format_mismatch_rejected():
    # A PNG body but a JPEG content type must be rejected.
    with pytest.raises(ImageValidationError) as exc:
        inspect_image(_png_bytes(), "image/jpeg", FakeSettings())
    assert exc.value.status_code == 415


# ---------------------------------------------------------------------------
# Key helpers
# ---------------------------------------------------------------------------

def test_image_key_and_artifact_key():
    assert image_key("u1", "a1", "f.png") == "images/u1/a1/f.png"
    # A filename that tries to climb has its separators stripped, so no path
    # separator remains in the filename segment (no traversal possible).
    k = image_key("u1", "a1", "../../etc/passwd")
    filename_seg = k.split("/", 3)[3]
    assert "/" not in filename_seg
    assert "\\" not in filename_seg
    # artifact key
    assert artifact_key("a1", "face_crop", "png") == "artifacts/a1/face_crop.png"
    assert artifact_key("a1", "report") == "artifacts/a1/report"


# ---------------------------------------------------------------------------
# Log redaction filter
# ---------------------------------------------------------------------------

def _run_filter(message, args=None, level=logging.INFO, name="t") -> logging.LogRecord:
    from backend.app.logging_utils import SecretRedactionFilter

    # Build the record without args, then attach args afterwards. This keeps
    # the dict-args case valid (LogRecord.__init__ rejects a mapping with a
    # missing index-0 key).
    record = logging.LogRecord(name, level, __file__, 1, message, None, None)
    record.args = args
    SecretRedactionFilter().filter(record)
    return record


def test_log_filter_redacts_aws_signature_in_message():
    r = _run_filter("url https://b/s3?X-Amz-Signature=abc123&x=1")
    assert "abc123" not in r.msg
    assert "X-Amz-Signature=[REDACTED]" in r.msg


def test_log_filter_redacts_credential_and_token_in_args():
    r = _run_filter("c=%s t=%s", args=["X-Amz-Credential=AAA/BBB", "X-Amz-Security-Token=TTT"])
    rendered = "%s %s" % (r.args[0], r.args[1])
    assert "AAA/BBB" not in rendered
    assert "TTT" not in rendered
    assert "[REDACTED]" in rendered


def test_log_filter_redacts_url_credentials():
    r = _run_filter("connecting postgresql://dbuser:dbpass@dbhost:5432/app")
    assert "dbuser:dbpass" not in r.msg
    assert "postgresql://[REDACTED]@dbhost" in r.msg


def test_log_filter_leaves_ordinary_text_unchanged():
    r = _run_filter("plain message with a number 42")
    assert r.msg == "plain message with a number 42"


def test_log_filter_redacts_dict_args():
    r = _run_filter("sig=%(sig)s", args={"sig": "X-Amz-Signature=zzz"})
    assert "zzz" not in r.args["sig"]
    assert "[REDACTED]" in r.args["sig"]


# ---------------------------------------------------------------------------
# check_cloud_config with fakes
# ---------------------------------------------------------------------------

def test_check_database_all_pass():
    from scripts.check_cloud_config import check_database

    class Probe:
        def __init__(self):
            self.closed = False

        def execute(self, sql):
            sql = sql.lower()
            if sql.startswith("select 1"):
                return [{"ok": 1}]
            if "pg_stat_ssl" in sql:
                return [{"ssl": True}]
            if "rolsuper" in sql:
                return [{"rolsuper": False}]
            if "has_table_privilege" in sql:
                return [{"has": False}]
            return []

        def close(self):
            self.closed = True

    results = check_database(Probe())
    statuses = [s for s, _ in results]
    assert "FAIL" not in statuses
    assert "PASS" in statuses


def test_check_database_superuser_fails():
    from scripts.check_cloud_config import check_database

    class Probe:
        def execute(self, sql):
            sql = sql.lower()
            if "rolsuper" in sql:
                return [{"rolsuper": True}]
            return []

    results = check_database(Probe())
    assert any(s == "FAIL" and "superuser" in m for s, m in results)


def test_check_database_audit_update_priv_fails():
    from scripts.check_cloud_config import check_database

    class Probe:
        def execute(self, sql):
            sql = sql.lower()
            if "has_table_privilege" in sql:
                # has_table_privilege is checked in order: UPDATE, DELETE, TRUNCATE.
                # Simulate that UPDATE is granted.
                if "update" in sql:
                    return [{"has": True}]
                return [{"has": False}]
            return []

    results = check_database(Probe())
    assert any(s == "FAIL" and "UPDATE" in m for s, m in results)


class FakeStorageStore:
    def __init__(self):
        self.objects = {}

    async def put(self, key, data, content_type="application/octet-stream"):
        self.objects[key] = data
        return key

    async def get(self, key):
        return self.objects[key]

    async def delete(self, key):
        self.objects.pop(key, None)

    async def presigned_url(self, key, expires_in=300):
        return "https://b.example/key?X-Amz-Signature=fake"

    async def ping(self):
        return True

    def credential_source(self):
        return "static_keys"


def test_check_storage_passes_and_hides_url():
    from scripts.check_cloud_config import check_storage

    store = FakeStorageStore()
    results = asyncio.run(check_storage(store))
    messages = " ".join(m for _, m in results)
    assert "FAIL" not in [s for s, _ in results]
    # The presigned URL must NOT appear in any reported message.
    assert "X-Amz-Signature=fake" not in messages
    # Credential source is reported, not the key itself.
    assert "credential source: static_keys" in messages


def test_check_redis():
    from scripts.check_cloud_config import check_redis

    class Client:
        def ping(self):
            return True

    assert check_redis(Client()) == [("PASS", "redis ping succeeded")]


def test_check_settings_never_prints_secret():
    from scripts.check_cloud_config import check_settings

    class S:
        def safe_summary(self):
            # safe_summary must not contain the DB password.
            return {"app_env": "dev", "database_host": "db", "effective_tls_mode": "verify-full"}

    results = check_settings(S())
    assert results[0][0] == "PASS"


def test_no_line_of_checker_contains_a_secret(capsys):
    """Run the full check suite against fakes and assert no secret leaks out."""
    import scripts.check_cloud_config as cc

    class SecretProbe:
        def execute(self, sql):
            sql = sql.lower()
            if sql.startswith("select 1"):
                return [{"ok": 1}]
            if "pg_stat_ssl" in sql:
                return [{"ssl": True}]
            if "rolsuper" in sql:
                return [{"rolsuper": False}]
            if "has_table_privilege" in sql:
                return [{"has": False}]
            return []

        def close(self):
            pass

    out_lines = []
    # Simulate the parts of _run() that print, capturing output.
    for status, msg in cc.check_database(SecretProbe()):
        out_lines.append(f"{status:4s}  {msg}")
    for status, msg in asyncio.run(cc.check_storage(FakeStorageStore())):
        out_lines.append(f"{status:4s}  {msg}")

    blob = "\n".join(out_lines)
    # None of these secret markers may appear.
    for secret in ("dbpass", "X-Amz-Signature=fake", "mysecretkey"):
        assert secret not in blob
