import hashlib
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from backend.app.config import Settings
from backend.app.r2 import (
    R2ArtifactStore,
    R2IntegrityError,
    R2ObjectCollisionError,
)


def _config():
    return Settings(
        r2_enabled=True,
        r2_account_id="test-account",
        r2_bucket="test-bucket",
        r2_access_key_id="test-access",
        r2_secret_access_key="test-secret",
        r2_endpoint_url="https://test-account.r2.cloudflarestorage.com",
    )


def _not_found():
    return ClientError(
        {
            "Error": {"Code": "NoSuchKey"},
            "ResponseMetadata": {"HTTPStatusCode": 404},
        },
        "HeadObject",
    )


class FakeR2Client:
    def __init__(self):
        self.objects = {}
        self.uploads = []
        self.downloads = []
        self.buckets_checked = []

    def head_bucket(self, *, Bucket):
        self.buckets_checked.append(Bucket)

    def head_object(self, *, Bucket, Key):
        if Key not in self.objects:
            raise _not_found()
        item = self.objects[Key]
        return {
            "ContentLength": len(item["body"]),
            "Metadata": item["metadata"],
            "ContentType": item["content_type"],
        }

    def upload_file(self, filename, bucket, key, *, ExtraArgs, Config, Callback):
        body = Path(filename).read_bytes()
        self.objects[key] = {
            "body": body,
            "metadata": dict(ExtraArgs["Metadata"]),
            "content_type": ExtraArgs["ContentType"],
        }
        self.uploads.append(
            {
                "key": key,
                "config": Config,
                "extra_args": ExtraArgs,
            }
        )
        Callback(len(body))

    def download_file(self, bucket, key, filename, *, Callback):
        body = self.objects[key]["body"]
        Path(filename).write_bytes(body)
        self.downloads.append(key)
        Callback(len(body))


def _store(client):
    store = R2ArtifactStore(_config())
    store._client = client
    return store


def test_connection_verification_uses_configured_bucket():
    client = FakeR2Client()
    store = _store(client)

    store.verify_connection()

    assert client.buckets_checked == ["test-bucket"]


def test_verified_upload_adds_sha_metadata_multipart_and_progress(tmp_path):
    source = tmp_path / "manifest.csv"
    source.write_bytes(b"sample manifest")
    client = FakeR2Client()
    store = _store(client)
    progress = []

    result = store.upload_artifact_verified(
        source,
        "spectraguard/_staging/test/manifest.csv",
        metadata={"dataset": "sample"},
        progress_callback=lambda transferred, total: progress.append((transferred, total)),
        multipart_threshold=1024,
        multipart_chunksize=512,
    )

    uploaded = client.uploads[0]
    assert result.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert client.objects[result.key]["metadata"]["sha256"] == result.sha256
    assert client.objects[result.key]["metadata"]["dataset"] == "sample"
    assert uploaded["config"].multipart_threshold == 1024
    assert uploaded["config"].multipart_chunksize == 512
    assert progress == [(len(source.read_bytes()), len(source.read_bytes()))]


def test_verified_upload_refuses_collision_without_overwriting(tmp_path):
    source = tmp_path / "manifest.csv"
    source.write_bytes(b"first")
    client = FakeR2Client()
    store = _store(client)
    store.upload_artifact_verified(source, "staging/object.csv")
    original = client.objects["staging/object.csv"]["body"]
    source.write_bytes(b"second")

    with pytest.raises(R2ObjectCollisionError, match="already exists"):
        store.upload_artifact_verified(source, "staging/object.csv")

    assert len(client.uploads) == 1
    assert client.objects["staging/object.csv"]["body"] == original


def test_verified_upload_reuses_identical_existing_object_but_rejects_mismatch(tmp_path):
    source = tmp_path / "manifest.csv"
    source.write_bytes(b"same content")
    client = FakeR2Client()
    store = _store(client)
    key = "staging/idempotent.csv"

    first = store.upload_artifact_verified(source, key)
    repeated = store.upload_artifact_verified(source, key, reuse_identical=True)

    assert repeated == first
    assert len(client.uploads) == 1

    source.write_bytes(b"different content")
    with pytest.raises(R2ObjectCollisionError, match="different content"):
        store.upload_artifact_verified(source, key, reuse_identical=True)
    assert len(client.uploads) == 1
    assert client.objects[key]["body"] == b"same content"


def test_verified_upload_retries_transient_failures_with_exponential_delay(
    tmp_path,
    monkeypatch,
):
    class FailOnceClient(FakeR2Client):
        failed = False

        def upload_file(self, *args, **kwargs):
            if not self.failed:
                self.failed = True
                raise ClientError(
                    {
                        "Error": {"Code": "ServiceUnavailable"},
                        "ResponseMetadata": {"HTTPStatusCode": 503},
                    },
                    "UploadPart",
                )
            return super().upload_file(*args, **kwargs)

    delays = []
    monkeypatch.setattr("backend.app.r2.time.sleep", delays.append)
    source = tmp_path / "retry.bin"
    source.write_bytes(b"retry payload")
    client = FailOnceClient()

    result = _store(client).upload_artifact_verified(source, "staging/retry.bin")

    assert result.key == "staging/retry.bin"
    assert delays == [1]
    assert len(client.uploads) == 1


def test_cache_download_reuses_valid_file_and_refreshes_changed_file(tmp_path):
    body = b"verified remote artifact"
    sha256 = hashlib.sha256(body).hexdigest()
    client = FakeR2Client()
    client.objects["staging/object.bin"] = {
        "body": body,
        "metadata": {"sha256": sha256},
        "content_type": "application/octet-stream",
    }
    store = _store(client)
    destination = tmp_path / "cache" / "object.bin"

    downloaded = store.download_artifact_cached("staging/object.bin", destination)
    cached = store.download_artifact_cached("staging/object.bin", destination)

    assert downloaded.from_cache is False
    assert cached.from_cache is True
    assert len(client.downloads) == 1
    assert destination.read_bytes() == body

    destination.write_bytes(b"stale cache")
    refreshed = store.download_artifact_cached("staging/object.bin", destination)
    assert refreshed.from_cache is False
    assert destination.read_bytes() == body
    assert len(client.downloads) == 2


def test_cache_download_requires_sha256_metadata(tmp_path):
    client = FakeR2Client()
    client.objects["staging/no-hash.bin"] = {
        "body": b"data",
        "metadata": {},
        "content_type": "application/octet-stream",
    }

    with pytest.raises(R2IntegrityError, match="no SHA-256 metadata"):
        _store(client).download_artifact_cached(
            "staging/no-hash.bin",
            tmp_path / "no-hash.bin",
        )


def test_verified_upload_rejects_unsafe_object_keys(tmp_path):
    source = tmp_path / "empty.bin"
    source.write_bytes(b"")

    with pytest.raises(ValueError, match="unsafe path"):
        _store(FakeR2Client()).upload_artifact_verified(source, "prefix/../object")


def test_dataset_key_builder_uses_approved_category_layout():
    store = _store(FakeR2Client())

    key = store.dataset_object_key(
        "manifests",
        "chuneeb/deepfake-detection-dataset-2026",
        1,
        "evaluation/manifest.csv",
    )

    assert key == (
        "spectraguard/datasets/manifests/"
        "chuneeb/deepfake-detection-dataset-2026/1/evaluation/manifest.csv"
    )
    with pytest.raises(ValueError, match="category"):
        store.dataset_object_key("staging", "owner/dataset", "1", "file.csv")


def test_r2_client_uses_standard_exponential_retry_configuration(monkeypatch):
    import boto3

    captured = {}
    sentinel = object()

    def fake_client(service, **kwargs):
        captured["service"] = service
        captured.update(kwargs)
        return sentinel

    monkeypatch.setattr(boto3, "client", fake_client)
    store = R2ArtifactStore(_config())

    assert store._get_client() is sentinel
    assert captured["service"] == "s3"
    assert captured["config"].retries == {"mode": "standard", "max_attempts": 5}
