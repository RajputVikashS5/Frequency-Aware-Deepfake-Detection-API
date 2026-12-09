"""Disabled-by-default Cloudflare R2 artifact storage boundary."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, cast

from .config import Settings, settings
from .settings import _plain_secret

logger = logging.getLogger(__name__)


class R2ConfigurationError(RuntimeError):
    """Raised when R2 is requested without complete configuration."""


class R2ObjectCollisionError(FileExistsError):
    """Raised when a verified upload would replace an existing object."""


class R2IntegrityError(RuntimeError):
    """Raised when local or remote artifact integrity verification fails."""


@dataclass(frozen=True)
class R2ArtifactUploadResult:
    key: str
    size_bytes: int
    sha256: str
    content_type: str


@dataclass(frozen=True)
class R2ArtifactDownloadResult:
    key: str
    destination: Path
    size_bytes: int
    sha256: str
    from_cache: bool


class _TransferProgress:
    def __init__(
        self,
        key: str,
        size_bytes: int,
        callback: Callable[[int, int], None] | None = None,
    ) -> None:
        self.key = key
        self.size_bytes = size_bytes
        self.callback = callback
        self.transferred = 0
        self._lock = threading.Lock()

    def __call__(self, bytes_amount: int) -> None:
        with self._lock:
            self.transferred += bytes_amount
            transferred = self.transferred
        if self.callback is not None:
            self.callback(transferred, self.size_bytes)
        else:
            logger.info(
                "R2 transfer %s: %d/%d bytes",
                self.key,
                min(transferred, self.size_bytes),
                self.size_bytes,
            )


class R2ArtifactStore:
    """Future artifact store; it is never used by user image handling."""

    def __init__(self, config: Settings = settings) -> None:
        self.config = config
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if not self.config.r2_enabled:
            raise R2ConfigurationError("R2 is disabled")
        access_key = _plain_secret(self.config.r2_access_key_id)
        secret_key = _plain_secret(self.config.r2_secret_access_key)
        required = (
            access_key,
            secret_key,
            self.config.r2_bucket,
            self.config.r2_endpoint_url,
        )
        if not all(required):
            raise R2ConfigurationError("R2 is enabled but configuration is incomplete")
        if self._client is None:
            import boto3
            from botocore.config import Config as BotoConfig

            client = cast(Any, boto3.client(
                "s3",
                endpoint_url=self.config.r2_endpoint_url,
                aws_access_key_id=access_key,
                aws_secret_access_key=secret_key,
                region_name="auto",
                config=BotoConfig(
                    retries={"mode": "standard", "max_attempts": 5},
                ),
            ))
            self._client = client
        return self._client

    def verify_connection(self) -> None:
        """Verify bucket connectivity using this store's configured R2 client."""

        self._get_client().head_bucket(Bucket=self.config.r2_bucket)

    def upload_artifact(self, path: str | Path, key: str) -> None:
        """Upload an explicitly supplied future artifact, never an uploaded image."""

        client = self._get_client()
        client.upload_file(str(path), self.config.r2_bucket, key)

    def download_artifact(self, key: str, destination: str | Path) -> None:
        client = self._get_client()
        client.download_file(self.config.r2_bucket, key, str(destination))

    @staticmethod
    def _validate_key(key: str) -> str:
        if not key or key.startswith("/") or "\\" in key:
            raise ValueError("R2 object key must be a non-empty bucket-relative path.")
        if any(part in {"", ".", ".."} for part in key.split("/")):
            raise ValueError("R2 object key contains an unsafe path component.")
        return key

    @classmethod
    def dataset_object_key(
        cls,
        category: str,
        dataset_slug: str,
        version: str | int,
        relative_path: str,
    ) -> str:
        """Build a key under the approved dataset artifact prefix layout."""

        if category not in {"raw", "processed", "manifests", "reports"}:
            raise ValueError("Dataset artifact category must be raw, processed, manifests, or reports.")
        slug_parts = dataset_slug.split("/")
        if len(slug_parts) != 2 or any(
            not part or part in {".", ".."} or "\\" in part
            for part in slug_parts
        ):
            raise ValueError("Dataset slug must be an owner/name pair.")
        version_text = str(version)
        if not version_text or "/" in version_text or "\\" in version_text:
            raise ValueError("Dataset version must be one path component.")
        return cls._validate_key(
            f"spectraguard/datasets/{category}/{dataset_slug}/{version_text}/{relative_path}"
        )

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _head_object(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
        from botocore.exceptions import ClientError

        try:
            return client.head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            response = cast(Mapping[str, Any], getattr(exc, "response", {}))
            status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            code = response.get("Error", {}).get("Code")
            if status == 404 or code in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise

    def _verify_head(
        self,
        client: Any,
        key: str,
        *,
        size_bytes: int,
        sha256: str,
        content_type: str | None = None,
    ) -> dict[str, Any]:
        head = self._head_object(client, self.config.r2_bucket, key)
        if head is None:
            raise R2IntegrityError(f"R2 object is not present after transfer: {key}")
        if int(head.get("ContentLength", -1)) != size_bytes:
            raise R2IntegrityError(f"R2 object size verification failed: {key}")
        raw_metadata: Mapping[str, Any] = head.get("Metadata") or {}
        metadata = {
            str(name).lower(): str(value)
            for name, value in raw_metadata.items()
        }
        if metadata.get("sha256") != sha256:
            raise R2IntegrityError(f"R2 SHA-256 metadata verification failed: {key}")
        if content_type and head.get("ContentType") != content_type:
            raise R2IntegrityError(f"R2 Content-Type verification failed: {key}")
        return head

    def upload_artifact_verified(
        self,
        path: str | Path,
        key: str,
        *,
        reuse_identical: bool = False,
        content_type: str | None = None,
        metadata: Mapping[str, str] | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
        multipart_threshold: int = 16 * 1024 * 1024,
        multipart_chunksize: int = 8 * 1024 * 1024,
    ) -> R2ArtifactUploadResult:
        """Upload without replacing an object, then verify size and SHA-256 metadata."""

        source = Path(path)
        if not source.is_file():
            raise FileNotFoundError(f"R2 upload source is not a file: {source}")
        key = self._validate_key(key)
        client = self._get_client()
        size_bytes = source.stat().st_size
        sha256 = self._sha256_file(source)
        resolved_content_type = (
            content_type
            or mimetypes.guess_type(source.name)[0]
            or "application/octet-stream"
        )
        object_metadata = {
            str(name).lower(): str(value)
            for name, value in (metadata or {}).items()
        }
        object_metadata["sha256"] = sha256

        existing = self._head_object(client, self.config.r2_bucket, key)
        if existing is not None:
            if reuse_identical:
                try:
                    self._verify_head(
                        client,
                        key,
                        size_bytes=size_bytes,
                        sha256=sha256,
                        content_type=resolved_content_type,
                    )
                except R2IntegrityError as exc:
                    raise R2ObjectCollisionError(
                        f"R2 object already exists with different content; refusing overwrite: {key}"
                    ) from exc
                return R2ArtifactUploadResult(
                    key=key,
                    size_bytes=size_bytes,
                    sha256=sha256,
                    content_type=resolved_content_type,
                )
            raise R2ObjectCollisionError(f"R2 object already exists; refusing overwrite: {key}")

        from boto3.exceptions import S3UploadFailedError
        from boto3.s3.transfer import TransferConfig
        from botocore.exceptions import (
            BotoCoreError,
            ClientError,
            ConnectionClosedError,
            ConnectTimeoutError,
            EndpointConnectionError,
            ReadTimeoutError,
        )

        transfer_config = TransferConfig(
            multipart_threshold=multipart_threshold,
            multipart_chunksize=multipart_chunksize,
            max_concurrency=4,
            use_threads=True,
        )
        def is_retryable(exc: Exception) -> bool:
            if isinstance(exc, ClientError):
                response = cast(Mapping[str, Any], getattr(exc, "response", {}))
                status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                code = response.get("Error", {}).get("Code")
                return status == 429 or (status is not None and status >= 500) or code in {
                    "InternalError",
                    "RequestTimeout",
                    "ServiceUnavailable",
                    "SlowDown",
                    "Throttling",
                }
            if isinstance(exc, S3UploadFailedError):
                cause = exc.__cause__
                return isinstance(cause, Exception) and is_retryable(cause)
            return isinstance(
                exc,
                (
                    BotoCoreError,
                    ConnectionClosedError,
                    ConnectTimeoutError,
                    EndpointConnectionError,
                    ReadTimeoutError,
                ),
            )

        for attempt in range(4):
            progress = _TransferProgress(key, size_bytes, progress_callback)
            try:
                client.upload_file(
                    str(source),
                    self.config.r2_bucket,
                    key,
                    ExtraArgs={
                        "ContentType": resolved_content_type,
                        "Metadata": object_metadata,
                    },
                    Config=transfer_config,
                    Callback=progress,
                )
                break
            except (ClientError, BotoCoreError, S3UploadFailedError) as exc:
                if not is_retryable(exc) or attempt == 3:
                    raise
                existing = self._head_object(client, self.config.r2_bucket, key)
                if existing is not None:
                    try:
                        self._verify_head(
                            client,
                            key,
                            size_bytes=size_bytes,
                            sha256=sha256,
                            content_type=resolved_content_type,
                        )
                    except R2IntegrityError as integrity_error:
                        raise R2ObjectCollisionError(
                            f"R2 object appeared with different content during upload: {key}"
                        ) from integrity_error
                    break
                time.sleep(2**attempt)

        self._verify_head(
            client,
            key,
            size_bytes=size_bytes,
            sha256=sha256,
            content_type=resolved_content_type,
        )
        return R2ArtifactUploadResult(
            key=key,
            size_bytes=size_bytes,
            sha256=sha256,
            content_type=resolved_content_type,
        )

    def download_artifact_cached(
        self,
        key: str,
        destination: str | Path,
        *,
        expected_sha256: str | None = None,
        expected_size_bytes: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> R2ArtifactDownloadResult:
        """Reuse only a cache file matching remote size and SHA-256 metadata."""

        key = self._validate_key(key)
        target = Path(destination)
        client = self._get_client()
        head = self._head_object(client, self.config.r2_bucket, key)
        if head is None:
            raise FileNotFoundError(f"R2 object does not exist: {key}")

        remote_size = int(head.get("ContentLength", -1))
        raw_metadata: Mapping[str, Any] = head.get("Metadata") or {}
        remote_metadata = {
            str(name).lower(): str(value)
            for name, value in raw_metadata.items()
        }
        remote_sha256 = remote_metadata.get("sha256")
        if not remote_sha256:
            raise R2IntegrityError(
                f"R2 object has no SHA-256 metadata; refusing unverified cache download: {key}"
            )
        if expected_sha256 and expected_sha256.lower() != remote_sha256.lower():
            raise R2IntegrityError(f"R2 object SHA-256 differs from the requested value: {key}")
        if expected_size_bytes is not None and expected_size_bytes != remote_size:
            raise R2IntegrityError(f"R2 object size differs from the requested value: {key}")

        if target.is_file() and target.stat().st_size == remote_size:
            local_sha256 = self._sha256_file(target)
            if local_sha256.lower() == remote_sha256.lower():
                return R2ArtifactDownloadResult(
                    key=key,
                    destination=target,
                    size_bytes=remote_size,
                    sha256=remote_sha256,
                    from_cache=True,
                )

        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.part")
        progress = _TransferProgress(key, remote_size, progress_callback)
        try:
            client.download_file(
                self.config.r2_bucket,
                key,
                str(temporary),
                Callback=progress,
            )
            if not temporary.is_file():
                raise R2IntegrityError(f"R2 download did not create a local file: {key}")
            actual_size = temporary.stat().st_size
            actual_sha256 = self._sha256_file(temporary)
            if actual_size != remote_size or actual_sha256.lower() != remote_sha256.lower():
                raise R2IntegrityError(f"Downloaded R2 object failed integrity verification: {key}")
            if expected_sha256 and actual_sha256.lower() != expected_sha256.lower():
                raise R2IntegrityError(f"Downloaded R2 object failed expected SHA-256: {key}")
            if expected_size_bytes is not None and actual_size != expected_size_bytes:
                raise R2IntegrityError(f"Downloaded R2 object failed expected size: {key}")
            os.replace(temporary, target)
        finally:
            if temporary.exists():
                temporary.unlink()

        return R2ArtifactDownloadResult(
            key=key,
            destination=target,
            size_bytes=remote_size,
            sha256=remote_sha256,
            from_cache=False,
        )
