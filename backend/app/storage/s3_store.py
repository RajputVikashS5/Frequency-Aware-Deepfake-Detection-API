"""S3 / S3-compatible object store implementation (hybrid storage guide, phase 4).

Design notes (Task 15C rules):
- ``aws_access_key_id`` / ``aws_secret_access_key`` are passed to ``boto3``
  ONLY when both are configured. When either is unset neither is passed, so
  boto3 falls through to its default credential chain (an IAM role).
- ``endpoint_url`` is passed only when configured; path-style addressing is
  used only when a custom endpoint is set.
- Config: SigV4, standard retries with 3 attempts, 3 s connect / 10 s read
  timeouts.
- Every blocking boto3 call runs through ``asyncio.to_thread``.
- Encryption on put: KMS key id if set, else SSE-AES256 when the
  ``server_side_encryption`` flag is set, else none.
- Presigned URLs: a separate signing client is used when a public endpoint is
  configured. Default lifetime 300 s; a request above 900 s raises
  ``ValueError``.
- Nothing that looks like a credential, signature or presigned URL is logged.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import Any, Optional

import boto3
from botocore.client import Config
from botocore.exceptions import BotoCoreError, ClientError

from .base import ObjectStore

logger = logging.getLogger(__name__)


def _key_hash(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]


class S3Store(ObjectStore):
    """An S3 (or S3-compatible) object store with no silent local fallback."""

    MAX_PRESIGNED_SECONDS = 900
    DEFAULT_PRESIGNED_SECONDS = 300

    def __init__(
        self,
        *,
        bucket: str,
        region: str,
        endpoint_url: Optional[str] = None,
        public_endpoint_url: Optional[str] = None,
        access_key_id: str = "",
        secret_access_key: str = "",
        sse_kms_key_id: Optional[str] = None,
        server_side_encryption: bool = False,
        presigned_url_seconds: int = DEFAULT_PRESIGNED_SECONDS,
    ) -> None:
        self._bucket = bucket
        self._region = region
        self._endpoint_url = endpoint_url or None
        self._public_endpoint_url = public_endpoint_url or None
        self._access_key_id = access_key_id or ""
        self._secret_access_key = secret_access_key or ""
        self._sse_kms_key_id = sse_kms_key_id or None
        self._server_side_encryption = server_side_encryption
        self._presigned_url_seconds = presigned_url_seconds
        self._client: Optional[Any] = None
        self._signing_client: Optional[Any] = None
        self._client_endpoint: Optional[str] = None

    # ------------------------------------------------------------------
    # Client construction
    # ------------------------------------------------------------------

    def _use_static_credentials(self) -> bool:
        # Both must be set to use static keys; otherwise use the default chain.
        return bool(self._access_key_id and self._secret_access_key)

    def _client_kwargs(self, endpoint_url: Optional[str]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"region_name": self._region}
        if self._use_static_credentials():
            kwargs["aws_access_key_id"] = self._access_key_id
            kwargs["aws_secret_access_key"] = self._secret_access_key
        if endpoint_url:
            kwargs["endpoint_url"] = endpoint_url
        config_options: dict[str, Any] = {
            "signature_version": "s3v4",
            # Standard retry mode, 3 total attempts. ``max_attempts`` is the
            # key the installed botocore accepts (older versions used
            # ``max_retries``); see the test that tolerates both.
            "retries": {"mode": "standard", "max_attempts": 3},
            "connect_timeout": 3,
            "read_timeout": 10,
        }
        # Path-style addressing only when a custom endpoint is set.
        if endpoint_url:
            config_options["s3"] = {"addressing_style": "path"}
        kwargs["config"] = Config(**config_options)
        return kwargs

    def _build_client(self, endpoint_url: Optional[str]):
        return boto3.client("s3", **self._client_kwargs(endpoint_url))

    def _get_client(self):
        # Rebuild the primary client if the endpoint changes (it shouldn't
        # during a process's life, but keep the logic total).
        if self._client is None or self._client_endpoint != self._endpoint_url:
            self._client = self._build_client(self._endpoint_url)
            self._client_endpoint = self._endpoint_url
        return self._client

    def _signing_endpoint(self) -> Optional[str]:
        # A public endpoint, when configured, is used only for signing
        # presigned URLs so clients can fetch them directly.
        return self._public_endpoint_url or self._endpoint_url

    def _get_signing_client(self):
        endpoint = self._signing_endpoint()
        if self._signing_client is None:
            self._signing_client = self._build_client(endpoint)
        return self._signing_client

    def _sse_kwargs(self) -> dict[str, Any]:
        if self._sse_kms_key_id:
            return {
                "ServerSideEncryption": "aws:kms",
                "SSEKMSKeyId": self._sse_kms_key_id,
            }
        if self._server_side_encryption:
            return {"ServerSideEncryption": "AES256"}
        return {}

    # ------------------------------------------------------------------
    # ObjectStore interface
    # ------------------------------------------------------------------

    def _put_sync(self, key: str, data: bytes, content_type: str) -> str:
        client = self._get_client()
        kwargs = {
            "Bucket": self._bucket,
            "Key": key,
            "Body": data,
            "ContentType": content_type,
        }
        kwargs.update(self._sse_kwargs())
        client.put_object(**kwargs)
        # Never log the key content, signatures or presigned URLs.
        logger.info("put object key_hash=%s backend=s3", _key_hash(key))
        return key

    def _get_sync(self, key: str) -> bytes:
        client = self._get_client()
        obj = client.get_object(Bucket=self._bucket, Key=key)
        return obj["Body"].read()

    def _delete_sync(self, key: str) -> None:
        client = self._get_client()
        client.delete_object(Bucket=self._bucket, Key=key)
        logger.info("delete object key_hash=%s backend=s3", _key_hash(key))

    def _ping_sync(self) -> bool:
        try:
            client = self._get_client()
            client.head_bucket(Bucket=self._bucket)
            return True
        except (ClientError, BotoCoreError):
            return False

    def _presigned_sync(self, key: str, expires_in: int) -> str:
        client = self._get_signing_client()
        return client.generate_presigned_url(
            "get_object",
            Params={"Bucket": self._bucket, "Key": key},
            ExpiresIn=expires_in,
        )

    async def put(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> str:
        return await asyncio.to_thread(self._put_sync, key, data, content_type)

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._get_sync, key)

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._delete_sync, key)

    async def presigned_url(self, key: str, expires_in: int = DEFAULT_PRESIGNED_SECONDS) -> Optional[str]:
        if expires_in > self.MAX_PRESIGNED_SECONDS:
            raise ValueError(
                f"Presigned URL lifetime of {expires_in}s exceeds the "
                f"maximum of {self.MAX_PRESIGNED_SECONDS}s"
            )
        return await asyncio.to_thread(self._presigned_sync, key, expires_in)

    async def ping(self) -> bool:
        return await asyncio.to_thread(self._ping_sync)

    def credential_source(self) -> str:
        """Return which credential source this store uses (for reporting)."""
        return "static_keys" if self._use_static_credentials() else "default_chain"
