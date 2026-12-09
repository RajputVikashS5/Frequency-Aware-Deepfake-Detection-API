"""S3/MinIO object storage manager for images and visualizations."""

from __future__ import annotations

import hashlib
import io
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import boto3
from botocore.client import Config
from botocore.exceptions import BotoCoreError, ClientError

from .config import settings

logger = logging.getLogger(__name__)


@dataclass
class UploadResult:
    """Result of an S3 upload operation."""

    success: bool
    s3_key: Optional[str] = None
    s3_url: Optional[str] = None
    error: Optional[str] = None


@dataclass
class DownloadResult:
    """Result of an S3 download operation."""

    success: bool
    data: Optional[bytes] = None
    error: Optional[str] = None


class StorageManager:
    """Unified storage manager supporting S3, MinIO, and local filesystem."""

    def __init__(self) -> None:
        self.storage_type = getattr(settings, "file_storage_type", "local")
        self.s3_enabled = getattr(settings, "s3_enabled", False)
        self.s3_endpoint_url = getattr(settings, "s3_endpoint_url", None)
        self.s3_access_key = getattr(settings, "s3_access_key_id", "")
        self.s3_secret_key = getattr(settings, "s3_secret_access_key", "")
        self.s3_bucket = getattr(settings, "s3_bucket_name", "deepfake-detector")
        self.s3_region = getattr(settings, "s3_region", "us-east-1")
        self.local_storage_path = Path(
            getattr(settings, "local_storage_path", "./data/uploads")
        )
        self._s3_client = None
        self._ensure_local_storage()

    def _ensure_local_storage(self) -> None:
        """Ensure local storage directory exists."""
        if self.storage_type in ("local", "hybrid"):
            self.local_storage_path.mkdir(parents=True, exist_ok=True)
            logger.info(f"Local storage path: {self.local_storage_path}")

    def _get_s3_client(self):
        """Get or create S3/MinIO client."""
        if self._s3_client is None and self.s3_enabled:
            try:
                self._s3_client = boto3.client(
                    "s3",
                    endpoint_url=self.s3_endpoint_url,
                    aws_access_key_id=self.s3_access_key,
                    aws_secret_access_key=self.s3_secret_key,
                    region_name=self.s3_region,
                    config=Config(signature_version="s3v4"),
                )
                # Test connection by listing buckets
                self._s3_client.head_bucket(Bucket=self.s3_bucket)
                logger.info(f"S3 client initialized: bucket={self.s3_bucket}")
            except (BotoCoreError, ClientError) as exc:
                # Only hybrid/local modes may silently fall back to local storage.
                # Pure-S3 mode must surface the failure so ops is alerted instead of
                # silently writing to ephemeral local disk (data-loss risk).
                if self.storage_type == "s3":
                    self.s3_enabled = False
                    logger.error(f"S3 initialization failed and storage_type is 's3': {exc}. Raising so data is not silently written to local disk.")
                    raise
                logger.warning(f"S3 initialization failed: {exc}. Falling back to local storage.")
                self.s3_enabled = False
        return self._s3_client

    def close(self) -> None:
        """Release the underlying S3 client so it can be garbage collected."""
        if self._s3_client is not None:
            self._s3_client = None
            logger.info("S3 client released")

    def _generate_s3_key(self, prefix: str, filename: str, sha256_hash: str) -> str:
        """
        Generate S3 object key with organization.

        Format: prefix/YYYY/MM/DD/hash[:8]/filename
        """
        now = datetime.now(timezone.utc)
        date_path = now.strftime("%Y/%m/%d")
        hash_prefix = sha256_hash[:8]
        return f"{prefix}/{date_path}/{hash_prefix}/{filename}"

    def upload_image(
        self, image_bytes: bytes, filename: str, sha256_hash: str, content_type: str = "image/jpeg"
    ) -> UploadResult:
        """
        Upload image to S3 or local storage.

        Args:
            image_bytes: Raw image bytes
            filename: Original filename
            sha256_hash: SHA256 hash of the image
            content_type: MIME type

        Returns:
            UploadResult with status and S3 key
        """
        s3_key = self._generate_s3_key("images", filename, sha256_hash)

        # Try S3 upload first if enabled
        if self.s3_enabled and self.storage_type in ("s3", "hybrid"):
            try:
                client = self._get_s3_client()
                if client:
                    client.put_object(
                        Bucket=self.s3_bucket,
                        Key=s3_key,
                        Body=image_bytes,
                        ContentType=content_type,
                        Metadata={
                            "sha256": sha256_hash,
                            "original_filename": filename,
                            "upload_timestamp": datetime.now(timezone.utc).isoformat(),
                        },
                    )
                    logger.info(f"Uploaded to S3: {s3_key}")
                    return UploadResult(success=True, s3_key=s3_key, s3_url=f"s3://{self.s3_bucket}/{s3_key}")
            except (BotoCoreError, ClientError) as exc:
                logger.error(f"S3 upload failed: {exc}")
                if self.storage_type == "s3":
                    return UploadResult(success=False, error=str(exc))
                # Fall through to local storage for hybrid mode

        # Local storage fallback
        if self.storage_type in ("local", "hybrid"):
            try:
                local_path = self.local_storage_path / sha256_hash[:2] / sha256_hash[2:4]
                local_path.mkdir(parents=True, exist_ok=True)
                file_path = local_path / f"{sha256_hash}_{filename}"
                file_path.write_bytes(image_bytes)
                logger.info(f"Saved to local storage: {file_path}")
                return UploadResult(success=True, s3_key=f"local:{file_path}", s3_url=str(file_path))
            except (OSError, IOError) as exc:
                logger.error(f"Local storage failed: {exc}")
                return UploadResult(success=False, error=str(exc))

        return UploadResult(success=False, error="No storage backend available")

    def upload_visualizations(
        self, visualizations: dict[str, str], sha256_hash: str, filename: str
    ) -> UploadResult:
        """
        Upload visualization bundle as JSON to S3.

        Args:
            visualizations: Dictionary of visualization data URIs
            sha256_hash: SHA256 hash of the original image
            filename: Original filename

        Returns:
            UploadResult with status and S3 key
        """
        import json

        s3_key = self._generate_s3_key("visualizations", f"{filename}.json", sha256_hash)
        json_bytes = json.dumps(visualizations).encode("utf-8")

        # Try S3 upload first if enabled
        if self.s3_enabled and self.storage_type in ("s3", "hybrid"):
            try:
                client = self._get_s3_client()
                if client:
                    client.put_object(
                        Bucket=self.s3_bucket,
                        Key=s3_key,
                        Body=json_bytes,
                        ContentType="application/json",
                        Metadata={"sha256": sha256_hash, "type": "visualizations"},
                    )
                    logger.info(f"Uploaded visualizations to S3: {s3_key}")
                    return UploadResult(success=True, s3_key=s3_key, s3_url=f"s3://{self.s3_bucket}/{s3_key}")
            except (BotoCoreError, ClientError) as exc:
                logger.error(f"S3 visualization upload failed: {exc}")
                if self.storage_type == "s3":
                    return UploadResult(success=False, error=str(exc))

        # Local storage fallback
        if self.storage_type in ("local", "hybrid"):
            try:
                local_path = self.local_storage_path / "visualizations" / sha256_hash[:2]
                local_path.mkdir(parents=True, exist_ok=True)
                file_path = local_path / f"{sha256_hash}.json"
                file_path.write_bytes(json_bytes)
                logger.info(f"Saved visualizations to local storage: {file_path}")
                return UploadResult(success=True, s3_key=f"local:{file_path}", s3_url=str(file_path))
            except (OSError, IOError) as exc:
                logger.error(f"Local visualization storage failed: {exc}")
                return UploadResult(success=False, error=str(exc))

        return UploadResult(success=False, error="No storage backend available")

    def download_object(self, s3_key: str) -> DownloadResult:
        """
        Download object from S3 or local storage.

        Args:
            s3_key: S3 key or local path

        Returns:
            DownloadResult with data or error
        """
        # Handle local storage keys
        if s3_key.startswith("local:"):
            try:
                local_path = Path(s3_key.replace("local:", ""))
                data = local_path.read_bytes()
                return DownloadResult(success=True, data=data)
            except (OSError, IOError) as exc:
                logger.error(f"Local download failed: {exc}")
                return DownloadResult(success=False, error=str(exc))

        # S3 download
        if self.s3_enabled:
            try:
                client = self._get_s3_client()
                if client:
                    response = client.get_object(Bucket=self.s3_bucket, Key=s3_key)
                    data = response["Body"].read()
                    return DownloadResult(success=True, data=data)
            except (BotoCoreError, ClientError) as exc:
                logger.error(f"S3 download failed: {exc}")
                return DownloadResult(success=False, error=str(exc))

        return DownloadResult(success=False, error="Object not found")

    def generate_presigned_url(self, s3_key: str, expiration: int = 3600) -> Optional[str]:
        """
        Generate presigned URL for direct download.

        Args:
            s3_key: S3 object key
            expiration: URL expiration time in seconds

        Returns:
            Presigned URL or None on error
        """
        if not self.s3_enabled or s3_key.startswith("local:"):
            return None

        try:
            client = self._get_s3_client()
            if client:
                url = client.generate_presigned_url(
                    "get_object",
                    Params={"Bucket": self.s3_bucket, "Key": s3_key},
                    ExpiresIn=expiration,
                )
                return url
        except (BotoCoreError, ClientError) as exc:
            logger.error(f"Presigned URL generation failed: {exc}")
        return None

    def delete_object(self, s3_key: str) -> bool:
        """
        Delete object from S3 or local storage.

        Args:
            s3_key: S3 key or local path

        Returns:
            True if successful, False otherwise
        """
        # Handle local storage keys
        if s3_key.startswith("local:"):
            try:
                local_path = Path(s3_key.replace("local:", ""))
                local_path.unlink(missing_ok=True)
                logger.info(f"Deleted local file: {local_path}")
                return True
            except (OSError, IOError) as exc:
                logger.error(f"Local delete failed: {exc}")
                return False

        # S3 delete
        if self.s3_enabled:
            try:
                client = self._get_s3_client()
                if client:
                    client.delete_object(Bucket=self.s3_bucket, Key=s3_key)
                    logger.info(f"Deleted S3 object: {s3_key}")
                    return True
            except (BotoCoreError, ClientError) as exc:
                logger.error(f"S3 delete failed: {exc}")
                return False

        return False

    def check_health(self) -> dict[str, Any]:
        """
        Check storage system health.

        Returns:
            Dictionary with health status
        """
        health = {
            "storage_type": self.storage_type,
            "s3_enabled": self.s3_enabled,
            "local_enabled": self.storage_type in ("local", "hybrid"),
        }

        if self.s3_enabled:
            try:
                client = self._get_s3_client()
                if client:
                    client.head_bucket(Bucket=self.s3_bucket)
                    health["s3_status"] = "connected"
                    health["s3_healthy"] = True
            except (BotoCoreError, ClientError) as exc:
                health["s3_status"] = "disconnected"
                health["s3_healthy"] = False
                health["s3_error"] = str(exc)

        if self.storage_type in ("local", "hybrid"):
            health["local_status"] = "available"
            health["local_path"] = str(self.local_storage_path)
            health["local_healthy"] = self.local_storage_path.exists()

        return health


# Global storage manager instance
storage_manager = StorageManager()
