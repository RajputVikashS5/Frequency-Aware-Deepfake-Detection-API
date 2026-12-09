"""Storage factory: pick the concrete ObjectStore from Settings.

Task 15C rule: there is no fallback from S3 to local outside dev. Local is
selected only by configuration (``file_storage_type == "local"``), which
Settings already rejects outside dev. ``build_store`` therefore returns a
single concrete store and never a wrapper that silently switches backends.

Mapping:
- ``local``  -> LocalStore(root=settings.local_storage_path)
- ``s3``     -> S3Store(...)
- ``hybrid`` -> S3Store(...)   # S3 is authoritative; no local fallback

Any other value is a misconfiguration and raises.
"""

from __future__ import annotations

from typing import Optional

from .base import ObjectStore
from .local_store import LocalStore
from .s3_store import S3Store


def build_store(settings) -> ObjectStore:
    """Construct the configured ObjectStore.

    ``hybrid`` is a compatibility alias for S3-authoritative storage, not a
    fallback mode: S3 failures propagate and local storage is never substituted.
    """
    backend = getattr(settings, "storage_backend", None)
    file_type = getattr(settings, "file_storage_type", backend)
    backend = (file_type or "").strip().lower()

    if backend == "local":
        return LocalStore(getattr(settings, "local_storage_path", "./data/uploads"))

    if backend in ("s3", "hybrid"):
        return S3Store(
            bucket=getattr(settings, "s3_bucket_name", ""),
            region=getattr(settings, "s3_region", ""),
            endpoint_url=_opt(getattr(settings, "s3_endpoint_url", "")),
            public_endpoint_url=_opt(getattr(settings, "s3_public_endpoint_url", "")),
            access_key_id=_secret(getattr(settings, "s3_access_key_id", "")),
            secret_access_key=_secret(getattr(settings, "s3_secret_access_key", "")),
            sse_kms_key_id=_opt(getattr(settings, "s3_sse_kms_key_id", None)),
            server_side_encryption=bool(getattr(settings, "s3_server_side_encryption", False)),
            presigned_url_seconds=int(getattr(settings, "s3_presigned_url_seconds", 300)),
        )

    raise ValueError(
        f"Unknown storage backend {backend!r}; expected 'local', 's3' or 'hybrid'."
    )


def _opt(value) -> Optional[str]:
    """Return value as a non-empty string or None."""
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _secret(value) -> str:
    """Return the plain string for a SecretStr-or-str credential field."""
    if value is None:
        return ""
    getter = getattr(value, "get_secret_value", None)
    if callable(getter):
        return str(getter())
    return str(value)
