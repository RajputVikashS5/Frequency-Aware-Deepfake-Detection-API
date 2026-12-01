"""Object storage layer (hybrid storage guide, phase 4).

Public API:
- ``ObjectStore``  — the abstract interface (put/get/delete/presigned_url/ping).
- ``S3Store``      — S3 / S3-compatible backend.
- ``LocalStore``   — local filesystem backend (dev and unit tests only).
- ``build_store``  — pick the backend from Settings.
- ``inspect_image`` and the key helpers — shared upload validation + keys.

Importing this package does not require boto3 beyond S3Store's own import;
the base interface and LocalStore are usable without a cloud SDK.
"""

from .base import ObjectStore, image_key, artifact_key
from .factory import build_store
from .image_info import (
    ALLOWED_CONTENT_TYPES,
    ImageValidationError,
    inspect_image,
)
from .local_store import LocalStore
from .s3_store import S3Store

__all__ = [
    "ObjectStore",
    "S3Store",
    "LocalStore",
    "build_store",
    "image_key",
    "artifact_key",
    "inspect_image",
    "ImageValidationError",
    "ALLOWED_CONTENT_TYPES",
]
