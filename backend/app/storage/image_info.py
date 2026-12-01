"""Shared image-upload validation (hybrid storage guide, phase 4).

This is the SINGLE definition of an acceptable uploaded image, shared by the
API layer (main.py) and the storage layer so the two never diverge. The logic
mirrors the repository's existing ``_validate_image``: empty-check, size
limit, content-type whitelist, decompression-bomb protection, declared-format
match, and dimension / pixel limits.

Limits are read from the Settings object (``max_upload_bytes``,
``max_image_width``, ``max_image_height``, ``max_image_pixels``) so the API
and storage always agree.
"""

from __future__ import annotations

import io
import warnings
from typing import Optional, Tuple

from PIL import Image, UnidentifiedImageError

# Whitelist of accepted content types -> set of matching PIL format names.
# Keep this in ONE place; do not duplicate it elsewhere.
ALLOWED_CONTENT_TYPES = {
    "image/jpeg": {"JPEG"},
    "image/png": {"PNG"},
    "image/webp": {"WEBP"},
    "image/bmp": {"BMP"},
}


class ImageValidationError(Exception):
    """Raised when an uploaded image fails validation.

    Carries the HTTP status code and a human-safe detail message so callers
    (the API) can translate it into an HTTPException without re-implementing
    the checks.
    """

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def inspect_image(data: bytes, content_type: str, settings) -> Tuple[int, int, str]:
    """Validate ``data`` and return ``(width, height, format)``.

    Raises ``ImageValidationError`` (with an HTTP status + detail) when the
    upload is not acceptable. Never raises ``PIL`` errors directly.
    """
    if not data:
        raise ImageValidationError(400, "Uploaded file is empty.")

    if len(data) > settings.max_upload_bytes:
        raise ImageValidationError(413, "Uploaded file exceeds the configured size limit.")

    # Validate content_type format to prevent header injection / DoS.
    if not content_type or not isinstance(content_type, str) or len(content_type) > 128:
        raise ImageValidationError(415, "Invalid content type header.")
    content_type = content_type.strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise ImageValidationError(
            415, "Unsupported content type. Use JPEG, PNG, WEBP, or BMP."
        )

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            warnings.simplefilter("error", Image.DecompressionBombError)
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image_format = image.format
                width, height = image.size
    except (
        OSError,
        UnidentifiedImageError,
        ValueError,
        Image.DecompressionBombWarning,
        Image.DecompressionBombError,
    ) as exc:
        raise ImageValidationError(400, "Invalid or corrupt image.") from exc

    if image_format not in ALLOWED_CONTENT_TYPES[content_type]:
        raise ImageValidationError(
            415, "Image content does not match the declared content type."
        )
    if width > settings.max_image_width or height > settings.max_image_height:
        raise ImageValidationError(413, "Image dimensions exceed the configured limit.")
    if width * height > settings.max_image_pixels:
        raise ImageValidationError(413, "Image pixel count exceeds the configured limit.")

    return width, height, image_format
