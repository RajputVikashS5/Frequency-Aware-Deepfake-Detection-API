"""Face detection cascade caching to avoid repeated file loads.

Fix #8: Face Detection Caching - Load cascade once at startup.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2

logger = logging.getLogger(__name__)

# Global cascade cache
_FACE_CASCADE_CACHE: cv2.CascadeClassifier | None = None
_CASCADE_LOAD_ATTEMPTED: bool = False
_CASCADE_LOAD_ERROR: str | None = None


def get_face_cascade() -> cv2.CascadeClassifier | None:
    """Get cached face cascade classifier, loading it once on first access.

    Returns:
        Loaded cascade classifier, or None if loading failed.
    """
    global _FACE_CASCADE_CACHE, _CASCADE_LOAD_ATTEMPTED, _CASCADE_LOAD_ERROR

    if _CASCADE_LOAD_ATTEMPTED:
        return _FACE_CASCADE_CACHE

    _CASCADE_LOAD_ATTEMPTED = True

    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if not Path(cascade_path).exists():
            _CASCADE_LOAD_ERROR = f"Cascade file not found: {cascade_path}"
            logger.warning(_CASCADE_LOAD_ERROR)
            return None

        cascade = cv2.CascadeClassifier(cascade_path)
        if cascade.empty():
            _CASCADE_LOAD_ERROR = "Cascade classifier loaded but is empty"
            logger.warning(_CASCADE_LOAD_ERROR)
            return None

        _FACE_CASCADE_CACHE = cascade
        logger.info("Face cascade classifier loaded successfully")
        return _FACE_CASCADE_CACHE

    except Exception as exc:
        _CASCADE_LOAD_ERROR = f"Failed to load face cascade: {exc}"
        logger.error(_CASCADE_LOAD_ERROR)
        return None


def reset_cascade_cache() -> None:
    """Reset the cascade cache (useful for testing)."""
    global _FACE_CASCADE_CACHE, _CASCADE_LOAD_ATTEMPTED, _CASCADE_LOAD_ERROR
    _FACE_CASCADE_CACHE = None
    _CASCADE_LOAD_ATTEMPTED = False
    _CASCADE_LOAD_ERROR = None
