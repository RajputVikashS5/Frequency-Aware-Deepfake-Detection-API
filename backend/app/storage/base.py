"""Object storage interface and key helpers (hybrid storage guide, phase 4).

This module defines the abstract ``ObjectStore`` that the S3 and local
implementations fulfill, plus the key helpers used to organize objects in a
bucket. It has no dependency on boto3, the filesystem, or any concrete
backend, so it can be imported and tested in isolation.

Keys are built deterministically so the same analysis always maps to the
same key regardless of the backend. Dates and hashes come in as arguments
so the helpers stay pure and testable.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Optional


# Keys must never escape the bucket. Restrict to a safe character set.
_KEY_SAFE_RE = re.compile(r"[^A-Za-z0-9._/-]")


def _sanitize_segment(value: str) -> str:
    """Strip path-traversal and unsafe characters from a key segment."""
    # Remove any path separators so a filename cannot climb out of its folder.
    cleaned = str(value).replace("/", "").replace("\\", "")
    cleaned = _KEY_SAFE_RE.sub("_", cleaned)
    return cleaned or "_"


def image_key(owner_id: str, analysis_id: str, filename: str) -> str:
    """Object key for a retained user image.

    Layout: images/<owner>/<analysis>/<safe-filename>
    """
    return "images/{}/{}/{}".format(
        _sanitize_segment(owner_id),
        _sanitize_segment(analysis_id),
        _sanitize_segment(filename),
    )


def artifact_key(analysis_id: str, artifact_type: str, extension: str = "") -> str:
    """Object key for a generated artifact (visualization, report, ...).

    Layout: artifacts/<analysis>/<type>.<ext>
    """
    ext = _sanitize_segment(extension).lstrip(".") if extension else ""
    suffix = f".{ext}" if ext else ""
    return "artifacts/{}/{}{}".format(
        _sanitize_segment(analysis_id),
        _sanitize_segment(artifact_type),
        suffix,
    )


class ObjectStore(ABC):
    """Abstract object store: put / get / delete / presigned_url / ping.

    All operations are asynchronous. Concrete backends run any blocking SDK
    calls through ``asyncio.to_thread`` so they never block the event loop.

    Subclasses MUST NOT log credentials, signatures or presigned URLs.
    """

    @abstractmethod
    async def put(
        self,
        key: str,
        data: bytes,
        content_type: str = "application/octet-stream",
    ) -> str:
        """Store ``data`` at ``key``; return the key."""
        raise NotImplementedError

    @abstractmethod
    async def get(self, key: str) -> bytes:
        """Return the bytes stored at ``key``."""
        raise NotImplementedError

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Delete the object at ``key``. No-op if it does not exist."""
        raise NotImplementedError

    @abstractmethod
    async def presigned_url(self, key: str, expires_in: int = 300) -> Optional[str]:
        """Return a presigned URL for ``key`` or None if the backend cannot
        produce one (e.g. local storage)."""
        raise NotImplementedError

    @abstractmethod
    async def ping(self) -> bool:
        """Return True if the store is reachable, False otherwise. Must not
        raise for a mere connectivity failure."""
        raise NotImplementedError
