"""Local filesystem object store — development and unit tests only.

Task 15C rule: there is NO fallback from S3 to local outside dev. Local
storage is chosen by configuration only (``file_storage_type == "local"``),
which Settings already rejects outside dev. This class therefore never
silently substitutes for a cloud store.

Safety:
- Every key is resolved against the store root and rejected if it escapes it
  (``..`` traversal, absolute paths, symlinks that climb out).
- ``ping`` returns True when the root directory is usable.
- ``presigned_url`` returns None (a local path cannot be signed).
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Optional

from .base import ObjectStore

logger = logging.getLogger(__name__)


class LocalStore(ObjectStore):
    """Filesystem-backed store rooted at a single directory."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)

    def _resolve(self, key: str) -> Path:
        """Resolve ``key`` under the root; raise ValueError on traversal."""
        if not key:
            raise ValueError("Object key must be non-empty")
        # Reject absolute keys outright.
        candidate = Path(key)
        if candidate.is_absolute():
            raise ValueError("Object key must be relative to the store root")
        resolved = (self._root / candidate).resolve()
        if not resolved.is_relative_to(self._root):
            raise ValueError("Object key resolves outside the local store root")
        return resolved

    # ------------------------------------------------------------------
    # Blocking helpers
    # ------------------------------------------------------------------

    def _put_sync(self, key: str, data: bytes, content_type: str) -> str:
        path = self._resolve(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def _get_sync(self, key: str) -> bytes:
        path = self._resolve(key)
        return path.read_bytes()

    def _delete_sync(self, key: str) -> None:
        path = self._resolve(key)
        if path.exists() and path.is_file():
            path.unlink()

    def _ping_sync(self) -> bool:
        try:
            probe = self._root / ".probe"
            probe.write_text("ok")
            probe.unlink()
            return True
        except OSError:
            return False

    # ------------------------------------------------------------------
    # ObjectStore interface
    # ------------------------------------------------------------------

    async def put(
        self, key: str, data: bytes, content_type: str = "application/octet-stream"
    ) -> str:
        return await asyncio.to_thread(self._put_sync, key, data, content_type)

    async def get(self, key: str) -> bytes:
        return await asyncio.to_thread(self._get_sync, key)

    async def delete(self, key: str) -> None:
        await asyncio.to_thread(self._delete_sync, key)

    async def presigned_url(self, key: str, expires_in: int = 300) -> Optional[str]:
        # A local path has no URL to sign.
        return None

    async def ping(self) -> bool:
        return await asyncio.to_thread(self._ping_sync)
