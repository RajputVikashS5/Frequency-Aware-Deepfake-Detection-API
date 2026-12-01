"""Sync the verified Dataset B (AI vs. Human-Generated) artifacts to Cloudflare R2.

Uses the existing :class:`backend.app.r2.R2ArtifactStore` (multipart uploads,
exponential-backoff retries, SHA-256 + size verification, and collision-safe
``reuse_identical`` — existing objects are never force-overwritten).

Target key layout (owner-name dashed segment, one version path component)::

    spectraguard/datasets/raw/<owner-name>/<version>/<relative path>
    spectraguard/datasets/manifests/<owner-name>/<version>/<file>
    spectraguard/datasets/reports/<owner-name>/<version>/<file>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from backend.app.r2 import R2ArtifactStore, R2ConfigurationError, R2ObjectCollisionError
from backend.app.config import settings

DATASET_KEY = "ai_vs_human"
OWNED_NAME = "alessandrasala79-ai-vs-human-generated-dataset"

RAW_IMAGE_DIRS = ("train_data", "test_data_v2")
RAW_TOP_FILES = ("train.csv", "test.csv")
MANIFEST_FILES = (
    "ai_vs_human_manifest.csv",
    "train.csv",
    "val.csv",
    "test.csv",
    "ai_vs_human_failed_records.csv",
)
REPORT_FILES = (
    "ai_vs_human_summary.json",
    "ai_vs_human_split_report.json",
    "dataset-card.json",
)


def build_r2_key(category: str, version: str | int, relative_path: str) -> str:
    """Build a validated bucket-relative key under the dataset artifact layout."""
    if category not in {"raw", "manifests", "reports", "processed"}:
        raise ValueError(f"Unsupported R2 dataset category: {category!r}.")
    version_text = str(version)
    if not version_text or "/" in version_text or "\\" in version_text:
        raise ValueError("R2 dataset version must be a single path component.")
    cleaned = (relative_path or "").replace("\\", "/").lstrip("/")
    parts = cleaned.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        raise ValueError(f"Unsafe R2 relative path: {relative_path!r}.")
    if (relative_path or "").startswith("/") or (relative_path or "").startswith(".."):
        raise ValueError(f"Unsafe R2 relative path: {relative_path!r}.")
    return f"spectraguard/datasets/{category}/{OWNED_NAME}/{version_text}/{cleaned}"


def _progress(label: str) -> Callable[[int, int], None]:
    def report(done: int, total: int) -> None:
        print(f"[r2] {label} {min(done, total)}/{total} bytes", flush=True)
    return report


def _iter_raw_objects(cache_root: Path, version: str):
    """Yield (local_path, r2_key) for every raw dataset object, deterministically."""
    for name in RAW_TOP_FILES:
        path = cache_root / name
        if path.is_file():
            yield path, build_r2_key("raw", version, name)
    for image_dir in RAW_IMAGE_DIRS:
        dir_root = cache_root / image_dir
        if not dir_root.is_dir():
            continue
        for path in sorted(dir_root.rglob("*")):
            if not path.is_file():
                continue
            relative = f"{image_dir}/{path.relative_to(dir_root).as_posix()}"
            yield path, build_r2_key("raw", version, relative)


def sync_to_r2(
    cache_root: str | Path,
    manifest_dir: str | Path,
    version: str = "1",
    *,
    store: R2ArtifactStore | None = None,
    include_raw: bool = True,
) -> dict[str, Any]:
    """Upload raw images + manifests + reports to R2 (resumable, collision-safe)."""
    store = store or R2ArtifactStore(settings)
    cache_root = Path(cache_root).resolve()
    manifest_dir = Path(manifest_dir).resolve()

    results: dict[str, Any] = {
        "dataset": DATASET_KEY,
        "version": version,
        "r2_enabled": settings.r2_enabled,
        "uploaded": 0,
        "reused": 0,
        "collisions": [],
        "raw_objects": 0,
    }

    if include_raw:
        count = 0
        for path, key in _iter_raw_objects(cache_root, version):
            try:
                result = store.upload_artifact_verified(
                    path, key, reuse_identical=True, progress_callback=_progress(key)
                )
                results["uploaded"] += 1
                results["raw_objects"] += 1
            except R2ObjectCollisionError as exc:
                results["collisions"].append(str(exc))
                print(f"[r2] collision (skipped): {exc}", flush=True)
            count += 1
            if count % 1000 == 0:
                print(f"[r2] raw progress: {count} objects", flush=True)

    for name in MANIFEST_FILES:
        path = manifest_dir / name
        if not path.is_file():
            continue
        key = build_r2_key("manifests", version, name)
        try:
            store.upload_artifact_verified(
                path, key, reuse_identical=True, progress_callback=_progress(key)
            )
            results["uploaded"] += 1
        except R2ObjectCollisionError as exc:
            results["collisions"].append(str(exc))
    for name in REPORT_FILES:
        path = manifest_dir / name
        if not path.is_file():
            continue
        key = build_r2_key("reports", version, name)
        try:
            store.upload_artifact_verified(
                path, key, reuse_identical=True, progress_callback=_progress(key)
            )
            results["uploaded"] += 1
        except R2ObjectCollisionError as exc:
            results["collisions"].append(str(exc))

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-root", type=Path,
                        default=Path("external_datasets/_staging/kaggle/ai_vs_human/v1"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/metadata/ai_vs_human-v1"))
    parser.add_argument("--version", default="1")
    parser.add_argument("--no-raw", action="store_true",
                        help="Skip the (large) raw image upload; only sync manifests + reports.")
    args = parser.parse_args(argv)
    try:
        results = sync_to_r2(
            args.cache_root,
            args.manifest_dir,
            version=args.version,
            include_raw=not args.no_raw,
        )
    except R2ConfigurationError as exc:
        print(f"R2 sync unavailable: {exc}")
        return 1
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
