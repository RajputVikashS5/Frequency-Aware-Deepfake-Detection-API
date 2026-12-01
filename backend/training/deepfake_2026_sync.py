"""Verified Cloudflare R2 synchronization for Dataset A artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, cast

from PIL import Image, UnidentifiedImageError

from backend.app.r2 import R2ArtifactStore
from backend.training.deepfake_2026_manifest import DATASET_KEY, DATASET_SLUG
from backend.training.kaggle_datasets import (
    IMAGE_CONTENT_TYPES,
    safe_stem,
    sha256_file,
    sha256_url,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
R2_UPLOAD_WORKERS = 8
_INSPECTION_JSON = _PROJECT_ROOT / "reports" / "datasets" / "deepfake_2026_inspection.json"
_INSPECTION_MD = _PROJECT_ROOT / "reports" / "datasets" / "deepfake_2026_inspection.md"


def _string_keyed_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Dataset report field {field!r} must be an object.")
    return {str(key): item for key, item in cast(dict[str, Any], value).items()}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read required JSON file: {path}") from exc
    return _string_keyed_mapping(value, str(path))


def _upload(
    store: R2ArtifactStore,
    path: Path,
    key: str,
    *,
    role: str,
    version: str,
) -> dict[str, Any]:
    result = store.upload_artifact_verified(
        path,
        key,
        reuse_identical=True,
        metadata={
            "dataset_slug": DATASET_SLUG,
            "dataset_version": version,
            "artifact_role": role,
        },
    )
    return {
        "key": result.key,
        "size_bytes": result.size_bytes,
        "sha256": result.sha256,
        "content_type": result.content_type,
    }


def _image_record_is_valid(image_dir: Path, record: dict[str, Any]) -> Path:
    filename = record.get("filename")
    image_id = str(record.get("image_id") or "")
    image_url = str(record.get("image_url") or "")
    if (
        not isinstance(filename, str)
        or Path(filename).name != filename
        or not image_id
        or not image_url
    ):
        raise ValueError("Download progress contains an unsafe or incomplete image record.")
    image_path = image_dir / filename
    marker_path = image_dir / f"{safe_stem(image_id)}.image.json"
    if not image_path.is_file() or not marker_path.is_file():
        raise FileNotFoundError(f"Validated image or completion marker is missing: {image_id}")
    marker = _read_json(marker_path)
    if (
        marker.get("url_sha256") != sha256_url(image_url)
        or marker.get("filename") != filename
        or marker.get("size_bytes") != image_path.stat().st_size
        or marker.get("sha256") != sha256_file(image_path)
    ):
        raise ValueError(f"Local image marker or content hash does not match: {image_id}")
    content_type = str(marker.get("content_type") or "").lower()
    if content_type not in IMAGE_CONTENT_TYPES:
        raise ValueError(f"Local image marker has an unsupported content type: {image_id}")
    if (
        marker.get("size_bytes") != record.get("size_bytes")
        or marker.get("sha256") != record.get("sha256")
    ):
        raise ValueError(f"Progress log image metadata does not match the file: {image_id}")
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image.load()
            if (
                image.format != record.get("format")
                or IMAGE_CONTENT_TYPES[content_type][1] != image.format
                or image.width != record.get("width")
                or image.height != record.get("height")
            ):
                raise ValueError(f"Decoded image metadata does not match: {image_id}")
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Downloaded image does not decode: {image_id}") from exc
    return image_path


def sync_raw(
    staging_dir: str | Path,
    *,
    store: R2ArtifactStore | None = None,
    inspection_json: str | Path = _INSPECTION_JSON,
    inspection_markdown: str | Path = _INSPECTION_MD,
) -> dict[str, Any]:
    """Upload the verified source archive, successful URL images, and Stage 2 report."""

    root = Path(staging_dir) / DATASET_KEY / "v1"
    report_path = root / "download-report.json"
    report = _read_json(report_path)
    identity = _string_keyed_mapping(
        report.get("dataset_identity"),
        "dataset_identity",
    )
    version = str(identity.get("version") or "")
    if identity.get("slug") != DATASET_SLUG or version != "1":
        raise ValueError("Staged download report has an unexpected Dataset A identity/version.")

    archive_path = root / "archive" / "deepfake-detection-dataset-2026.zip"
    sidecar_path = Path(f"{archive_path}.kaggle.json")
    sidecar = _read_json(sidecar_path)
    expected_archive = _string_keyed_mapping(report.get("archive"), "archive")
    if (
        sidecar.get("dataset_ref") != DATASET_SLUG
        or sidecar.get("dataset_version") != int(version)
        or sidecar.get("archive_sha256") != expected_archive.get("sha256")
        or sidecar.get("archive_size_bytes") != expected_archive.get("size_bytes")
    ):
        raise ValueError("Staged archive provenance does not match the verified download report.")
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Staged Kaggle archive failed CRC verification.")
        members = [member for member in archive.infolist() if not member.is_dir()]
        if len(members) != 1 or members[0].filename != "FINAL_DATASET.csv":
            raise ValueError("Staged Kaggle archive members differ from the inspected listing.")
        file_listing = _string_keyed_mapping(
            report.get("file_listing"),
            "file_listing",
        )
        expected_csv_bytes = file_listing.get("file_payload_bytes")
        if members[0].file_size != expected_csv_bytes:
            raise ValueError("Staged Kaggle archive member size differs from the inspected listing.")

    progress_path = Path(str(report.get("progress_log") or ""))
    if not progress_path.is_file():
        raise FileNotFoundError("Full-download progress log is missing.")
    records: list[dict[str, Any]] = []
    with progress_path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            try:
                record: Any = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid progress log JSON at line {line_no}.") from exc
            if not isinstance(record, dict):
                raise ValueError(f"Progress log entry at line {line_no} is not an object.")
            records.append(
                {
                    str(key): value
                    for key, value in cast(dict[str, Any], record).items()
                }
            )
    metadata = _string_keyed_mapping(report.get("metadata"), "metadata")
    expected_count = metadata.get("record_count")
    image_ids = [str(record.get("image_id") or "") for record in records]
    if (
        expected_count != len(records)
        or len(image_ids) != len(set(image_ids))
        or any(not image_id for image_id in image_ids)
    ):
        raise ValueError("Progress log does not account for each source record exactly once.")

    image_dir = root / "images"
    successful = [
        record for record in records
        if record.get("status") in {"downloaded", "reused"}
    ]
    failed = [record for record in records if record.get("status") == "failed"]
    if len(successful) + len(failed) != len(records):
        raise ValueError("Progress log contains an unknown image status.")
    validated_paths = [
        _image_record_is_valid(image_dir, record)
        for record in successful
    ]

    r2 = store or R2ArtifactStore()
    r2.verify_connection()
    uploaded: list[dict[str, Any]] = []
    objects: list[tuple[Path, str, str]] = [
        (
            archive_path,
            r2.dataset_object_key(
                "raw", DATASET_SLUG, version, f"archive/{archive_path.name}"
            ),
            "source_archive",
        )
    ]
    objects.extend(
        (
            path,
            r2.dataset_object_key(
                "raw", DATASET_SLUG, version, f"images/{path.name}"
            ),
            "source_image",
        )
        for path in validated_paths
    )
    with ThreadPoolExecutor(max_workers=R2_UPLOAD_WORKERS) as executor:
        futures = [
            executor.submit(_upload, r2, path, key, role=role, version=version)
            for path, key, role in objects
        ]
        for index, future in enumerate(as_completed(futures), start=1):
            uploaded.append(future.result())
            if index % 100 == 0 or index == len(objects):
                print(
                    f"R2 raw artifacts: {index}/{len(objects)} verified",
                    flush=True,
                )

    report_objects = [
        (Path(inspection_json), "inspection.json", "stage2_inspection_json"),
        (Path(inspection_markdown), "inspection.md", "stage2_inspection_markdown"),
        (report_path, "download-report.json", "download_report"),
        (progress_path, progress_path.name, "download_progress_log"),
    ]
    uploaded_reports: list[dict[str, Any]] = []
    for path, relative_name, role in report_objects:
        if not path.is_file():
            raise FileNotFoundError(f"Required Stage 6 report is missing: {path}")
        key = r2.dataset_object_key("reports", DATASET_SLUG, version, relative_name)
        uploaded_reports.append(_upload(r2, path, key, role=role, version=version))

    return {
        "dataset_slug": DATASET_SLUG,
        "dataset_version": version,
        "source_records": len(records),
        "successful_images": len(successful),
        "failed_images": len(failed),
        "raw_objects_verified": len(uploaded),
        "raw_objects": uploaded,
        "report_objects_verified": len(uploaded_reports),
        "report_objects": uploaded_reports,
        "r2_bucket_reachable": True,
    }


def sync_manifest(
    manifest_dir: str | Path,
    *,
    store: R2ArtifactStore | None = None,
    dataset_version: str = "1",
) -> dict[str, Any]:
    """Upload manifest/split files and summary reports without overwrite."""

    directory = Path(manifest_dir)
    summary_path = directory / "deepfake_2026_summary.json"
    summary = _read_json(summary_path)
    identity = _string_keyed_mapping(
        summary.get("dataset_identity"),
        "dataset_identity",
    )
    if identity.get("slug") != DATASET_SLUG:
        raise ValueError("Manifest summary does not match the requested Kaggle slug.")
    if str(identity.get("version")) != dataset_version:
        raise ValueError("Manifest dataset version does not match the requested R2 prefix.")
    manifest_path = directory / "deepfake_2026_manifest.csv"
    split_path = directory / "deepfake_2026_splits.csv"
    if (
        sha256_file(manifest_path) != summary.get("dataset_manifest_hash")
        or sha256_file(split_path) != summary.get("split_manifest_hash")
    ):
        raise ValueError("Manifest artifact hashes do not match the generated summary.")

    manifest_names = (
        "deepfake_2026_manifest.csv",
        "deepfake_2026_splits.csv",
        "deepfake_2026_failed_records.csv",
        "train.csv",
        "val.csv",
        "test.csv",
    )
    report_names = (
        "deepfake_2026_summary.json",
        "deepfake_2026_split_report.json",
    )
    r2 = store or R2ArtifactStore()
    r2.verify_connection()
    results: list[dict[str, Any]] = []
    for name in manifest_names:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Manifest artifact is missing: {path}")
        key = r2.dataset_object_key(
            "manifests", DATASET_SLUG, dataset_version, name
        )
        results.append(_upload(r2, path, key, role="dataset_manifest", version=dataset_version))
    for name in report_names:
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Manifest validation report is missing: {path}")
        key = r2.dataset_object_key(
            "reports", DATASET_SLUG, dataset_version, name
        )
        results.append(_upload(r2, path, key, role="validation_report", version=dataset_version))
    return {
        "dataset_slug": DATASET_SLUG,
        "dataset_version": dataset_version,
        "objects_verified": len(results),
        "processed_artifacts_uploaded": 0,
        "objects": results,
    }


def prepare_verified_cache(
    manifest_dir: str | Path,
    *,
    store: R2ArtifactStore | None = None,
    dataset_version: str = "1",
    max_records: int | None = None,
) -> dict[str, Any]:
    """Verify or retrieve manifest images once before training; epochs read local files."""

    directory = Path(manifest_dir)
    manifest_path = directory / "deepfake_2026_manifest.csv"
    r2 = store or R2ArtifactStore()
    checked = 0
    reused = 0
    downloaded = 0
    selected_paths: set[str] | None = None
    if max_records is not None:
        from backend.training.rgb_baseline import read_manifest

        selected_paths = {
            row.path
            for split in ("train", "val", "test")
            for row in read_manifest(
                directory / f"{split}.csv",
                split,
                max_records=max_records,
                expected_task="face_manipulation",
            )
        }
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            relative_path = str(row.get("path") or "")
            if selected_paths is not None and relative_path not in selected_paths:
                continue
            if not relative_path or Path(relative_path).is_absolute():
                raise ValueError("Manifest contains an invalid local cache path.")
            destination = (directory / relative_path).resolve()
            expected_image_dir = (directory.parent / "images").resolve()
            if destination.parent != expected_image_dir:
                raise ValueError("Manifest contains an unsafe local cache path.")
            sha256 = str(row.get("sha256") or "")
            size_bytes = int(row.get("size_bytes") or 0)
            key = r2.dataset_object_key(
                "raw",
                DATASET_SLUG,
                dataset_version,
                f"images/{destination.name}",
            )
            result = r2.download_artifact_cached(
                key,
                destination,
                expected_sha256=sha256,
                expected_size_bytes=size_bytes,
            )
            checked += 1
            if result.from_cache:
                reused += 1
            else:
                downloaded += 1
    return {
        "dataset_slug": DATASET_SLUG,
        "dataset_version": dataset_version,
        "checked_files": checked,
        "reused_local_cache_files": reused,
        "downloaded_missing_or_changed_files": downloaded,
        "cache_scope": "balanced smoke subset" if max_records is not None else "full manifest",
        "training_uses_local_paths": True,
        "r2_transfers_per_epoch": 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    raw_parser = subparsers.add_parser("sync-raw")
    raw_parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("external_datasets/_staging/kaggle"),
    )
    manifest_parser = subparsers.add_parser("sync-manifest")
    manifest_parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("external_datasets/_staging/kaggle/deepfake_2026/v1/manifests"),
    )
    cache_parser = subparsers.add_parser("prepare-cache")
    cache_parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("external_datasets/_staging/kaggle/deepfake_2026/v1/manifests"),
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "sync-raw":
            result = sync_raw(args.staging_dir)
        elif args.command == "sync-manifest":
            result = sync_manifest(args.manifest_dir)
        else:
            result = prepare_verified_cache(args.manifest_dir)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"Dataset A R2 operation failed: {exc}")
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
