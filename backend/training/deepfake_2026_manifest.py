"""Build a validated v2 manifest for the verified Deepfake Detection 2026 data."""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any, cast
from urllib.parse import urlsplit

from PIL import Image, UnidentifiedImageError

from backend.training.kaggle_datasets import (
    DATASET_SPECS,
    IMAGE_CONTENT_TYPES,
    KaggleDatasetError,
    safe_stem,
    sha256_file,
    sha256_url,
)
from backend.training.manifest import validate_row
from backend.training.manifest_schema import REQUIRED_COLUMNS, TASKS

DATASET_KEY = "deepfake_2026"
DATASET_SLUG = DATASET_SPECS[DATASET_KEY]["slug"]
RAW_LABEL_MAPPING = {"REAL": 1, "FAKE": 0}
NORMALIZED_LABEL_MAPPING = {"REAL": 0, "FAKE": 1}
SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}
NEAR_DUPLICATE_HAMMING_THRESHOLD = 4
MAX_NEAR_DUPLICATE_EXAMPLES = 100

MANIFEST_COLUMNS = (
    "path",
    "label",
    "label_name",
    "task",
    "dataset",
    "dataset_version",
    "source",
    "access_terms",
    "acquired_on",
    "role",
    "group_key",
    "group_key_quality",
    "width",
    "height",
    "format",
    "sha256",
    "generator_or_method",
    "compression_note",
    "size_bytes",
    "source_image_id",
    "source_label",
    "source_label_numeric",
    "source_url",
    "source_category",
    "gender",
    "age_group",
    "image_quality",
    "reported_resolution",
    "confidence_score",
    "detection_difficulty",
    "official_split",
    "date_collected",
    "source_dataset_version",
    "source_year",
)
if not set(REQUIRED_COLUMNS).issubset(MANIFEST_COLUMNS):
    raise RuntimeError("Dataset A manifest columns do not satisfy the shared v2 schema.")

SPLIT_COLUMNS = (
    "source_image_id",
    "official_split",
    "role",
    "source_label",
    "source_label_numeric",
    "label",
    "label_name",
    "sha256",
)


def _string_keyed_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise KaggleDatasetError(f"Dataset report field {field!r} must be an object.")
    return {str(key): item for key, item in cast(dict[str, Any], value).items()}


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KaggleDatasetError(f"Unable to read required JSON report: {path}") from exc
    return _string_keyed_mapping(value, str(path))


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")


def _write_new_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _image_metadata(
    image_dir: Path,
    row: dict[str, str],
) -> tuple[dict[str, Any] | None, str | None]:
    image_id = str(row.get("image_id") or "").strip()
    image_url = str(row.get("image_url") or "").strip()
    marker_path = image_dir / f"{safe_stem(image_id)}.image.json"
    if not marker_path.is_file():
        return None, "missing_completed_image_marker"
    try:
        marker = _read_json(marker_path)
    except KaggleDatasetError as exc:
        return None, str(exc)
    if marker.get("url_sha256") != sha256_url(image_url):
        return None, "completed_marker_source_url_mismatch"
    filename = marker.get("filename")
    if not isinstance(filename, str) or Path(filename).name != filename:
        return None, "completed_marker_has_unsafe_filename"
    image_path = image_dir / filename
    if not image_path.is_file():
        return None, "completed_marker_image_missing"
    try:
        size_bytes = image_path.stat().st_size
        sha256 = sha256_file(image_path)
        if size_bytes != marker.get("size_bytes") or sha256 != marker.get("sha256"):
            return None, "image_size_or_sha256_mismatch"
        content_type = str(marker.get("content_type") or "").lower()
        if content_type not in IMAGE_CONTENT_TYPES:
            return None, "unsupported_recorded_content_type"
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image.load()
            image_format = image.format or ""
            width, height = image.size
            rgb_pixels = image.convert("RGB").tobytes()
        if IMAGE_CONTENT_TYPES[content_type][1] != image_format.upper():
            return None, "decoded_format_content_type_mismatch"
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        return None, f"image_decode_failed:{type(exc).__name__}"

    pixel_sha256 = hashlib.sha256(rgb_pixels).hexdigest()
    return (
        {
            "image_path": image_path,
            "filename": filename,
            "size_bytes": size_bytes,
            "sha256": sha256,
            "format": image_format,
            "width": width,
            "height": height,
            "pixel_sha256": pixel_sha256,
            "dhash": _difference_hash(image_path),
        },
        None,
    )


def _difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    value = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            right = pixels[row * 9 + column + 1]
            value = (value << 1) | int(left > right)
    return value


def _group_duplicates(
    rows: list[dict[str, Any]],
    key: str,
) -> list[list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[str(row[key])].append(row)
    return [group for group in groups.values() if len(group) > 1]


def _cross_split_groups(groups: list[list[dict[str, Any]]]) -> list[list[dict[str, Any]]]:
    return [
        group for group in groups
        if len({str(row["role"]) for row in group}) > 1
    ]


def _near_duplicate_candidates(rows: list[dict[str, Any]]) -> tuple[int, list[dict[str, Any]]]:
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_split[str(row["role"])].append(row)

    count = 0
    examples: list[dict[str, Any]] = []
    split_names = [name for name in ("train", "val", "test") if by_split.get(name)]
    for left_split, right_split in itertools.combinations(split_names, 2):
        for left in by_split[left_split]:
            for right in by_split[right_split]:
                if left["pixel_sha256"] == right["pixel_sha256"]:
                    continue
                distance = (int(left["dhash"]) ^ int(right["dhash"])).bit_count()
                if distance <= NEAR_DUPLICATE_HAMMING_THRESHOLD:
                    count += 1
                    if len(examples) < MAX_NEAR_DUPLICATE_EXAMPLES:
                        examples.append(
                            {
                                "left_image_id": left["source_image_id"],
                                "left_split": left["role"],
                                "left_label": left["source_label"],
                                "right_image_id": right["source_image_id"],
                                "right_split": right["role"],
                                "right_label": right["source_label"],
                                "dhash_hamming_distance": distance,
                                "manual_review_required": True,
                            }
                        )
    return count, examples


def _source_records(path: Path) -> tuple[list[dict[str, str]], list[str]]:
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            columns = list(reader.fieldnames or [])
            rows = list(reader)
    except OSError as exc:
        raise KaggleDatasetError(f"Unable to read source metadata CSV: {path}") from exc
    required = {"image_id", "image_url", "label", "label_numeric", "dataset_split"}
    missing = sorted(required - set(columns))
    if missing:
        raise KaggleDatasetError(
            "Face metadata is missing required columns: " + ", ".join(missing)
        )
    ids = [str(row.get("image_id") or "").strip() for row in rows]
    if any(not value for value in ids) or len(ids) != len(set(ids)):
        raise KaggleDatasetError("Face metadata contains blank or duplicate image_id values.")
    return rows, columns


def build_manifest(
    staging_dir: str | Path,
    output_dir: str | Path | None = None,
    *,
    acquired_on: str | None = None,
    dataset_version: str | None = None,
) -> dict[str, Any]:
    """Create the v2 manifest and auditable split/validation summaries."""

    dataset_dir = Path(staging_dir) / DATASET_KEY
    if dataset_version:
        dataset_root = dataset_dir / f"v{dataset_version}"
    else:
        report_paths = sorted(dataset_dir.glob("v*/download-report.json"))
        if len(report_paths) != 1:
            raise KaggleDatasetError(
                "Select --dataset-version when staging has zero or multiple verified versions."
            )
        dataset_root = report_paths[0].parent
    download_report = _read_json(dataset_root / "download-report.json")
    identity = _string_keyed_mapping(
        download_report.get("dataset_identity"),
        "dataset_identity",
    )
    if identity.get("slug") != DATASET_SLUG:
        raise KaggleDatasetError("Staged download report does not match the requested Kaggle slug.")
    version = identity.get("version")
    if version is None:
        raise KaggleDatasetError("Kaggle dataset version is unavailable; refusing to invent one.")
    if dataset_root.name != f"v{version}":
        raise KaggleDatasetError("Staging directory version does not match Kaggle metadata.")
    source_csv = dataset_root / "extracted" / "FINAL_DATASET.csv"
    image_dir = dataset_root / "images"
    source_rows, source_columns = _source_records(source_csv)
    metadata = _string_keyed_mapping(
        download_report.get("metadata"),
        "metadata",
    )
    declared_count = metadata.get("record_count")
    if declared_count is not None and int(declared_count) != len(source_rows):
        raise KaggleDatasetError("Staged CSV record count differs from the download report.")
    if "face_manipulation" not in TASKS:
        raise RuntimeError("Face dataset task is not supported by the v2 manifest schema.")
    output_root = Path(output_dir) if output_dir is not None else dataset_root / "manifests"
    acquired_date = acquired_on or datetime.now(timezone.utc).date().isoformat()
    license_name = str(identity.get("license_name") or "unknown")

    original_split_counts: Counter[str] = Counter()
    original_label_counts: Counter[str] = Counter()
    valid_rows: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []
    image_failure_reasons: Counter[str] = Counter()
    for row in source_rows:
        image_id = str(row.get("image_id") or "").strip()
        source_label = str(row.get("label") or "").strip().upper()
        split_source = str(row.get("dataset_split") or "").strip().lower()
        split = "val" if split_source == "validation" else split_source
        try:
            raw_numeric = int(str(row.get("label_numeric") or "").strip())
        except ValueError:
            raw_numeric = -1
        original_split_counts[split] += 1
        original_label_counts[source_label] += 1
        if source_label not in RAW_LABEL_MAPPING or raw_numeric != RAW_LABEL_MAPPING.get(source_label):
            failed_records.append(
                {
                    "source_image_id": image_id,
                    "source_url": str(row.get("image_url") or "").strip(),
                    "source_label": source_label,
                    "source_label_numeric": raw_numeric,
                    "official_split": split,
                    "failure_reason": "source_label_pair_invalid",
                }
            )
            image_failure_reasons["source_label_pair_invalid"] += 1
            continue
        if split not in {"train", "val", "test"}:
            failed_records.append(
                {
                    "source_image_id": image_id,
                    "source_url": str(row.get("image_url") or "").strip(),
                    "source_label": source_label,
                    "source_label_numeric": raw_numeric,
                    "official_split": split,
                    "failure_reason": "unknown_official_split",
                }
            )
            image_failure_reasons["unknown_official_split"] += 1
            continue

        image_metadata, failure = _image_metadata(image_dir, row)
        if failure is not None or image_metadata is None:
            reason = failure or "image_not_validated"
            failed_records.append(
                {
                    "source_image_id": image_id,
                    "source_url": str(row.get("image_url") or "").strip(),
                    "source_host": urlsplit(
                        str(row.get("image_url") or "").strip()
                    ).hostname or "",
                    "source_label": source_label,
                    "source_label_numeric": raw_numeric,
                    "official_split": split,
                    "failure_reason": reason,
                }
            )
            image_failure_reasons[reason] += 1
            continue

        normalized_label = NORMALIZED_LABEL_MAPPING[source_label]
        valid_rows.append(
            {
                **image_metadata,
                "source_image_id": image_id,
                "source_url": str(row.get("image_url") or "").strip(),
                "source_label": source_label,
                "source_label_numeric": raw_numeric,
                "label": normalized_label,
                "label_name": source_label.lower(),
                "task": "face_manipulation",
                "dataset": DATASET_KEY,
                "dataset_version": str(version),
                "source": str(row.get("source") or ""),
                "access_terms": license_name,
                "acquired_on": acquired_date,
                "group_key": "",
                "group_key_quality": "unavailable",
                "role": split,
                "official_split": split_source,
                "source_category": str(row.get("category") or ""),
                "generator_or_method": str(row.get("fake_method") or ""),
                "gender": str(row.get("gender") or ""),
                "age_group": str(row.get("age_group") or ""),
                "image_quality": str(row.get("image_quality") or ""),
                "reported_resolution": str(row.get("resolution") or ""),
                "confidence_score": str(row.get("confidence_score") or ""),
                "detection_difficulty": str(row.get("detection_difficulty") or ""),
                "date_collected": str(row.get("date_collected") or ""),
                "source_dataset_version": str(row.get("version") or ""),
                "source_year": str(row.get("year") or ""),
                "compression_note": "",
            }
        )

    sha_groups = _group_duplicates(valid_rows, "sha256")
    pixel_groups = _group_duplicates(valid_rows, "pixel_sha256")
    cross_split_sha_groups = _cross_split_groups(sha_groups)
    cross_split_pixel_groups = _cross_split_groups(pixel_groups)
    near_duplicate_count, near_duplicate_examples = _near_duplicate_candidates(valid_rows)

    duplicate_exclusions: list[dict[str, Any]] = []
    retained: list[dict[str, Any]] = []
    for group in pixel_groups:
        labels = {int(row["label"]) for row in group}
        if len(labels) > 1:
            duplicate_exclusions.append(
                {
                    "pixel_sha256": group[0]["pixel_sha256"],
                    "reason": "identical_decoded_pixels_have_conflicting_labels",
                    "excluded_image_ids": sorted(row["source_image_id"] for row in group),
                    "roles": sorted({row["role"] for row in group}),
                }
            )
            continue
        ordered = sorted(
            group,
            key=lambda row: (
                SPLIT_PRIORITY[str(row["role"])],
                str(row["source_image_id"]),
            ),
        )
        retained.append(ordered[0])
        for duplicate in ordered[1:]:
            duplicate_exclusions.append(
                {
                    "pixel_sha256": duplicate["pixel_sha256"],
                    "reason": "duplicate_pixels_kept_in_highest_priority_official_split",
                    "kept_image_id": ordered[0]["source_image_id"],
                    "kept_role": ordered[0]["role"],
                    "excluded_image_ids": [duplicate["source_image_id"]],
                    "roles": [duplicate["role"]],
                }
            )
    duplicate_row_ids = {
        image_id
        for exclusion in duplicate_exclusions
        for image_id in exclusion["excluded_image_ids"]
    }
    grouped_image_ids = {
        row["source_image_id"]
        for group in pixel_groups
        for row in group
    }
    retained.extend(
        row
        for row in valid_rows
        if row["source_image_id"] not in grouped_image_ids
    )
    retained.sort(key=lambda row: (SPLIT_PRIORITY[row["role"]], row["source_image_id"]))

    manifest_rows: list[dict[str, Any]] = []
    split_rows: dict[str, list[dict[str, Any]]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    split_manifest_rows: list[dict[str, Any]] = []
    dimensions: Counter[str] = Counter()
    formats: Counter[str] = Counter()
    for row in retained:
        manifest_row: dict[str, Any] = {
            **row,
            "path": f"../images/{row['filename']}",
        }
        manifest_rows.append(manifest_row)
        split_rows[str(row["role"])].append(manifest_row)
        split_manifest_rows.append(
            {
                "source_image_id": row["source_image_id"],
                "official_split": row["official_split"],
                "role": row["role"],
                "source_label": row["source_label"],
                "source_label_numeric": row["source_label_numeric"],
                "label": row["label"],
                "label_name": row["label_name"],
                "sha256": row["sha256"],
            }
        )
        dimensions[f"{row['width']}x{row['height']}"] += 1
        formats[str(row["format"]).upper()] += 1

    split_counts = {
        name: len(rows)
        for name, rows in split_rows.items()
    }
    training_ready = all(
        rows and {int(row["label"]) for row in rows} == {0, 1}
        for rows in split_rows.values()
    )
    class_counts = {
        name: {
            "REAL": sum(int(row["label"]) == 0 for row in rows),
            "FAKE": sum(int(row["label"]) == 1 for row in rows),
        }
        for name, rows in split_rows.items()
    }
    decoded_widths = [int(row["width"]) for row in retained]
    decoded_heights = [int(row["height"]) for row in retained]
    source_count = len(source_rows)
    accounted_count = len(retained) + len(duplicate_row_ids) + len(failed_records)
    if accounted_count != source_count:
        raise KaggleDatasetError(
            "Manifest accounting mismatch; refusing to write an incomplete summary."
        )
    output_root.mkdir(parents=True, exist_ok=False)
    manifest_path = output_root / "deepfake_2026_manifest.csv"
    for line_no, row in enumerate(manifest_rows, start=2):
        validate_row(row, line_no)
    _write_new_csv(manifest_path, manifest_rows, MANIFEST_COLUMNS)
    split_path = output_root / "deepfake_2026_splits.csv"
    _write_new_csv(split_path, split_manifest_rows, SPLIT_COLUMNS)
    split_paths: dict[str, Path] = {}
    for split_name, rows in split_rows.items():
        path = output_root / f"{split_name}.csv"
        _write_new_csv(path, rows, MANIFEST_COLUMNS)
        split_paths[split_name] = path
    failed_path = output_root / "deepfake_2026_failed_records.csv"
    _write_new_csv(
        failed_path,
        failed_records,
        (
            "source_image_id",
            "source_url",
            "source_host",
            "source_label",
            "source_label_numeric",
            "official_split",
            "failure_reason",
        ),
    )

    manifest_hash = sha256_file(manifest_path)
    split_hash = sha256_file(split_path)
    summary: dict[str, Any] = {
        "report_type": "dataset_manifest_summary",
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_identity": identity,
        "source_url": f"https://www.kaggle.com/datasets/{DATASET_SLUG}",
        "license": license_name,
        "source_record_count": source_count,
        "official_label_counts": dict(sorted(original_label_counts.items())),
        "valid_decoded_image_count_before_deduplication": len(valid_rows),
        "valid_decoded_image_bytes_before_deduplication": sum(
            int(row["size_bytes"]) for row in valid_rows
        ),
        "manifest_record_count_after_deduplication": len(retained),
        "manifest_image_bytes_after_deduplication": sum(
            int(row["size_bytes"]) for row in retained
        ),
        "training_ready": training_ready,
        "failed_or_missing_record_count": len(failed_records),
        "duplicate_excluded_record_count": len(duplicate_row_ids),
        "source_label_mapping": RAW_LABEL_MAPPING,
        "normalized_label_mapping": NORMALIZED_LABEL_MAPPING,
        "class_to_idx": {"real": 0, "fake": 1},
        "official_split_counts": dict(sorted(original_split_counts.items())),
        "manifest_split_counts": split_counts,
        "class_counts_by_split": class_counts,
        "dataset_manifest_hash": manifest_hash,
        "split_manifest_hash": split_hash,
        "manifest_files": {
            "combined": manifest_path.name,
            "splits": split_path.name,
            "train": split_paths["train"].name,
            "val": split_paths["val"].name,
            "test": split_paths["test"].name,
            "failed_records": failed_path.name,
        },
        "metadata_schema": {
            "source_columns": source_columns,
            "unavailable_fields": [
                name
                for name in (
                    "source_video_id",
                    "video_id",
                    "identity_id",
                    "stable_source_id",
                    "generator",
                    "prompt",
                )
                if name not in source_columns
            ],
            "group_key_quality": "unavailable",
        },
        "dimension_statistics": {
            "counts": dict(sorted(dimensions.items())),
            "median_width": median(decoded_widths) if decoded_widths else None,
            "median_height": median(decoded_heights) if decoded_heights else None,
            "reported_source_resolution_is_not_used_for_decoding": True,
        },
        "format_counts": dict(sorted(formats.items())),
        "validation": {
            "failed_image_reasons": dict(sorted(image_failure_reasons.items())),
            "exact_sha256_duplicate_groups": len(sha_groups),
            "exact_sha256_duplicate_extra_records": sum(len(group) - 1 for group in sha_groups),
            "cross_split_sha256_duplicate_groups": len(cross_split_sha_groups),
            "decoded_pixel_duplicate_groups": len(pixel_groups),
            "cross_split_decoded_pixel_duplicate_groups": len(cross_split_pixel_groups),
            "near_duplicate_cross_split_candidate_pairs": near_duplicate_count,
            "near_duplicate_method": (
                f"64-bit dHash; Hamming distance <= {NEAR_DUPLICATE_HAMMING_THRESHOLD}; "
                "candidates require manual review and are not automatically excluded."
            ),
            "near_duplicate_examples": near_duplicate_examples,
            "duplicate_resolution_policy": (
                "For identical decoded pixels, conflicting-label groups are excluded; "
                "same-label groups retain one record in the highest-priority official "
                "split (test, then val, then train) and exclude remaining duplicates."
            ),
            "duplicate_exclusions": duplicate_exclusions,
            "no_synthetic_group_ids_created": True,
        },
    }
    split_report: dict[str, Any] = {
        "report_type": "dataset_split_and_validation_report",
        "created_at_utc": summary["created_at_utc"],
        "dataset_slug": DATASET_SLUG,
        "source_record_count": source_count,
        "official_split_counts": dict(sorted(original_split_counts.items())),
        "manifest_split_counts": split_counts,
        "class_counts_by_split": class_counts,
        "grouping": {
            "source_video_ids": "unavailable",
            "identity_ids": "unavailable",
            "stable_source_ids": "unavailable",
            "group_key": "",
            "group_key_quality": "unavailable",
            "leakage_safe_grouped_split": False,
            "statement": (
                "The source metadata does not provide source video, video, identity, "
                "or stable source IDs. Official train/val/test roles are retained for "
                "valid non-duplicate records; no grouping IDs were fabricated."
            ),
        },
        "validation": summary["validation"],
        "failed_or_missing_records": {
            "count": len(failed_records),
            "file": failed_path.name,
            "reason_counts": dict(sorted(image_failure_reasons.items())),
        },
        "dataset_manifest_hash": manifest_hash,
        "split_manifest_hash": split_hash,
    }
    _write_new_json(output_root / "deepfake_2026_summary.json", summary)
    _write_new_json(output_root / "deepfake_2026_split_report.json", split_report)
    return {
        "summary": summary,
        "split_report": split_report,
        "output_dir": str(output_root),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--staging-dir",
        type=Path,
        default=Path("external_datasets/_staging/kaggle"),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--dataset-version")
    args = parser.parse_args(argv)
    try:
        result = build_manifest(
            args.staging_dir,
            args.output_dir,
            dataset_version=args.dataset_version,
        )
    except (KaggleDatasetError, OSError, ValueError) as exc:
        print(f"Dataset A manifest generation failed: {exc}")
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
