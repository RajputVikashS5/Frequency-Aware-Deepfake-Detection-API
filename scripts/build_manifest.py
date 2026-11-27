#!/usr/bin/env python3
"""Build a provenance-complete v2 image manifest from explicit metadata."""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.training.manifest import validate_row
from backend.training.manifest_schema import (
    COMPUTED_COLUMNS,
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    GROUP_KEY_QUALITIES,
    ROLES,
    TASKS,
)

IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)


def _resolve_mapping_path(root: Path, value: str, csv_path: Path, line_no: int) -> Path:
    mapping_path = Path(value)
    if not mapping_path.is_absolute():
        mapping_path = root / mapping_path
    resolved = mapping_path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(
            f"{csv_path}:line {line_no}: metadata path escapes image folder: {value!r}"
        ) from exc
    if not resolved.exists() or not (resolved.is_file() or resolved.is_dir()):
        raise ValueError(
            f"{csv_path}:line {line_no}: metadata path does not exist: {value!r}"
        )
    return resolved


def _read_metadata(root: Path, csv_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    metadata_rows: list[dict[str, Any]] = []
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing_columns = [column for column in REQUIRED_COLUMNS if column not in fields]
        if missing_columns:
            raise ValueError(
                f"{csv_path} is missing required metadata columns: "
                f"{', '.join(missing_columns)}"
            )
        for line_no, row in enumerate(reader, start=2):
            metadata_path = str(row.get("path") or "").strip()
            if not metadata_path:
                raise ValueError(f"{csv_path}:line {line_no}: path is required")
            row["__mapping_path__"] = _resolve_mapping_path(
                root, metadata_path, csv_path, line_no
            )
            row["__line_no__"] = line_no
            metadata_rows.append(row)
    if not metadata_rows:
        raise ValueError(f"{csv_path} contains no metadata rows")
    optional_metadata = [
        column
        for column in OPTIONAL_COLUMNS
        if column not in COMPUTED_COLUMNS
        and column in (reader.fieldnames or [])
    ]
    return metadata_rows, optional_metadata


def _metadata_for_image(
    image_path: Path,
    metadata_rows: list[dict[str, Any]],
    metadata_csv: Path,
) -> tuple[dict[str, Any], int]:
    matches = [
        row
        for row in metadata_rows
        if image_path == row["__mapping_path__"]
        or row["__mapping_path__"] in image_path.parents
    ]
    if not matches:
        raise ValueError(
            f"No metadata row maps image {image_path}; refusing to invent provenance"
        )
    if len(matches) > 1:
        lines = ", ".join(str(row["__line_no__"]) for row in matches)
        raise ValueError(
            f"{metadata_csv} has ambiguous mappings for {image_path} at lines {lines}"
        )
    return matches[0], int(matches[0]["__line_no__"])


def _validate_metadata(
    row: dict[str, Any], metadata_csv: Path, line_no: int
) -> tuple[str, int]:
    label_row = {
        "__file__": str(metadata_csv),
        "label_name": row.get("label_name"),
        "label": row.get("label"),
    }
    label_name, label = validate_row(label_row, line_no)
    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in {"path", "label", "label_name", "group_key"}
        and not str(row.get(column) or "").strip()
    ]
    if missing:
        raise ValueError(
            f"{metadata_csv}:line {line_no}: missing required metadata values: "
            f"{', '.join(missing)}"
        )
    task = str(row["task"]).strip()
    role = str(row["role"]).strip()
    group_quality = str(row["group_key_quality"]).strip()
    group_key = str(row.get("group_key") or "").strip()
    if task not in TASKS:
        raise ValueError(f"{metadata_csv}:line {line_no}: unsupported task={task!r}")
    if role not in ROLES:
        raise ValueError(f"{metadata_csv}:line {line_no}: unsupported role={role!r}")
    if group_quality not in GROUP_KEY_QUALITIES:
        raise ValueError(
            f"{metadata_csv}:line {line_no}: unsupported group_key_quality={group_quality!r}"
        )
    if group_quality == "real" and not group_key:
        raise ValueError(
            f"{metadata_csv}:line {line_no}: real group_key_quality requires group_key"
        )
    if group_quality == "unavailable" and group_key:
        raise ValueError(
            f"{metadata_csv}:line {line_no}: unavailable group_key_quality requires an empty group_key"
        )
    return label_name, label


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(
    image_folder: Path,
    metadata_csv: Path,
    output_path: Path,
) -> dict[str, Any]:
    root = image_folder.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {image_folder}")
    if not metadata_csv.is_file():
        raise FileNotFoundError(f"Metadata CSV does not exist: {metadata_csv}")
    corrupt_path = output_path.with_name(f"{output_path.stem}-corrupt-files.csv")
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {output_path}")
    if corrupt_path.exists():
        raise FileExistsError(f"Refusing to overwrite corrupt-file report: {corrupt_path}")

    metadata_rows, optional_metadata = _read_metadata(root, metadata_csv)
    matched_metadata: set[int] = set()
    rows: list[dict[str, Any]] = []
    corrupt_files: list[dict[str, str]] = []
    for image_path in sorted(root.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        image_path = image_path.resolve()
        metadata, line_no = _metadata_for_image(
            image_path, metadata_rows, metadata_csv
        )
        matched_metadata.add(line_no)
        label_name, label = _validate_metadata(metadata, metadata_csv, line_no)
        try:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                image.load()
                width, height = image.size
                image_format = image.format
            if not image_format:
                raise ValueError("image decoder did not identify a format")
            row = {
                column: str(metadata[column]).strip()
                for column in REQUIRED_COLUMNS
                if column not in {"path", "label", "label_name"}
            }
            row.update(
                {
                    "path": str(image_path),
                    "label": label,
                    "label_name": label_name,
                    "width": width,
                    "height": height,
                    "format": image_format,
                    "sha256": _sha256(image_path),
                }
            )
            for column in optional_metadata:
                row[column] = str(metadata.get(column) or "").strip()
            rows.append(row)
        except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as exc:
            corrupt_files.append({"path": str(image_path), "reason": str(exc)})

    unused_lines = sorted(
        int(row["__line_no__"])
        for row in metadata_rows
        if int(row["__line_no__"]) not in matched_metadata
    )
    if unused_lines:
        raise ValueError(
            f"{metadata_csv} contains mappings that matched no image, at lines "
            f"{', '.join(map(str, unused_lines))}"
        )

    fields = list(REQUIRED_COLUMNS) + list(COMPUTED_COLUMNS) + optional_metadata
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with corrupt_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "reason"])
        writer.writeheader()
        writer.writerows(corrupt_files)
    return {
        "manifest": output_path,
        "corrupt_report": corrupt_path,
        "manifest_rows": len(rows),
        "corrupt_files": len(corrupt_files),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-folder", type=Path, required=True)
    parser.add_argument("--metadata-csv", type=Path, required=True)
    parser.add_argument("--manifest-name", required=True, help="New CSV filename under manifests_v2/")
    args = parser.parse_args(argv)
    if Path(args.manifest_name).name != args.manifest_name or not args.manifest_name.lower().endswith(".csv"):
        parser.error("--manifest-name must be a simple .csv filename")
    output_path = REPO_ROOT / "manifests_v2" / args.manifest_name
    result = build_manifest(args.image_folder, args.metadata_csv, output_path)
    print(
        f"Created {result['manifest']} with {result['manifest_rows']} rows; "
        f"excluded {result['corrupt_files']} corrupt files to {result['corrupt_report']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
