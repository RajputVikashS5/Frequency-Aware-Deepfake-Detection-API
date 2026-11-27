#!/usr/bin/env python3
"""Read-only label-manifest scanner."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.training.manifest import LABEL_MAP, validate_row


def find_manifest_files(paths: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for path in paths:
        if path.is_file():
            if path.suffix.lower() == ".csv":
                files.append(path)
        elif path.is_dir():
            files.extend(
                candidate
                for candidate in sorted(path.rglob("*.csv"))
                if candidate.is_file()
            )
    return sorted(set(files))


def scan_manifest(path: Path) -> dict[str, object]:
    totals = {"real": 0, "fake": 0, "unknown": 0}
    contradictions: list[dict[str, object]] = []
    total = 0

    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        headers = set(reader.fieldnames or ())
        if not ({"label_name", "label"}.issubset(headers) or {"label"}.issubset(headers)):
            return {"total": 0, "counts": totals, "contradictions": [], "skipped": True}
        for line_no, row in enumerate(reader, start=2):
            total += 1
            validation_row = dict(row)
            validation_row["__file__"] = str(path)
            if "label_name" not in validation_row:
                raw_label = str(row.get("label", "")).strip()
                normalized_label = raw_label.lower()
                if normalized_label in LABEL_MAP:
                    validation_row["label_name"] = normalized_label
                    validation_row["label"] = LABEL_MAP[normalized_label]
                else:
                    validation_row["label_name"] = (
                        "real" if raw_label == "0" else "fake" if raw_label == "1" else ""
                    )
            try:
                label_name, _ = validate_row(validation_row, line_no)
                totals[label_name] += 1
            except ValueError as exc:
                totals["unknown"] += 1
                contradictions.append({
                    "file": str(path),
                    "line": line_no,
                    "label_name": row.get("label_name", row.get("label")),
                    "label": row.get("label"),
                    "error": str(exc),
                })
    return {"total": total, "counts": totals, "contradictions": contradictions, "skipped": False}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()

    paths = args.paths or [Path("data"), Path("external_datasets")]
    files = find_manifest_files(paths)
    found_manifest = False
    for path in files:
        result = scan_manifest(path)
        if result["skipped"]:
            continue
        found_manifest = True
        counts = result["counts"]
        print(
            f"{path}: total={result['total']} "
            f"real={counts['real']} fake={counts['fake']} unknown={counts['unknown']}"
        )
        for contradiction in result["contradictions"]:
            print(
                f"  CONTRADICTION {contradiction['file']}:"
                f"line {contradiction['line']} "
                f"label_name={contradiction['label_name']!r}, "
                f"label={contradiction['label']!r}"
            )
    if not found_manifest:
        print("No label-bearing CSV manifests found.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
