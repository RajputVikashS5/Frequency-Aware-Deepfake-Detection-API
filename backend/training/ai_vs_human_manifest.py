"""Build a validated v2 manifest for the verified AI vs. Human-Generated (Dataset B) data.

Dataset B is the ``alessandrasala79/ai-vs-human-generated-dataset`` Kaggle dataset:
a competition set whose ``train.csv`` publishes per-image labels (0=real, 1=ai_generated).
This module turns the local R2 cache for that dataset into:

* a combined v2 manifest (``ai_vs_human_manifest.csv``) conforming to
  :mod:`backend.training.manifest_schema`,
* slim per-split CSVs (``train.csv``/``val.csv``/``test.csv``) that the RGB/FFT/Fusion
  baselines read via :func:`backend.training.rgb_baseline.read_manifest`,
* a seeded, label-stratified, leakage-safe train/val/test split (with exact
  decoded-pixel duplicates removed and near-duplicate cross-split candidates reported),
* a ``dataset-card.json`` for :class:`backend.app.input_contract.InputContract`,
* a summary + split/leakage report recording the label provenance and ``class_to_idx``.

The label mapping matches the project convention (output index 0 = real, 1 = positive):
``class_to_idx = {"real": 0, "ai_generated": 1}``, and the shared v2 schema label names
``real``/``fake`` where ``fake`` is synonymous with ``ai_generated`` for this dataset.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import random
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from statistics import median
from typing import Any

from PIL import Image, UnidentifiedImageError

from backend.training.kaggle_datasets import DATASET_SPECS, KaggleDatasetError
from backend.training.manifest_schema import (
    OPTIONAL_COLUMNS,
    REQUIRED_COLUMNS,
    TASKS,
)

DATASET_KEY = "ai_vs_human"
DATASET_SLUG = DATASET_SPECS[DATASET_KEY]["slug"]
TASK = "ai_generated_vs_real"

# Competition train.csv label values (0/1) map directly onto the project convention:
#   0 -> real, 1 -> ai_generated. The shared v2 schema names the positive class "fake",
#   which is synonymous with "ai_generated" for this dataset.
RAW_LABEL_VALUES = ("0", "1")
LABEL_NAME_FOR_VALUE = {0: "real", 1: "fake"}
SEMANTIC_CLASS_TO_IDX = {"real": 0, "ai_generated": 1}
RAW_LABEL_MAPPING = {"0": 0, "1": 1}  # raw csv value -> normalized int

SPLIT_RATIOS = {"train": 0.70, "val": 0.10, "test": 0.20}
SPLIT_SEED = 42
NEAR_DUPLICATE_HAMMING_THRESHOLD = 4
MAX_NEAR_DUPLICATE_EXAMPLES = 200

# Combined v2 manifest column layout (satisfies the shared v2 required columns).
MANIFEST_COLUMNS = tuple(
    list(REQUIRED_COLUMNS)
    + list(OPTIONAL_COLUMNS)
    + [
        "size_bytes",
        "source_file_name",
        "raw_label",
        "ai_generated_class_name",
        "split_seed",
        "split_ratios",
    ]
)
if not set(REQUIRED_COLUMNS).issubset(MANIFEST_COLUMNS):
    raise RuntimeError("Dataset B manifest columns do not satisfy the shared v2 schema.")

# Slim per-split CSV columns read by the baselines (mirrors the CIFAKE layout).
SLIM_COLUMNS = (
    "path",
    "label_name",
    "label",
    "group_id",
    "sha256",
    "width",
    "height",
    "format",
    "split",
)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _project_relative_posix(path: Path, cache_root: Path) -> str:
    """Return a project-root-relative forward-slash path for a cached image."""
    resolved = path.resolve()
    try:
        relative = resolved.relative_to(_PROJECT_ROOT.resolve())
        return relative.as_posix()
    except ValueError:
        # Cache lives outside the project tree; record the cache-root-relative path and
        # rely on the manifest dir sitting next to the cache during training.
        return PurePosixPath(resolved.relative_to(cache_root.resolve())).as_posix()


def _difference_hash(image: Image.Image) -> int:
    """64-bit perceptual difference hash (9x8 luminance grid)."""
    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    value = 0
    for row in range(8):
        for column in range(8):
            left = pixels[row * 9 + column]
            right = pixels[row * 9 + column + 1]
            value = (value << 1) | int(left > right)
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _compute_image_row(args: tuple[str, str, str]) -> dict[str, Any]:
    """Top-level worker: decode one image and compute its manifest fields.

    Args are passed as strings so the function is picklable for ProcessPoolExecutor
    on every platform: ``(cache_root, rel_path, project_rel_path)``.
    """
    cache_root, rel_path, project_rel = args
    image_path = Path(cache_root) / rel_path
    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            image.load()
            image_format = image.format or ""
            width, height = image.size
            rgb_bytes = image.convert("RGB").tobytes()
        dhash = _difference_hash(Image.open(image_path))
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        return {
            "rel_path": rel_path,
            "project_rel_path": project_rel,
            "error": f"image_decode_failed:{type(exc).__name__}",
        }
    file_sha256 = _sha256_file(image_path)
    pixel_sha256 = hashlib.sha256(rgb_bytes).hexdigest()
    return {
        "rel_path": rel_path,
        "project_rel_path": project_rel,
        "format": image_format,
        "width": width,
        "height": height,
        "size_bytes": image_path.stat().st_size,
        "sha256": file_sha256,
        "pixel_sha256": pixel_sha256,
        "dhash": dhash,
    }


def _read_train_records(cache_root: Path) -> list[dict[str, Any]]:
    """Read labeled records from the cached train.csv (competition ground truth)."""
    csv_path = cache_root / "train.csv"
    if not csv_path.is_file():
        raise KaggleDatasetError(f"train.csv not found in cache: {csv_path}")
    with csv_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        rows = [row for row in reader if row]
    if not rows or [field.strip() for field in rows[0][1:]] != ["file_name", "label"]:
        raise KaggleDatasetError(
            "train.csv header must be an index plus file_name,label."
        )
    records: list[dict[str, Any]] = []
    for row in rows[1:]:
        if len(row) < 3:
            continue
        file_name = str(row[1]).strip()
        raw_label = str(row[2]).strip()
        if raw_label not in RAW_LABEL_VALUES:
            raise KaggleDatasetError(
                f"train.csv has an out-of-range label {raw_label!r}; expected 0 or 1."
            )
        if not file_name or "\\" in file_name or ".." in PurePosixPath(file_name).parts:
            raise KaggleDatasetError(f"train.csv has an unsafe file_name: {file_name!r}.")
        records.append(
            {
                "rel_path": file_name,
                "raw_label": raw_label,
                "label": RAW_LABEL_MAPPING[raw_label],
                "md5stem": PurePosixPath(file_name).stem,
            }
        )
    if not records:
        raise KaggleDatasetError("train.csv contains no labeled records.")
    return records


def _stratified_sample(
    records: list[dict[str, Any]],
    target: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Balanced, deterministic subsample (per-class) for smoke-test manifests."""
    rng = random.Random(seed)
    per_class: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        per_class.setdefault(record["label"], []).append(record)
    per_label = max(1, target // len(per_class))
    selected: list[dict[str, Any]] = []
    for label in sorted(per_class):
        pool = list(per_class[label])
        rng.shuffle(pool)
        selected.extend(pool[:per_label])
    rng.shuffle(selected)
    return selected


def _compute_image_rows(
    cache_root: Path,
    selected: list[dict[str, Any]],
    output_dir: Path,
    max_workers: int,
) -> dict[str, dict[str, Any]]:
    """Decode+hash the selected images in parallel, resuming from a sidecar cache."""
    cache_sidecar = output_dir / "_image_cache.jsonl"
    cached: dict[str, dict[str, Any]] = {}
    cache_sig: dict[str, tuple[int, float]] = {}
    if cache_sidecar.is_file():
        for line in cache_sidecar.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            rel = entry["rel_path"]
            cached[rel] = entry
            cache_sig[rel] = (
                int(entry.get("size_bytes") or 0),
                float(entry.get("mtime") or 0),
            )

    jobs: list[tuple[str, str, str]] = []
    for record in selected:
        rel = record["rel_path"]
        image_path = cache_root / rel
        project_rel = _project_relative_posix(image_path, cache_root)
        sig = None
        try:
            stat = image_path.stat()
            sig = (stat.st_size, stat.st_mtime)
        except OSError:
            sig = None
        if sig is not None and cache_sig.get(rel) == sig and rel in cached:
            row = dict(cached[rel])
            row["project_rel_path"] = project_rel
            record["computed"] = row
            continue
        jobs.append((str(cache_root), rel, project_rel))

    results: dict[str, dict[str, Any]] = {}
    if jobs:
        if max_workers <= 1 or len(jobs) <= 32:
            for job in jobs:
                row = _compute_image_row(job)
                _record_result(row, selected, cache_root, results)
        else:
            from concurrent.futures import ProcessPoolExecutor, as_completed

            with ProcessPoolExecutor(max_workers=max_workers) as pool:
                futures = {pool.submit(_compute_image_row, job): job[1] for job in jobs}
                for future in as_completed(futures):
                    _record_result(future.result(), selected, cache_root, results)
        if results:
            with cache_sidecar.open("a", encoding="utf-8") as handle:
                for rel, row in results.items():
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {record["rel_path"]: record.get("computed") for record in selected}


def _record_result(
    row: dict[str, Any],
    selected: list[dict[str, Any]],
    cache_root: Path,
    results: dict[str, dict[str, Any]],
) -> None:
    """Store a computed row on its selected record (and in results for caching)."""
    rel = row["rel_path"]
    record_by_rel = next((r for r in selected if r["rel_path"] == rel), None)
    if record_by_rel is None:
        return
    if "error" in row:
        record_by_rel["computed"] = row
        return
    stat = (cache_root / rel).stat()
    row["mtime"] = stat.st_mtime
    record_by_rel["computed"] = row
    results[rel] = row


def _exact_duplicate_groups(
    valid: list[dict[str, Any]],
) -> list[list[dict[str, Any]]]:
    """Group records by exact decoded-pixel hash and by exact file SHA-256."""
    by_pixel: dict[str, list[dict[str, Any]]] = {}
    by_sha: dict[str, list[dict[str, Any]]] = {}
    for row in valid:
        by_pixel.setdefault(row["computed"]["pixel_sha256"], []).append(row)
        by_sha.setdefault(row["computed"]["sha256"], []).append(row)
    duplicate_groups: list[list[dict[str, Any]]] = []
    for group in list(by_pixel.values()) + list(by_sha.values()):
        if len(group) > 1:
            duplicate_groups.append(group)
    return duplicate_groups


def _assign_sole_roles(
    records: list[dict[str, Any]],
    ratios: dict[str, float],
    seed: int,
) -> None:
    """Deterministic label-stratified split of every (unique) record."""
    per_class: dict[int, list[dict[str, Any]]] = {}
    for record in records:
        per_class.setdefault(record["label"], []).append(record)
    rng = random.Random(seed)
    for label in sorted(per_class):
        pool = list(per_class[label])
        rng.shuffle(pool)
        total = len(pool)
        train_cut = int(round(total * ratios["train"]))
        val_cut = train_cut + int(round(total * ratios["val"]))
        for record in pool[:train_cut]:
            record["role"] = "train"
        for record in pool[train_cut:val_cut]:
            record["role"] = "val"
        for record in pool[val_cut:]:
            record["role"] = "test"
    for record in records:
        record.setdefault("role", "test")


def _near_duplicate_candidates(
    records: list[dict[str, Any]],
) -> tuple[int, list[dict[str, Any]]]:
    """Report cross-split near-duplicate (dHash) candidate pairs for manual review."""
    by_split: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_split.setdefault(record["role"], []).append(record)
    split_names = [name for name in ("train", "val", "test") if by_split.get(name)]
    count = 0
    examples: list[dict[str, Any]] = []
    for left_split, right_split in itertools.combinations(split_names, 2):
        right_rows = by_split[right_split]
        for left in by_split[left_split]:
            left_dhash = left["computed"]["dhash"]
            for right in right_rows:
                distance = (left_dhash ^ right["computed"]["dhash"]).bit_count()
                if distance <= NEAR_DUPLICATE_HAMMING_THRESHOLD:
                    count += 1
                    if len(examples) < MAX_NEAR_DUPLICATE_EXAMPLES:
                        examples.append(
                            {
                                "left_rel_path": left["rel_path"],
                                "left_split": left_split,
                                "right_rel_path": right["rel_path"],
                                "right_split": right_split,
                                "dhash_hamming_distance": distance,
                                "manual_review_required": True,
                            }
                        )
    return count, examples


def _write_new_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")


def _write_new_csv(path: Path, rows: list[dict[str, Any]], columns: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_manifest(
    cache_root: str | Path,
    output_dir: str | Path,
    *,
    version: str = "1",
    sample: int | None = None,
    max_workers: int = 8,
    ratios: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Create the v2 manifest and auditable split/validation reports for Dataset B."""
    if TASK not in TASKS:
        raise RuntimeError("Dataset B task is not supported by the v2 manifest schema.")
    cache_root = Path(cache_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    ratios = ratios or SPLIT_RATIOS
    started = time.perf_counter()

    records = _read_train_records(cache_root)
    if sample is not None:
        records = _stratified_sample(records, sample, seed=SPLIT_SEED)

    computed = _compute_image_rows(cache_root, records, output_dir, max_workers)

    valid: list[dict[str, Any]] = []
    failed_records: list[dict[str, Any]] = []
    failure_reasons: Counter[str] = Counter()
    for record in records:
        row = computed.get(record["rel_path"])
        if row is None or "error" in row:
            reason = (row or {}).get("error", "image_not_validated")
            failed_records.append(
                {
                    "source_file_name": record["rel_path"],
                    "raw_label": record["raw_label"],
                    "failure_reason": reason,
                }
            )
            failure_reasons[reason] += 1
            continue
        record["computed"] = row
        valid.append(record)

    # Exact decoded-pixel / file-SHA duplicates: drop all but the first representative.
    seen_pixel: set[str] = set()
    seen_sha: set[str] = set()
    deduplicated: list[dict[str, Any]] = []
    duplicate_exclusions: list[dict[str, Any]] = []
    for record in valid:
        pixel = record["computed"]["pixel_sha256"]
        sha = record["computed"]["sha256"]
        if pixel in seen_pixel or sha in seen_sha:
            duplicate_exclusions.append(
                {
                    "rel_path": record["rel_path"],
                    "reason": "exact_duplicate_pixels_or_bytes",
                }
            )
            continue
        seen_pixel.add(pixel)
        seen_sha.add(sha)
        deduplicated.append(record)

    _assign_sole_roles(deduplicated, ratios, seed=SPLIT_SEED)

    near_duplicate_count, near_duplicate_examples = _near_duplicate_candidates(deduplicated)

    split_counts: Counter[str] = Counter()
    class_by_split: dict[str, Counter[int]] = {}
    for record in deduplicated:
        split_counts[record["role"]] += 1
        class_by_split.setdefault(record["role"], Counter())[record["label"]] += 1

    # ---- Combined v2 manifest ----
    manifest_rows: list[dict[str, Any]] = []
    for record in sorted(deduplicated, key=lambda r: (r["role"], r["rel_path"])):
        row = record["computed"]
        manifest_rows.append(
            {
                "path": row["project_rel_path"],
                "label": record["label"],
                "label_name": LABEL_NAME_FOR_VALUE[record["label"]],
                "task": TASK,
                "dataset": DATASET_KEY,
                "dataset_version": version,
                "source": DATASET_SLUG,
                "access_terms": "Apache-2.0",
                "acquired_on": datetime.now(timezone.utc).date().isoformat(),
                "role": record["role"],
                "group_key": record["md5stem"],
                "group_key_quality": "real",
                # optional computed columns
                "width": row["width"],
                "height": row["height"],
                "format": row["format"],
                "sha256": row["sha256"],
                "generator_or_method": "unavailable",
                "compression_note": "",
                # provenance additions
                "size_bytes": row["size_bytes"],
                "source_file_name": record["rel_path"],
                "raw_label": record["raw_label"],
                "ai_generated_class_name": "ai_generated" if record["label"] == 1 else "real",
                "split_seed": SPLIT_SEED,
                "split_ratios": ratios,
            }
        )

    # ---- Slim per-split CSVs for the baselines ----
    slim_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for record in deduplicated:
        row = record["computed"]
        slim_split[record["role"]].append(
            {
                "path": row["project_rel_path"],
                "label_name": LABEL_NAME_FOR_VALUE[record["label"]],
                "label": record["label"],
                "group_id": record["md5stem"],
                "sha256": row["sha256"],
                "width": row["width"],
                "height": row["height"],
                "format": row["format"],
                "split": record["role"],
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "ai_vs_human_manifest.csv"
    _write_new_csv(manifest_path, manifest_rows, MANIFEST_COLUMNS)
    slim_paths = {}
    for split_name, rows in slim_split.items():
        path = output_dir / f"{split_name}.csv"
        _write_new_csv(path, rows, SLIM_COLUMNS)
        slim_paths[split_name] = path.name
    if failed_records:
        _write_new_csv(
            output_dir / "ai_vs_human_failed_records.csv",
            failed_records,
            ("source_file_name", "raw_label", "failure_reason"),
        )

    dimensions = Counter(
        f"{row['computed']['width']}x{row['computed']['height']}" for row in deduplicated
    )
    formats = Counter(str(row["computed"]["format"]).upper() for row in deduplicated)
    widths = [int(row["computed"]["width"]) for row in deduplicated]
    heights = [int(row["computed"]["height"]) for row in deduplicated]
    reference_resolution = (
        f"{sorted(widths)[len(widths) // 2]}x{sorted(heights)[len(heights) // 2]}"
        if widths
        else None
    )

    _write_new_json(
        output_dir / "dataset-card.json",
        {
            "name": "AI vs. Human-Generated Images",
            "version": version,
            "dataset": DATASET_KEY,
            "dataset_slug": DATASET_SLUG,
            "external_evaluation_only": False,
            "source_resolution": reference_resolution,
            "grouping_strategy": "one group per image (md5 image id)",
            "known_limitations": [
                "No generator/prompt/identity metadata is published; each image is its own group.",
                "Near-duplicate cross-split candidates are reported for manual review, not auto-removed.",
            ],
            "split_seed": SPLIT_SEED,
            "split_ratios": ratios,
        },
    )

    manifest_hash = _sha256_file(manifest_path)
    split_hash = hashlib.sha256(
        b"".join(
            _sha256_file(output_dir / name).encode()
            for name in ("train.csv", "val.csv", "test.csv")
        )
    ).hexdigest()

    summary: dict[str, Any] = {
        "report_type": "dataset_manifest_summary",
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_slug": DATASET_SLUG,
        "dataset_key": DATASET_KEY,
        "dataset_version": version,
        "task": TASK,
        "source_url": f"https://www.kaggle.com/datasets/{DATASET_SLUG}",
        "license": "Apache-2.0",
        "raw_label_values": list(RAW_LABEL_VALUES),
        "raw_label_mapping": RAW_LABEL_MAPPING,
        "class_to_idx": SEMANTIC_CLASS_TO_IDX,
        "schema_label_names": {"0": "real", "1": "fake"},
        "normalized_label_mapping": {0: "real", 1: "ai_generated"},
        "labeled_source_record_count": len(records),
        "valid_decoded_image_count_before_deduplication": len(valid),
        "duplicate_excluded_record_count": len(duplicate_exclusions),
        "manifest_record_count_after_deduplication": len(deduplicated),
        "failed_or_missing_record_count": len(failed_records),
        "manifest_split_counts": dict(sorted(split_counts.items())),
        "class_counts_by_split": {
            name: {str(label): counts[label] for label in (0, 1)}
            for name, counts in class_by_split.items()
        },
        "training_ready": all(
            split_counts.get(name) for name in ("train", "val", "test")
        )
        and all(
            set(class_by_split.get(name, {})) == {0, 1}
            for name in ("train", "val", "test")
        ),
        "dataset_manifest_hash": manifest_hash,
        "split_manifest_hash": split_hash,
        "manifest_files": {
            "combined": manifest_path.name,
            "train": slim_paths["train"],
            "val": slim_paths["val"],
            "test": slim_paths["test"],
        },
        "dimension_statistics": {
            "counts": dict(sorted(dimensions.most_common(20))),
            "median_width": median(widths) if widths else None,
            "median_height": median(heights) if heights else None,
            "reference_resolution": reference_resolution,
        },
        "format_counts": dict(sorted(formats.items())),
        "validation": {
            "failed_image_reasons": dict(sorted(failure_reasons.items())),
            "exact_duplicate_excluded": len(duplicate_exclusions),
            "near_duplicate_cross_split_candidate_pairs": near_duplicate_count,
            "near_duplicate_method": (
                f"64-bit dHash; Hamming distance <= {NEAR_DUPLICATE_HAMMING_THRESHOLD}; "
                "candidates require manual review and are not automatically excluded."
            ),
            "near_duplicate_examples": near_duplicate_examples,
        },
    }
    _write_new_json(output_dir / "ai_vs_human_summary.json", summary)
    _write_new_json(
        output_dir / "ai_vs_human_split_report.json",
        {
            "report_type": "dataset_split_and_validation_report",
            "created_at_utc": summary["created_at_utc"],
            "dataset_slug": DATASET_SLUG,
            "source_record_count": len(records),
            "manifest_split_counts": dict(sorted(split_counts.items())),
            "class_counts_by_split": summary["class_counts_by_split"],
            "grouping": {
                "generator_or_prompt": "unavailable",
                "identity_ids": "unavailable",
                "stable_source_ids": "unavailable",
                "group_key": "per-image md5 id",
                "group_key_quality": "real",
                "leakage_safe_grouped_split": False,
                "statement": (
                    "No generator/prompt/identity metadata is published. Records are split "
                    "by label-stratified seeded shuffle with exact decoded-pixel duplicates "
                    "removed; near-duplicate cross-split pairs are reported for manual review."
                ),
            },
            "validation": summary["validation"],
            "dataset_manifest_hash": manifest_hash,
            "split_manifest_hash": split_hash,
        },
    )

    summary["runtime_seconds"] = round(time.perf_counter() - started, 2)
    summary["sampled"] = sample
    return {
        "summary": summary,
        "output_dir": str(output_dir),
        "manifest_path": str(manifest_path),
        "slim_paths": slim_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=Path("external_datasets/_staging/kaggle/ai_vs_human/v1"),
        help="Local R2 cache directory (containing train.csv, test.csv, train_data/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/metadata/ai_vs_human-v1"),
        help="Directory to write the manifest and reports into.",
    )
    parser.add_argument("--version", default="1")
    parser.add_argument("--sample", type=int, default=None, help="Balanced subset for smoke tests.")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args(argv)
    try:
        result = build_manifest(
            args.cache_root,
            args.output_dir,
            version=args.version,
            sample=args.sample,
            max_workers=args.max_workers,
        )
    except (KaggleDatasetError, OSError, ValueError, FileExistsError) as exc:
        print(f"Dataset B manifest generation failed: {exc}")
        return 1
    print(json.dumps({key: result[key] for key in ("summary", "output_dir")}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
