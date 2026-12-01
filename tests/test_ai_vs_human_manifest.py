"""Focused tests for the Dataset B (AI vs. Human-Generated) manifest pipeline.

Covers: manifest generation, label mapping, image decoding, exact-duplicate
detection, local R2 cache (ingest) reuse, and checkpoint provenance round-trip.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import torch
from PIL import Image

from backend.training.ai_vs_human_manifest import build_manifest
from backend.training.kaggle_datasets import ingest_local_source, KaggleDatasetError
from backend.training.ai_vs_human_r2_sync import build_r2_key
from backend.training.checkpoint_io import (
    checkpoint_metadata,
    load_checkpoint,
    save_checkpoint,
)
from backend.training.rgb_baseline import read_manifest


def _distinct_image(seed: int, path: Path, size: int = 16) -> None:
    image = Image.new("RGB", (size, size))
    for y in range(size):
        for x in range(size):
            image.putpixel(
                (x, y),
                (
                    (seed * 7 + x * 5 + y * 3) % 256,
                    (seed * 11 + x * 9 + y * 1) % 256,
                    (seed * 13 + x * 2 + y * 7) % 256,
                ),
            )
    image.save(path, format="JPEG")


def _make_cache(tmp_path: Path, n: int = 20) -> tuple[Path, int]:
    """Build a synthetic local R2 cache: train.csv + train_data/*.jpg (balanced)."""
    cache_root = tmp_path / "cache"
    image_dir = cache_root / "train_data"
    image_dir.mkdir(parents=True)
    rows = []
    for index in range(n):
        label = 0 if index % 2 == 0 else 1  # balanced 0/1
        stem = f"img{index:03d}"
        _distinct_image(index, image_dir / f"{stem}.jpg")
        rows.append((f"train_data/{stem}.jpg", label))
    with (cache_root / "train.csv").open("w", newline="", encoding="utf-8") as handle:
        handle.write(",file_name,label\n")
        for index, (file_name, label) in enumerate(rows):
            handle.write(f"{index},{file_name},{label}\n")
    # an unlabeled test.csv exists too (mirrors the competition set)
    (cache_root / "test.csv").write_text("id\n", encoding="utf-8")
    return cache_root, n


def test_build_manifest_label_mapping_and_class_to_idx(tmp_path):
    cache_root, _ = _make_cache(tmp_path)
    output_dir = tmp_path / "manifests"
    result = build_manifest(cache_root, output_dir, sample=12)

    summary = result["summary"]
    assert summary["class_to_idx"] == {"real": 0, "ai_generated": 1}
    assert summary["raw_label_mapping"] == {"0": 0, "1": 1}
    assert summary["schema_label_names"] == {"0": "real", "1": "fake"}
    assert summary["normalized_label_mapping"] == {0: "real", 1: "ai_generated"}
    assert summary["task"] == "ai_generated_vs_real"
    assert summary["training_ready"] is True
    # every split has both classes
    for split in ("train", "val", "test"):
        assert set(summary["class_counts_by_split"][split]) >= {"0", "1"}
    assert summary["dataset_manifest_hash"] and len(summary["dataset_manifest_hash"]) == 64
    assert summary["split_manifest_hash"] and len(summary["split_manifest_hash"]) == 64


def test_build_manifest_combined_csv_satisfies_v2_required_columns(tmp_path):
    from backend.training.manifest_schema import REQUIRED_COLUMNS

    cache_root, _ = _make_cache(tmp_path)
    output_dir = tmp_path / "manifests"
    build_manifest(cache_root, output_dir, sample=8)
    with (output_dir / "ai_vs_human_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        columns = list(csv.DictReader(handle).fieldnames or [])
    assert set(REQUIRED_COLUMNS).issubset(columns), (
        set(REQUIRED_COLUMNS) - set(columns)
    )


def test_manifest_slim_csvs_are_readable_by_baseline(tmp_path):
    cache_root, _ = _make_cache(tmp_path)
    output_dir = tmp_path / "manifests"
    build_manifest(cache_root, output_dir, sample=16)
    for split in ("train", "val", "test"):
        rows = read_manifest(output_dir / f"{split}.csv", split)
        assert {row.label for row in rows} == {0, 1}, f"{split} must have both classes"
        for row in rows:
            assert row.label_name in {"real", "fake"}


def test_corrupt_image_is_excluded_and_reported(tmp_path):
    cache_root, _ = _make_cache(tmp_path, n=8)
    # add a corrupt image + reference it
    bad = cache_root / "train_data" / "corrupt.jpg"
    bad.write_bytes(b"this is not an image")
    # count existing lines to get the next index
    with (cache_root / "train.csv").open("r", encoding="utf-8") as f:
        next_index = sum(1 for _ in f) - 1  # -1 for header
    with (cache_root / "train.csv").open("a", newline="", encoding="utf-8") as handle:
        handle.write(f"{next_index},train_data/corrupt.jpg,1\n")
    output_dir = tmp_path / "manifests"
    result = build_manifest(cache_root, output_dir)
    summary = result["summary"]
    assert summary["failed_or_missing_record_count"] == 1
    assert "image_decode_failed:UnidentifiedImageError" in summary["validation"][
        "failed_image_reasons"
    ]


def test_exact_duplicate_pixels_are_deduplicated(tmp_path):
    cache_root, n = _make_cache(tmp_path, n=10)
    # duplicate one image file's exact bytes under a new name
    source = cache_root / "train_data" / "img000.jpg"
    duplicate = cache_root / "train_data" / "dup000.jpg"
    duplicate.write_bytes(source.read_bytes())
    # count existing lines to get the next index (includes header, then index 0..n-1)
    with (cache_root / "train.csv").open("r", encoding="utf-8") as f:
        next_index = sum(1 for _ in f) - 1  # header + n data rows = n+1 lines; minus header -> next_index = n
    with (cache_root / "train.csv").open("a", newline="", encoding="utf-8") as handle:
        handle.write(f"{next_index},train_data/dup000.jpg,{0 if n % 2 == 0 else 1}\n")
    output_dir = tmp_path / "manifests"
    result = build_manifest(cache_root, output_dir)
    summary = result["summary"]
    assert summary["duplicate_excluded_record_count"] == 1
    assert summary["manifest_record_count_after_deduplication"] == n  # dup removed


def test_ingest_local_source_copies_verifies_and_reuses(tmp_path):
    source = tmp_path / "source"
    (source / "train_data").mkdir(parents=True)
    (source / "train_data" / "a.jpg").write_bytes(b"AAAA")
    (source / "train.csv").write_text(",file_name,label\n", encoding="utf-8")
    staging = tmp_path / "staging"

    first = ingest_local_source(source, "ai_vs_human", staging, "1")
    assert first["copied"] == 2 and first["reused"] == 0
    second = ingest_local_source(source, "ai_vs_human", staging, "1")
    assert second["copied"] == 0 and second["reused"] == 2

    # tampering the cache is refused (collision) and caught by verify-only
    (staging / "ai_vs_human" / "v1" / "train_data" / "a.jpg").write_bytes(b"BBBB")
    try:
        ingest_local_source(source, "ai_vs_human", staging, "1")
        raise AssertionError("collision should have been refused")
    except KaggleDatasetError:
        pass
    try:
        ingest_local_source(source, "ai_vs_human", staging, "1", verify_only=True)
        raise AssertionError("verify-only should detect the tampered cache file")
    except KaggleDatasetError:
        pass


def test_ingest_never_deletes_or_moves_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "train.csv").write_text("x", encoding="utf-8")
    ingest_local_source(source, "ai_vs_human", tmp_path / "staging", "1")
    assert source.exists() and (source / "train.csv").is_file()


def test_build_r2_key_layout_and_validation():
    assert build_r2_key("raw", "1", "train_data/a.jpg") == (
        "spectraguard/datasets/raw/alessandrasala79-ai-vs-human-generated-dataset/"
        "1/train_data/a.jpg"
    )
    assert build_r2_key("manifests", "1", "ai_vs_human_manifest.csv") == (
        "spectraguard/datasets/manifests/alessandrasala79-ai-vs-human-generated-dataset/"
        "1/ai_vs_human_manifest.csv"
    )
    for bad in ("../../etc/passwd", "/abs", "a/b/../c", "a//b"):
        try:
            build_r2_key("raw", "1", bad)
            raise AssertionError(f"unsafe key should have been rejected: {bad!r}")
        except ValueError:
            pass


def test_checkpoint_round_trip_preserves_dataset_b_provenance(tmp_path):
    model = torch.nn.Linear(2, 2)
    meta = {
        "config": {
            "task": "ai_generated_vs_real",
            "dataset": "ai_vs_human",
            "class_to_idx": {"real": 0, "ai_generated": 1},
            "source_label_mapping": {"0": 0, "1": 1},
            "normalized_label_mapping": {0: "real", 1: "ai_generated"},
            "dataset_manifest_hash": "a" * 64,
            "split_manifest_hash": "b" * 64,
            "early_stopping_patience": 7,
        },
        "epoch": 7,
        "val_metrics": {"roc_auc": 0.93, "accuracy": 0.81},
    }
    checkpoint_path = tmp_path / "ckpt.pt"
    save_checkpoint(checkpoint_path, model, meta)
    payload = load_checkpoint(checkpoint_path)
    provenance = checkpoint_metadata(payload)
    assert provenance["class_to_idx"] == {"real": 0, "ai_generated": 1}
    assert provenance["dataset_manifest_hash"] == "a" * 64
    assert provenance["split_manifest_hash"] == "b" * 64
    assert payload["epoch"] == 7
    assert payload["val_metrics"]["roc_auc"] == 0.93  # best_val_auc
