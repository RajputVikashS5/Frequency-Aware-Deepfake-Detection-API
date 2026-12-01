import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from PIL import Image
import torch

from backend.training.checkpoint_io import checkpoint_metadata, load_checkpoint, save_checkpoint
from backend.training.deepfake_2026_manifest import build_manifest
from backend.training.deepfake_2026_sync import prepare_verified_cache
from backend.training.kaggle_datasets import sha256_url
from backend.training.rgb_baseline import (
    TrainingConfig,
    read_manifest,
    validate_task_manifests,
)
from backend.training.training_runtime import build_training_controls


SLUG = "chuneeb/deepfake-detection-dataset-2026"


def _image_bytes(seed):
    image = Image.new("RGB", (16, 16))
    for y in range(16):
        for x in range(16):
            image.putpixel(
                (x, y),
                (
                    (seed * 19 + x * 7 + y * 3) % 256,
                    (seed * 31 + x * 5 + y * 11) % 256,
                    (seed * 13 + x * 17 + y * 2) % 256,
                ),
            )
    return image


def _create_downloaded_image(image_dir, image_id, image_url, seed):
    image_path = image_dir / f"{image_id}.png"
    image = _image_bytes(seed)
    image.save(image_path, format="PNG")
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    (image_dir / f"{image_id}.image.json").write_text(
        json.dumps(
            {
                "url_sha256": sha256_url(image_url),
                "filename": image_path.name,
                "size_bytes": image_path.stat().st_size,
                "sha256": digest,
                "content_type": "image/png",
            }
        ),
        encoding="utf-8",
    )


def _source_row(image_dir, image_id, label, split, seed, *, downloaded=True):
    url = f"https://images.unsplash.com/sample-{image_id}"
    if downloaded:
        _create_downloaded_image(image_dir, image_id, url, seed)
    return {
        "image_id": image_id,
        "image_url": url,
        "label": label,
        "label_numeric": 1 if label == "REAL" else 0,
        "dataset_split": split,
        "source": "Unsplash" if label == "REAL" else "MultiSource",
        "fake_method": "" if label == "REAL" else "StyleGAN3",
        "category": "face",
        "gender": "",
        "age_group": "",
        "image_quality": "",
        "resolution": "",
        "confidence_score": "",
        "detection_difficulty": "",
        "date_collected": "",
        "version": "1",
        "year": "2026",
    }


def test_build_manifest_normalizes_labels_validates_images_and_resolves_duplicates(tmp_path):
    dataset_root = tmp_path / "staging" / "deepfake_2026" / "v1"
    csv_path = dataset_root / "extracted" / "FINAL_DATASET.csv"
    csv_path.parent.mkdir(parents=True)
    image_dir = dataset_root / "images"
    image_dir.mkdir()
    rows = [
        _source_row(image_dir, "real-train", "REAL", "train", 1),
        _source_row(image_dir, "fake-train-duplicate", "FAKE", "train", 2),
        _source_row(image_dir, "fake-train-unique", "FAKE", "train", 3),
        _source_row(image_dir, "real-val", "REAL", "val", 4),
        _source_row(image_dir, "fake-val", "FAKE", "val", 5),
        _source_row(image_dir, "real-test", "REAL", "test", 6),
        _source_row(image_dir, "fake-test-duplicate", "FAKE", "test", 2),
        _source_row(image_dir, "fake-test-unique", "FAKE", "test", 7),
        _source_row(image_dir, "missing-val", "REAL", "val", 8, downloaded=False),
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dataset_root / "download-report.json").write_text(
        json.dumps(
            {
                "dataset_identity": {
                    "slug": SLUG,
                    "version": 1,
                    "license_name": "CC0: Public Domain",
                },
                "metadata": {"record_count": len(rows)},
            }
        ),
        encoding="utf-8",
    )
    output_dir = dataset_root / "manifests"

    result = build_manifest(tmp_path / "staging", output_dir)

    summary = result["summary"]
    assert summary["source_label_mapping"] == {"REAL": 1, "FAKE": 0}
    assert summary["normalized_label_mapping"] == {"REAL": 0, "FAKE": 1}
    assert summary["class_to_idx"] == {"real": 0, "fake": 1}
    assert summary["source_record_count"] == 9
    assert summary["failed_or_missing_record_count"] == 1
    assert summary["duplicate_excluded_record_count"] == 1
    assert summary["valid_decoded_image_bytes_before_deduplication"] == sum(
        (image_dir / f"{image_id}.png").stat().st_size
        for image_id in (
            "real-train",
            "fake-train-duplicate",
            "fake-train-unique",
            "real-val",
            "fake-val",
            "real-test",
            "fake-test-duplicate",
            "fake-test-unique",
        )
    )
    assert summary["validation"]["cross_split_decoded_pixel_duplicate_groups"] == 1
    assert summary["metadata_schema"]["group_key_quality"] == "unavailable"
    assert "source_video_id" in summary["metadata_schema"]["unavailable_fields"]
    assert summary["training_ready"] is True
    assert len(summary["dataset_manifest_hash"]) == 64
    assert len(summary["split_manifest_hash"]) == 64

    with (output_dir / "deepfake_2026_manifest.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        manifest_rows = list(csv.DictReader(handle))
    real_row = next(row for row in manifest_rows if row["source_label"] == "REAL")
    fake_row = next(row for row in manifest_rows if row["source_label"] == "FAKE")
    assert summary["manifest_image_bytes_after_deduplication"] == sum(
        int(row["size_bytes"]) for row in manifest_rows
    )
    assert int(real_row["label"]) == 0
    assert int(fake_row["label"]) == 1
    assert real_row["group_key"] == ""
    assert real_row["group_key_quality"] == "unavailable"
    assert (output_dir / real_row["path"]).is_file()
    assert len(read_manifest(output_dir / "train.csv", "train")) == 2
    assert len(read_manifest(output_dir / "val.csv", "val")) == 2
    assert len(read_manifest(output_dir / "test.csv", "test")) == 3
    validation = validate_task_manifests(
        TrainingConfig(
            task="deepfake_2026",
            detection_task="face_manipulation",
            manifest_dir=output_dir,
            output_dir=tmp_path / "training-output",
            pretrained=False,
            source_resolution="16x16",
        )
    )
    assert validation["records"] == {"train": 2, "val": 2, "test": 3}
    assert validation["source_group_leakage"] == []

    with (output_dir / "deepfake_2026_failed_records.csv").open(
        newline="", encoding="utf-8"
    ) as handle:
        failures = list(csv.DictReader(handle))
    assert [row["source_image_id"] for row in failures] == ["missing-val"]


def test_corrupt_download_is_reported_and_excluded_from_manifest(tmp_path):
    dataset_root = tmp_path / "staging" / "deepfake_2026" / "v1"
    csv_path = dataset_root / "extracted" / "FINAL_DATASET.csv"
    csv_path.parent.mkdir(parents=True)
    image_dir = dataset_root / "images"
    image_dir.mkdir()
    row = _source_row(image_dir, "corrupt-image", "REAL", "train", 1)
    image_path = image_dir / "corrupt-image.png"
    image_path.write_bytes(b"not an image")
    marker_path = image_dir / "corrupt-image.image.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["size_bytes"] = image_path.stat().st_size
    marker["sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    (dataset_root / "download-report.json").write_text(
        json.dumps(
            {
                "dataset_identity": {
                    "slug": SLUG,
                    "version": 1,
                    "license_name": "CC0: Public Domain",
                },
                "metadata": {"record_count": 1},
            }
        ),
        encoding="utf-8",
    )

    result = build_manifest(tmp_path / "staging")

    assert result["summary"]["manifest_record_count_after_deduplication"] == 0
    assert result["summary"]["failed_or_missing_record_count"] == 1
    assert result["summary"]["validation"]["failed_image_reasons"] == {
        "image_decode_failed:UnidentifiedImageError": 1
    }


def test_training_controls_weight_only_train_rows_and_create_cosine_schedule():
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    config = SimpleNamespace(
        grad_clip_norm=1.0,
        early_stopping_patience=7,
        class_imbalance=True,
        cosine_annealing=True,
        epochs=2,
        amp=False,
    )
    train_rows = [
        SimpleNamespace(label=0),
        SimpleNamespace(label=0),
        SimpleNamespace(label=1),
    ]

    criterion, scheduler, scaler, amp_enabled, weights = build_training_controls(
        config,
        train_rows,
        optimizer,
        torch.device("cpu"),
    )

    assert weights == [0.75, 1.5]
    assert criterion.weight.tolist() == weights
    assert scheduler.T_max == 2
    assert scaler.is_enabled() is False
    assert amp_enabled is False


def test_checkpoint_round_trip_preserves_dataset_label_and_hash_metadata(tmp_path):
    model = torch.nn.Linear(2, 2)
    metadata = {
        "task": "face_manipulation",
        "class_to_idx": {"real": 0, "fake": 1},
        "source_label_mapping": {"REAL": 1, "FAKE": 0},
        "normalized_label_mapping": {"REAL": 0, "FAKE": 1},
        "dataset_manifest_hash": "a" * 64,
        "split_manifest_hash": "b" * 64,
    }
    checkpoint_path = tmp_path / "checkpoint.pt"

    save_checkpoint(checkpoint_path, model, {"config": metadata})
    loaded = load_checkpoint(checkpoint_path)

    assert checkpoint_metadata(loaded) == metadata


def test_verified_r2_cache_reuses_existing_manifest_file_without_downloading(tmp_path):
    manifest_dir = tmp_path / "v1" / "manifests"
    image_dir = tmp_path / "v1" / "images"
    manifest_dir.mkdir(parents=True)
    image_dir.mkdir(parents=True)
    image_path = image_dir / "cached.png"
    _image_bytes(23).save(image_path, format="PNG")
    digest = hashlib.sha256(image_path.read_bytes()).hexdigest()
    with (manifest_dir / "deepfake_2026_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "sha256", "size_bytes"])
        writer.writeheader()
        writer.writerow(
            {
                "path": "../images/cached.png",
                "sha256": digest,
                "size_bytes": image_path.stat().st_size,
            }
        )

    class CacheStore:
        def __init__(self):
            self.checked = []

        @staticmethod
        def dataset_object_key(category, slug, version, relative_path):
            return f"spectraguard/datasets/{category}/{slug}/{version}/{relative_path}"

        def download_artifact_cached(
            self,
            key,
            destination,
            *,
            expected_sha256,
            expected_size_bytes,
        ):
            self.checked.append(key)
            assert Path(destination).is_file()
            assert hashlib.sha256(Path(destination).read_bytes()).hexdigest() == expected_sha256
            assert Path(destination).stat().st_size == expected_size_bytes
            return SimpleNamespace(from_cache=True)

    store = CacheStore()
    result = prepare_verified_cache(manifest_dir, store=store)

    assert result["checked_files"] == 1
    assert result["reused_local_cache_files"] == 1
    assert result["downloaded_missing_or_changed_files"] == 0
    assert result["r2_transfers_per_epoch"] == 0
    assert len(store.checked) == 1
