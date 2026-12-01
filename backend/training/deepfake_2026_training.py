"""Train the existing RGB, FFT, and Fusion baselines on Dataset A manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from backend.app.r2 import R2ArtifactStore
from backend.training import fft_baseline, fusion_baseline, rgb_baseline
from backend.training.checkpoint_io import checkpoint_metadata, load_checkpoint
from backend.training.deepfake_2026_manifest import (
    DATASET_KEY,
    DATASET_SLUG,
    NORMALIZED_LABEL_MAPPING,
    RAW_LABEL_MAPPING,
)
from backend.training.deepfake_2026_sync import prepare_verified_cache

DEFAULT_MANIFEST_DIR = Path(
    "external_datasets/_staging/kaggle/deepfake_2026/v1/manifests"
)
DEFAULT_OUTPUT_ROOT = Path("experiments/kaggle-2026/deepfake-2026")
CLASS_TO_IDX = {"real": 0, "fake": 1}
TRAINERS = {
    "rgb": rgb_baseline.train,
    "fft": fft_baseline.train,
    "fusion": fusion_baseline.train,
}


def _string_keyed_mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Dataset A summary field {field!r} must be an object.")
    return {str(key): item for key, item in cast(dict[str, Any], value).items()}


def _read_summary(manifest_dir: Path) -> dict[str, Any]:
    path = manifest_dir / "deepfake_2026_summary.json"
    try:
        value: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read Dataset A manifest summary: {path}") from exc
    summary = _string_keyed_mapping(value, "summary")
    identity = _string_keyed_mapping(
        summary.get("dataset_identity"),
        "dataset_identity",
    )
    if identity.get("slug") != DATASET_SLUG:
        raise ValueError("Dataset A manifest summary has an unexpected Kaggle identity.")
    if summary.get("schema_version") != 2 or not summary.get("training_ready"):
        raise ValueError("Dataset A v2 manifest is not marked training-ready.")
    for name in ("dataset_manifest_hash", "split_manifest_hash"):
        digest = str(summary.get(name) or "")
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest.lower()):
            raise ValueError(f"Dataset A summary has an invalid {name}.")
    if summary.get("source_label_mapping") != RAW_LABEL_MAPPING:
        raise ValueError("Dataset A source-label mapping differs from the verified mapping.")
    if summary.get("normalized_label_mapping") != NORMALIZED_LABEL_MAPPING:
        raise ValueError("Dataset A normalized-label mapping differs from the project convention.")
    if summary.get("class_to_idx") != CLASS_TO_IDX:
        raise ValueError("Dataset A class_to_idx differs from the project convention.")
    return summary


def _representative_source_resolution(summary: dict[str, Any]) -> tuple[str, str]:
    dimensions = _string_keyed_mapping(
        summary.get("dimension_statistics"),
        "dimension_statistics",
    )
    width = dimensions.get("median_width")
    height = dimensions.get("median_height")
    if (
        width is None
        or height is None
        or float(width) <= 0
        or float(height) <= 0
    ):
        raise ValueError("Manifest lacks decoded image dimensions for the input contract.")
    return (
        f"{int(round(float(width)))}x{int(round(float(height)))}",
        "per-axis median of decoded valid image dimensions; individual dimensions vary",
    )


def run_training(
    manifest_dir: str | Path = DEFAULT_MANIFEST_DIR,
    output_root: str | Path = DEFAULT_OUTPUT_ROOT,
    *,
    run_name: str,
    epochs: int = 30,
    batch_size: int = 16,
    learning_rate: float = 1e-4,
    weight_decay: float = 1e-4,
    seed: int = 42,
    max_records: int | None = None,
    pretrained: bool = True,
    amp: bool = True,
    grad_clip_norm: float = 1.0,
    early_stopping_patience: int = 7,
    class_imbalance: bool = True,
    cosine_annealing: bool = True,
    upload_checkpoint_to_r2: bool = False,
    use_r2_cache: bool = True,
    store: R2ArtifactStore | None = None,
) -> dict[str, Any]:
    if not run_name or Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("run_name must be a single safe path component.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")
    if weight_decay != 1e-4:
        raise ValueError("Dataset A training is configured with weight_decay=1e-4.")
    if seed != 42:
        raise ValueError("Dataset A training is configured with seed=42.")
    if grad_clip_norm != 1.0:
        raise ValueError("Dataset A training is configured with grad_clip_norm=1.0.")
    if early_stopping_patience != 7:
        raise ValueError("Dataset A training is configured with patience=7.")
    if not cosine_annealing or not class_imbalance:
        raise ValueError("Cosine annealing and train-only class imbalance handling are required.")

    directory = Path(manifest_dir)
    summary = _read_summary(directory)
    output_base = Path(output_root)
    output_dirs = {
        model_name: output_base / model_name / run_name
        for model_name in TRAINERS
    }
    collisions = [str(path) for path in output_dirs.values() if path.exists()]
    if collisions:
        raise FileExistsError(
            "Refusing to overwrite existing training outputs: " + ", ".join(collisions)
        )

    representative_resolution, resolution_basis = _representative_source_resolution(summary)
    r2_store = store
    cache_result = None
    if use_r2_cache:
        r2_store = r2_store or R2ArtifactStore()
        cache_result = prepare_verified_cache(
            directory,
            store=r2_store,
            dataset_version=str(summary["dataset_identity"]["version"]),
            max_records=max_records,
        )
    elif upload_checkpoint_to_r2:
        r2_store = r2_store or R2ArtifactStore()

    results: dict[str, Any] = {
        "dataset_slug": DATASET_SLUG,
        "dataset_version": str(summary["dataset_identity"]["version"]),
        "run_name": run_name,
        "dataset_manifest_hash": summary["dataset_manifest_hash"],
        "split_manifest_hash": summary["split_manifest_hash"],
        "r2_cache": cache_result,
        "models": {},
    }
    for model_name, trainer in TRAINERS.items():
        config = rgb_baseline.TrainingConfig(
            task=DATASET_KEY,
            detection_task="face_manipulation",
            manifest_dir=directory,
            output_dir=output_dirs[model_name],
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            seed=seed,
            max_records=max_records,
            pretrained=pretrained,
            source_resolution=representative_resolution,
            model_input_size=224,
            cosine_annealing=cosine_annealing,
            amp=amp,
            grad_clip_norm=grad_clip_norm,
            early_stopping_patience=early_stopping_patience,
            class_imbalance=class_imbalance,
            dataset_manifest_hash=str(summary["dataset_manifest_hash"]),
            split_manifest_hash=str(summary["split_manifest_hash"]),
            class_to_idx=CLASS_TO_IDX,
            source_label_mapping=RAW_LABEL_MAPPING,
            normalized_label_mapping=NORMALIZED_LABEL_MAPPING,
            source_resolution_basis=resolution_basis,
        )
        report = trainer(config)
        checkpoint_path = Path(str(report["best_checkpoint"]))
        checkpoint = load_checkpoint(checkpoint_path)
        metadata = checkpoint_metadata(checkpoint)
        expected_metadata: dict[str, Any] = {
            "class_to_idx": CLASS_TO_IDX,
            "dataset_manifest_hash": summary["dataset_manifest_hash"],
            "split_manifest_hash": summary["split_manifest_hash"],
            "source_label_mapping": RAW_LABEL_MAPPING,
            "normalized_label_mapping": NORMALIZED_LABEL_MAPPING,
        }
        missing_metadata = [
            key for key, expected in expected_metadata.items()
            if metadata.get(key) != expected
        ]
        if missing_metadata:
            raise RuntimeError(
                f"{model_name} checkpoint is missing verified metadata: "
                + ", ".join(missing_metadata)
            )

        checkpoint_upload: dict[str, Any] | None = None
        if upload_checkpoint_to_r2:
            if r2_store is None:
                raise RuntimeError("Checkpoint R2 upload was requested without an R2 store.")
            version = str(summary["dataset_identity"]["version"])
            key = (
                "spectraguard/experiments/kaggle-2026/deepfake-2026/"
                f"{model_name}/{run_name}/{checkpoint_path.name}"
            )
            result = r2_store.upload_artifact_verified(
                checkpoint_path,
                key,
                metadata={
                    "dataset_slug": DATASET_SLUG,
                    "dataset_version": version,
                    "artifact_role": "trained_checkpoint",
                },
            )
            checkpoint_upload = {
                "key": result.key,
                "size_bytes": result.size_bytes,
                "sha256": result.sha256,
            }
        results["models"][model_name] = {
            "output_dir": str(output_dirs[model_name]),
            "checkpoint": str(checkpoint_path),
            "checkpoint_metadata_validated": True,
            "checkpoint_uploaded_to_r2": checkpoint_upload,
            "report": report,
        }
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train_parser = subparsers.add_parser("train-all")
    train_parser.add_argument("--manifest-dir", type=Path, default=DEFAULT_MANIFEST_DIR)
    train_parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    train_parser.add_argument("--run-name", required=True)
    train_parser.add_argument("--epochs", type=int, default=30)
    train_parser.add_argument("--batch-size", type=int, default=16)
    train_parser.add_argument("--learning-rate", type=float, default=1e-4)
    train_parser.add_argument("--weight-decay", type=float, default=1e-4)
    train_parser.add_argument("--seed", type=int, default=42)
    train_parser.add_argument("--max-records", type=int)
    train_parser.add_argument("--no-pretrained", action="store_true")
    train_parser.add_argument("--amp", dest="amp", action="store_true")
    train_parser.add_argument("--no-amp", dest="amp", action="store_false")
    train_parser.add_argument("--grad-clip-norm", type=float, default=1.0)
    train_parser.add_argument("--early-stopping-patience", type=int, default=7)
    train_parser.add_argument("--skip-r2-cache", action="store_true")
    train_parser.add_argument("--upload-checkpoint-to-r2", action="store_true")
    train_parser.set_defaults(amp=True)
    args = parser.parse_args(argv)
    try:
        result = run_training(
            manifest_dir=args.manifest_dir,
            output_root=args.output_root,
            run_name=args.run_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            seed=args.seed,
            max_records=args.max_records,
            pretrained=not args.no_pretrained,
            amp=args.amp,
            grad_clip_norm=args.grad_clip_norm,
            early_stopping_patience=args.early_stopping_patience,
            class_imbalance=True,
            cosine_annealing=True,
            upload_checkpoint_to_r2=args.upload_checkpoint_to_r2,
            use_r2_cache=not args.skip_r2_cache,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Dataset A training failed: {exc}")
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
