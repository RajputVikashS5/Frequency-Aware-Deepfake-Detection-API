"""Reproducible, checkpoint-backed evaluation for image classifiers."""

from __future__ import annotations

import argparse
import csv
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.linear_model import LogisticRegression

from backend.app.frequency import preprocess_fft
from backend.app.input_contract import InputContract
from backend.app.preprocessing import preprocess_rgb
from backend.training.fft_baseline import build_fft_model
from backend.training.fusion_baseline import RGBFFTFusionModel
from backend.training.metrics import (
    bootstrap_confidence_intervals,
    compute_metrics,
    select_threshold,
)
from backend.training.rgb_baseline import (
    build_model,
    read_manifest,
)
from backend.training.checkpoint_io import load_checkpoint
from backend.training.checkpoint_io import checkpoint_metadata
from backend.training.manifest_schema import TASKS


def _metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    return compute_metrics(labels, scores, threshold)


def bootstrap_intervals(
    labels: np.ndarray,
    scores: np.ndarray,
    *,
    threshold: float,
    seed: int = 42,
    iterations: int = 1000,
) -> dict[str, dict[str, float | None]]:
    return bootstrap_confidence_intervals(
        labels, scores, threshold, resamples=iterations, seed=seed
    )


def _open_image(path: str) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def _fft_tensor(
    image: Image.Image, mode: str, contract: InputContract
) -> torch.Tensor:
    if mode == "native":
        native = preprocess_fft(image, target_size=contract.source_resolution)
        height, width = contract.model_input_size
        source_height, source_width = contract.source_resolution
        padded = np.zeros((3, height, width), dtype=np.float32)
        copy_height = min(height, source_height)
        copy_width = min(width, source_width)
        source_y = max(0, (source_height - height) // 2)
        source_x = max(0, (source_width - width) // 2)
        target_y = max(0, (height - source_height) // 2)
        target_x = max(0, (width - source_width) // 2)
        padded[
            :,
            target_y:target_y + copy_height,
            target_x:target_x + copy_width,
        ] = native[
            :,
            source_y:source_y + copy_height,
            source_x:source_x + copy_width,
        ]
        return torch.from_numpy(padded)
    return torch.from_numpy(preprocess_fft(image, contract=contract))


def _scores(
    model_name: str,
    model: torch.nn.Module,
    rows: list[Any],
    *,
    fft_input: str,
    contract: InputContract,
    transform: Callable[[Image.Image], Image.Image] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    labels: list[int] = []
    scores: list[float] = []
    model.eval()
    with torch.inference_mode():
        for row in rows:
            image = _open_image(row.path)
            if transform:
                image = transform(image)
            rgb = preprocess_rgb(image, contract=contract).unsqueeze(0)
            fft = _fft_tensor(image, fft_input, contract).unsqueeze(0)
            if model_name == "rgb":
                logits = model(rgb)
            elif model_name == "fft":
                logits = model(fft)
            else:
                logits = model(rgb, fft)
            labels.append(row.label)
            scores.append(float(torch.softmax(logits, dim=1)[0, 1]))
    return np.asarray(labels), np.asarray(scores)


def _baseline_features(rows: list[Any]) -> np.ndarray:
    features = []
    for row in rows:
        array = np.asarray(_open_image(row.path), dtype=np.float32) / 255.0
        features.append([float(array.mean()), float(array.std())])
    return np.asarray(features, dtype=np.float64)


def _evaluate_trivial_baseline(
    train_rows: list[Any],
    test_rows: list[Any],
    *,
    seed: int,
    threshold: float,
) -> dict[str, Any]:
    train_labels = np.asarray([row.label for row in train_rows], dtype=int)
    test_labels = np.asarray([row.label for row in test_rows], dtype=int)
    if set(train_labels.tolist()) != {0, 1}:
        raise ValueError("Training split must contain both labels for the trivial baseline")
    baseline = LogisticRegression(random_state=seed)
    baseline.fit(_baseline_features(train_rows), train_labels)
    test_scores = baseline.predict_proba(_baseline_features(test_rows))[:, 1]
    return {
        **_metrics(test_labels, test_scores, threshold),
        "fit_split": "train",
        "fit_count": len(train_rows),
    }


def _read_group_values(
    manifest_path: Path,
    requested_columns: Sequence[str] | None,
    *,
    expected_rows: int,
) -> tuple[dict[str, list[str]], list[str]]:
    if not requested_columns:
        return {}, []
    with manifest_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        raw_rows = list(reader)
    present = [column for column in requested_columns if column in fieldnames]
    missing = [column for column in requested_columns if column not in fieldnames]
    if len(raw_rows) != expected_rows:
        raise ValueError(
            f"{manifest_path} has {len(raw_rows)} rows but evaluation loaded "
            f"{expected_rows}; cannot align group values"
        )
    values = {
        column: [
            str(row.get(column) or "").strip() or "(missing)"
            for row in raw_rows
        ]
        for column in present
    }
    return values, missing


def _per_group_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    group_values: dict[str, list[str]],
    threshold: float,
) -> dict[str, dict[str, dict[str, Any]]]:
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for column, values in group_values.items():
        column_metrics: dict[str, dict[str, Any]] = {}
        for value in dict.fromkeys(values):
            indexes = np.asarray([index for index, item in enumerate(values) if item == value])
            column_metrics[value] = _metrics(
                labels[indexes], scores[indexes], threshold
            )
        result[column] = column_metrics
    return result


def _score_direction_warning(roc_auc: float | None) -> str | None:
    if roc_auc is not None and roc_auc < 0.4:
        return "ROC-AUC is below 0.4; labels or score direction may be inverted."
    return None


def _load_model(
    model_name: str,
    checkpoint: Path,
    *,
    expected_task: str | None = None,
) -> tuple[torch.nn.Module, InputContract]:
    payload = load_checkpoint(checkpoint)
    config = checkpoint_metadata(payload)
    contract = InputContract.from_meta(config)
    if expected_task is not None and contract.task != expected_task:
        raise ValueError(
            f"Checkpoint task mismatch: requested {expected_task!r}, "
            f"metadata contains {contract.task!r}"
        )
    if model_name == "rgb":
        model = build_model(pretrained=False)
    elif model_name == "fft":
        model = build_fft_model(pretrained=False)[0]
    else:
        model = RGBFFTFusionModel(pretrained=False)
    model.load_state_dict(payload["model_state"], strict=True)
    return model, contract


def evaluate(
    model_name: str,
    checkpoint: Path,
    manifest_dir: Path,
    *,
    threshold: float,
    threshold_source: str = "caller-supplied",
    task: str | None = None,
    fft_input: str = "upsampled",
    seed: int = 42,
    group_columns: Sequence[str] | None = None,
) -> dict[str, Any]:
    model, contract = _load_model(model_name, checkpoint)
    expected_task = task or contract.task
    if contract.task != expected_task:
        raise ValueError(
            f"Checkpoint task mismatch: requested {expected_task!r}, "
            f"metadata contains {contract.task!r}"
        )
    train_rows = read_manifest(manifest_dir / "train.csv", "train")
    rows = read_manifest(manifest_dir / "test.csv", "test")
    _validate_task_rows(
        train_rows + rows,
        expected_task=expected_task,
        manifest_path=manifest_dir,
    )
    labels, scores = _scores(
        model_name, model, rows, fft_input=fft_input, contract=contract
    )
    metrics = _metrics(labels, scores, threshold)
    group_values, skipped_group_columns = _read_group_values(
        manifest_dir / "test.csv", group_columns, expected_rows=len(rows)
    )
    result: dict[str, Any] = {
        "model": model_name,
        "task": contract.task,
        "checkpoint": str(checkpoint),
        "manifest_dir": str(manifest_dir.resolve()),
        "test_count": len(rows),
        "class_counts": {
            str(label): int(np.count_nonzero(labels == label))
            for label in (0, 1)
        },
        "statistical_warning": len(rows) < 200,
        "metrics": metrics,
        "bootstrap_95": bootstrap_intervals(
            labels,
            scores,
            threshold=threshold,
            seed=42,
            iterations=1000,
        ),
        "fft_input": fft_input,
        "input_contract": {
            "source_resolution": contract.source_resolution,
            "model_input_size": contract.model_input_size,
            "task": contract.task,
        },
        "trivial_baseline": {},
        "robustness": {},
        "threshold": threshold,
        "threshold_source": threshold_source,
        "score_semantics": "scores are P(label_name == 'fake'); numeric label 1 means fake",
        "score_direction_warning": _score_direction_warning(metrics["roc_auc"]),
        "per_group_metrics": _per_group_metrics(
            labels, scores, group_values, threshold
        ),
        "skipped_group_columns": skipped_group_columns,
    }

    result["trivial_baseline"] = _evaluate_trivial_baseline(
        train_rows, rows, seed=seed, threshold=threshold
    )

    corruptions: dict[str, Callable[[Image.Image], Image.Image]] = {
        "jpeg_q30": lambda image: Image.open(
            io.BytesIO(_encode_jpeg(image, 30))
        ).convert("RGB"),
        "jpeg_q60": lambda image: Image.open(
            io.BytesIO(_encode_jpeg(image, 60))
        ).convert("RGB"),
        "jpeg_q90": lambda image: Image.open(
            io.BytesIO(_encode_jpeg(image, 90))
        ).convert("RGB"),
        "resize": lambda image: image.resize(
            (
                max(1, contract.source_resolution[1] // 2),
                max(1, contract.source_resolution[0] // 2),
            )
        ).resize((contract.model_input_size[1], contract.model_input_size[0])),
        "blur": lambda image: image.filter(ImageFilter.GaussianBlur(1.0)),
        "noise": lambda image: _add_noise(image, seed),
    }
    for name, transform in corruptions.items():
        corrupted_labels, corrupted_scores = _scores(
            model_name,
            model,
            rows,
            fft_input=fft_input,
            contract=contract,
            transform=transform,
        )
        result["robustness"][name] = _metrics(
            corrupted_labels, corrupted_scores, threshold
        )
    return result


def _validate_task_rows(
    rows: Sequence[Any],
    *,
    expected_task: str | None,
    manifest_path: Path,
) -> None:
    counts = Counter(row.task for row in rows if getattr(row, "task", ""))
    if len(counts) > 1:
        raise ValueError(
            f"{manifest_path} contains mixed task values; "
            f"counts: {dict(sorted(counts.items()))}"
        )
    if expected_task and counts and set(counts) != {expected_task}:
        raise ValueError(
            f"{manifest_path} task does not match requested task {expected_task!r}; "
            f"counts: {dict(sorted(counts.items()))}"
        )


def _encode_jpeg(image: Image.Image, quality: int) -> bytes:
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=quality)
    return output.getvalue()


def _add_noise(image: Image.Image, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    array = np.asarray(image, dtype=np.int16)
    noise = rng.normal(0, 8, size=array.shape)
    return Image.fromarray(np.clip(array + noise, 0, 255).astype(np.uint8), "RGB")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-only", action="store_true", required=True)
    parser.add_argument("--model", choices=("rgb", "fft", "fusion"), required=True)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--fft-input", choices=("native", "upsampled"), default="upsampled")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--group-columns", nargs="*", default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    repository_root = Path(__file__).resolve().parents[2]
    output_path: Path | None = None
    if args.output is not None:
        output_path = args.output
        if not output_path.is_absolute():
            output_path = repository_root / output_path
        output_path = output_path.resolve()
        name = output_path.name.lower()
        if output_path.suffix.lower() != ".json":
            raise ValueError("Evaluation output path must use the .json extension")
        if name.startswith(".env") or any(
            marker in name for marker in ("secret", "credential", "password", "token")
        ):
            raise ValueError(f"Refusing to write evaluation output to a sensitive-looking path: {output_path}")
        protected_roots = (
            repository_root / "data",
            repository_root / "external_datasets",
            repository_root / "experiments",
            repository_root / "evaluation_results",
            repository_root / ".venv",
            repository_root / "jupyter-project" / ".venv",
            repository_root / "notebooks",
        )
        if any(output_path == root.resolve() or root.resolve() in output_path.parents for root in protected_roots):
            raise ValueError(f"Refusing to write evaluation output under a protected path: {output_path}")
        if output_path.exists() and not args.force:
            raise FileExistsError(
                f"Refusing to overwrite {output_path}; pass --force to replace it"
            )
        if output_path.exists() and not output_path.is_file():
            raise IsADirectoryError(f"Evaluation output is not a file: {output_path}")

    validation_model, validation_contract = _load_model(args.model, args.checkpoint)
    if validation_contract.task != args.task:
        raise ValueError(
            f"Checkpoint task mismatch: requested {args.task!r}, "
            f"metadata contains {validation_contract.task!r}"
        )
    validation_rows = read_manifest(args.manifest_dir / "val.csv", "val")
    _validate_task_rows(
        validation_rows, expected_task=args.task, manifest_path=args.manifest_dir / "val.csv"
    )
    validation_labels, validation_scores = _scores(
        args.model,
        validation_model,
        validation_rows,
        fft_input=args.fft_input,
        contract=validation_contract,
    )
    threshold = select_threshold(
        validation_labels, validation_scores, rule="balanced_accuracy"
    )
    report = evaluate(
        args.model,
        args.checkpoint,
        args.manifest_dir,
        threshold=threshold,
        threshold_source="validation split: balanced_accuracy",
        task=args.task,
        fft_input=args.fft_input,
        seed=args.seed,
        group_columns=args.group_columns,
    )
    serialized_report = json.dumps(report, indent=2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized_report + "\n", encoding="utf-8")
    print(serialized_report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
