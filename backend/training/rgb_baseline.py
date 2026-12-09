"""Independent RGB ResNet-18 baselines for FaceForensics++ images and CIFAKE."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageFilter, UnidentifiedImageError
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
import sys
from torchvision.models import ResNet18_Weights, resnet18

from backend.training.checkpoint_io import load_checkpoint, save_checkpoint
from backend.training.manifest import validate_row
from backend.training.training_runtime import (
    accumulated_optimizer_step,
    autocast_context,
    build_training_controls,
    effective_batch_size,
    optimizer_step,
    resolve_training_device,
)
from backend.app.input_contract import InputContract

# Resolution augmentation imports
try:
    from backend.app.resolution_augmentation import (
        apply_resolution_augmentation,
        ResolutionStrategy,
    )
except ImportError:
    from app.resolution_augmentation import (
        apply_resolution_augmentation,
        ResolutionStrategy,
    )

# Ensure repository root and backend directory are on sys.path
_repo_root = str(Path(__file__).resolve().parents[2])
_backend_dir = str(Path(__file__).resolve().parents[1])
for _p in (_repo_root, _backend_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from backend.app.preprocessing import preprocess_rgb
except ModuleNotFoundError:
    from app.preprocessing import preprocess_rgb

SUPPORTED_ARCHITECTURES = ("resnet18",)
SUPPORTED_DETECTION_TASKS = ("ai_generated_vs_real", "face_manipulation")
DATASET_TO_TASK = {
    "cifake": "ai_generated_vs_real",
    "faceforensicspp": "face_manipulation",
    "forgerynet": "face_manipulation",
    "deepfake_2026": "face_manipulation",
    "ai_vs_human": "ai_generated_vs_real",
}


@dataclass(frozen=True)
class TrainingConfig:
    task: str
    manifest_dir: Path
    output_dir: Path
    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 42
    num_workers: int = 0
    max_records: int | None = None
    pretrained: bool = True
    source_frame_manifest: Path | None = None
    fft_norm: str = "minmax"
    threshold: float = 0.5
    temperature: float = 1.0
    uncertainty_low: float = 0.35
    uncertainty_high: float = 0.65
    source_resolution: str | None = None
    model_input_size: int = 224
    augment_degradation: bool = False
    model_type: str = "resnet18"
    width_multiplier: float = 1.0
    resolution_augmentation: bool = False
    min_resolution: int = 128
    max_resolution: int = 320
    detection_task: str | None = None
    cosine_annealing: bool = False
    amp: bool = False
    grad_clip_norm: float | None = None
    early_stopping_patience: int | None = None
    class_imbalance: bool = False
    dataset_manifest_hash: str | None = None
    split_manifest_hash: str | None = None
    class_to_idx: dict[str, int] | None = None
    source_label_mapping: dict[str, int] | None = None
    normalized_label_mapping: dict[str, int] | None = None
    source_resolution_basis: str | None = None
    require_cuda: bool = False
    device_index: int = 0
    gradient_accumulation_steps: int = 1
    cuda_max_split_size_mb: int | None = None
    checkpoint_at_epoch: bool = True
    checkpoint_at_validation_improvement: bool = True


@dataclass(frozen=True)
class ManifestRow:
    path: str
    label: int
    label_name: str
    group_id: str
    split: str
    task: str = ""


def resolve_training_task(task: str, dataset: str | None = None) -> tuple[str, str]:
    """Resolve canonical detection task and legacy dataset selector."""
    if task in DATASET_TO_TASK:
        inferred_dataset = task
        detection_task = DATASET_TO_TASK[task]
        dataset = dataset or inferred_dataset
    elif task in SUPPORTED_DETECTION_TASKS:
        detection_task = task
        if dataset is None and task == "ai_generated_vs_real":
            dataset = "cifake"
        if dataset is None:
            raise ValueError(
                "--dataset is required with --task face_manipulation "
                "(choose faceforensicspp or forgerynet)"
            )
    else:
        raise ValueError(
            f"Unsupported task {task!r}; expected one of "
            f"{', '.join(SUPPORTED_DETECTION_TASKS)}"
        )
    if dataset not in DATASET_TO_TASK:
        raise ValueError(f"Unsupported dataset {dataset!r}")
    if DATASET_TO_TASK[dataset] != detection_task:
        raise ValueError(
            f"Dataset {dataset!r} belongs to {DATASET_TO_TASK[dataset]!r}, "
            f"not requested task {detection_task!r}"
        )
    return dataset, detection_task


def load_manifest_provenance(config: "TrainingConfig") -> "TrainingConfig":
    """Populate checkpoint provenance fields from a manifest-dir summary, if present.

    Reads the first ``*_summary.json`` in the manifest directory and fills the
    currently-empty TrainingConfig provenance fields (``class_to_idx``,
    ``dataset_manifest_hash``, ``split_manifest_hash``, and the label mappings) so the
    resulting checkpoint carries full dataset provenance. Fields already set are kept.
    """
    import dataclasses

    for candidate in sorted(config.manifest_dir.glob("*_summary.json")):
        try:
            summary: dict[str, Any] = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        updates: dict[str, Any] = {}
        if config.class_to_idx is None and summary.get("class_to_idx"):
            updates["class_to_idx"] = summary["class_to_idx"]
        if config.dataset_manifest_hash is None and summary.get("dataset_manifest_hash"):
            updates["dataset_manifest_hash"] = summary["dataset_manifest_hash"]
        if config.split_manifest_hash is None and summary.get("split_manifest_hash"):
            updates["split_manifest_hash"] = summary["split_manifest_hash"]
        if config.source_label_mapping is None and summary.get("raw_label_mapping"):
            updates["source_label_mapping"] = summary["raw_label_mapping"]
        if config.normalized_label_mapping is None and summary.get("normalized_label_mapping"):
            updates["normalized_label_mapping"] = summary["normalized_label_mapping"]
        if updates:
            config = dataclasses.replace(config, **updates)
        break
    return config


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_loader(dataset: Dataset, config: TrainingConfig, *, shuffle: bool) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(config.seed)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def json_safe_config(config: TrainingConfig, **extra: Any) -> dict[str, Any]:
    value = asdict(config)
    dataset, detection_task = resolve_training_task(
        config.detection_task or config.task,
        config.task if config.detection_task else None,
    )
    value["dataset"] = dataset
    value["task"] = detection_task
    value["detection_task"] = detection_task
    value["manifest_dir"] = str(config.manifest_dir)
    value["output_dir"] = str(config.output_dir)
    value["source_frame_manifest"] = (
        str(config.source_frame_manifest) if config.source_frame_manifest else None
    )
    value.update(extra)
    value.setdefault("label_semantics", {
        "ai_generated_vs_real": "AI-generated versus real",
        "face_manipulation": "manipulated versus authentic",
    }.get(detection_task, "unknown"))
    value.setdefault("score_type", "uncalibrated model probability")
    value.setdefault("threshold", config.threshold)
    value.setdefault("temperature", config.temperature)
    value.setdefault("uncertainty_band", [config.uncertainty_low, config.uncertainty_high])
    value.setdefault("model_input_size", config.model_input_size)
    if config.source_resolution is not None:
        value.setdefault("source_resolution", config.source_resolution)
    return value


def json_safe_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def apply_training_degradation(image: Image.Image, enabled: bool) -> Image.Image:
    """Apply class-independent upload-like degradation when enabled."""
    if not enabled:
        return image
    if random.random() < 0.7:
        scale = random.choice((0.125, 0.25, 0.5, 0.75, 1.0))
        small = max(8, int(min(image.size) * scale))
        image = image.resize((small, small), Image.Resampling.BILINEAR)
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
    if random.random() < 0.5:
        output = io.BytesIO()
        image.save(output, format="JPEG", quality=random.randint(30, 95))
        image = Image.open(io.BytesIO(output.getvalue())).convert("RGB")
    if random.random() < 0.25:
        image = image.filter(ImageFilter.GaussianBlur(radius=0.5))
    if random.random() < 0.25:
        values = np.asarray(image, dtype=np.int16)
        noise = np.random.normal(0, 3, values.shape)
        image = Image.fromarray(np.clip(values + noise, 0, 255).astype(np.uint8), "RGB")
    return image


def _resolve_path(value: str, manifest_dir: Path) -> Path:
    candidate = Path(value)
    if candidate.is_file():
        return candidate
    root = Path.cwd()
    candidates = (root / candidate, manifest_dir / candidate, manifest_dir.parent / candidate)
    for path in candidates:
        if path.is_file():
            return path
    return candidate


def read_manifest(
    path: Path,
    expected_split: str,
    *,
    max_records: int | None = None,
    expected_task: str | None = None,
) -> list[ManifestRow]:
    if not path.is_file():
        raise FileNotFoundError(f"Manifest does not exist: {path}")
    with path.open(newline="", encoding="utf-8") as handle:
        raw_rows = list(csv.DictReader(handle))
    return read_manifest_rows(
        raw_rows,
        path,
        expected_split,
        max_records=max_records,
        expected_task=expected_task,
    )


def read_manifest_rows(
    raw_rows: list[dict[str, str]],
    path: Path,
    expected_split: str,
    *,
    max_records: int | None = None,
    expected_task: str | None = None,
) -> list[ManifestRow]:
    """Parse already-read manifest rows using the same checks as read_manifest."""
    task_counts = Counter(
        str(raw.get("task") or "").strip()
        for raw in raw_rows
        if str(raw.get("task") or "").strip()
    )
    if len(task_counts) > 1:
        raise ValueError(
            f"{path} contains mixed task values; counts: {dict(sorted(task_counts.items()))}"
        )
    if expected_task and task_counts and set(task_counts) != {expected_task}:
        raise ValueError(
            f"{path} task does not match requested task {expected_task!r}; "
            f"counts: {dict(sorted(task_counts.items()))}"
        )
    rows: list[ManifestRow] = []
    for line_no, raw in enumerate(raw_rows, start=2):
        raw["__file__"] = str(path)
        role = str(raw.get("role") or "").strip().lower()
        if role == "external":
            raise ValueError(
                f"{path}:line {line_no}: role='external' rows cannot be used "
                "by the training manifest reader"
            )
        if role and role not in {"train", "val", "test"}:
            raise ValueError(f"{path}:line {line_no}: invalid role={role!r}")
        split_value = str(raw.get("split") or "").strip()
        if split_value:
            if split_value != expected_split:
                raise ValueError(
                    f"{path} has split={split_value!r}; expected {expected_split!r}"
                )
            if role and role != expected_split:
                raise ValueError(
                    f"{path}:line {line_no}: role={role!r} conflicts with "
                    f"split={split_value!r}"
                )
            split = split_value
        elif role:
            split = role
        else:
            raise ValueError(
                f"{path}:line {line_no}: neither split nor role is present"
            )
        label_name, label = validate_row(raw, line_no)
        if split != expected_split:
            continue
        image_path = str(raw.get("path") or "").strip()
        group_id = str(raw.get("group_id") or raw.get("group_key") or "").strip()
        quality = str(raw.get("group_key_quality") or "").strip().lower()
        if not image_path:
            raise ValueError(f"{path}:line {line_no}: path is required")
        if not group_id and quality != "unavailable":
            raise ValueError(
                f"{path}:line {line_no}: a group identifier is required unless "
                "group_key_quality is unavailable"
            )
        rows.append(
            ManifestRow(
                image_path,
                label,
                label_name,
                group_id,
                split,
                str(raw.get("task") or "").strip(),
            )
        )
    if max_records is not None:
        if max_records < 2:
            raise ValueError("max_records must be at least 2 so both labels can be represented")
        # CSVs are commonly label-sorted. Keep a deterministic balanced subset for
        # smoke tests instead of accidentally training on one class only.
        per_label = max_records // 2
        selected: dict[int, list[ManifestRow]] = {0: [], 1: []}
        for row in rows:
            if len(selected[row.label]) < per_label:
                selected[row.label].append(row)
        rows = selected[0] + selected[1]
    if not rows:
        raise ValueError(f"{path} contains no records")
    return rows


def validate_task_manifests(config: TrainingConfig) -> dict[str, Any]:
    if config.task not in DATASET_TO_TASK:
        raise ValueError(
            "dataset must be faceforensicspp, forgerynet, or cifake"
        )
    expected_task = config.detection_task or DATASET_TO_TASK[config.task]
    if expected_task != DATASET_TO_TASK[config.task]:
        raise ValueError(
            f"Dataset {config.task!r} is incompatible with task {expected_task!r}"
        )
    external_card = config.manifest_dir / "external-test-dataset-card.json"
    if config.task == "cifake" and external_card.is_file():
        card = json.loads(external_card.read_text(encoding="utf-8"))
        if card.get("external_evaluation_only") is not True:
            raise ValueError("CIFAKE external-test card must be evaluation-only")
    if config.task in {"faceforensicspp", "forgerynet"}:
        source_manifest = config.source_frame_manifest
        if source_manifest is None:
            raise ValueError(
                "FaceForensics++ training requires --source-frame-manifest "
                "pointing to the official frame-manifest.csv"
            )
        if not source_manifest.is_file():
            raise ValueError(
                "FaceForensics++ training requires frame-manifest.csv with "
                "source_video_key and manipulation_type fields"
            )
        with source_manifest.open(newline="", encoding="utf-8") as handle:
            fields = set(csv.DictReader(handle).fieldnames or ())
        required = {"path", "label_name", "label", "group_id", "source_video_key", "manipulation_type"}
        if not required.issubset(fields):
            raise ValueError(
                "FaceForensics++ frame-manifest.csv lacks validated source/manipulation fields"
            )
    splits = {
        name: read_manifest(
            config.manifest_dir / f"{name}.csv",
            name,
            max_records=config.max_records,
            expected_task=expected_task,
        )
        for name in ("train", "val", "test")
    }
    task_counts = Counter(
        row.task
        for split_rows in splits.values()
        for row in split_rows
        if row.task
    )
    if len(task_counts) > 1:
        raise ValueError(
            "Training manifests contain multiple detection tasks; counts: "
            f"{dict(sorted(task_counts.items()))}"
        )
    for split_name, split_rows in splits.items():
        if {row.label for row in split_rows} != {0, 1}:
            raise ValueError(f"{split_name}.csv must contain both real and fake samples")
    external_rows: list[ManifestRow] = []
    if config.task == "cifake":
        external_rows = read_manifest(
            config.manifest_dir / "external-test.csv",
            "external-test",
            max_records=config.max_records,
        )
    all_rows = [row for rows in splits.values() for row in rows] + external_rows
    locations: dict[str, set[str]] = {}
    missing: list[str] = []
    duplicates: list[str] = []
    pixel_duplicates: list[str] = []
    seen: set[str] = set()
    seen_pixels: dict[str, str] = {}
    for row in all_rows:
        path = _resolve_path(row.path, config.manifest_dir)
        key = str(path.resolve())
        if row.split != "external-test" and row.group_id:
            locations.setdefault(row.group_id, set()).add(row.split)
        if not path.is_file():
            missing.append(row.path)
        if row.split != "external-test" and key in seen:
            duplicates.append(row.path)
        if row.split != "external-test":
            seen.add(key)
        try:
            with Image.open(path) as image:
                image.verify()
            with Image.open(path) as image:
                pixel_hash = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            if pixel_hash in seen_pixels:
                pixel_duplicates.append(row.path)
            else:
                seen_pixels[pixel_hash] = row.path
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Unreadable image {row.path}: {exc}") from exc
    leakage = sorted(group for group, split_names in locations.items() if len(split_names) > 1)
    if missing:
        raise ValueError(f"{config.task} manifest has {len(missing)} missing image files")
    if duplicates:
        raise ValueError(f"{config.task} manifest has duplicate image records")
    if pixel_duplicates:
        raise ValueError(
            f"{config.task} manifests contain decoded-pixel duplicates across splits/external-test: "
            f"{pixel_duplicates[:5]}"
        )
    if leakage:
        raise ValueError(f"{config.task} source groups cross splits: {leakage[:5]}")
    return {
        "task": expected_task,
        "dataset": config.task,
        "records": {name: len(rows) for name, rows in splits.items()},
        "class_counts": {
            name: {label: sum(row.label == label for row in rows) for label in (0, 1)}
            for name, rows in splits.items()
        },
        "group_counts": {
            name: len({row.group_id for row in rows if row.group_id})
            for name, rows in splits.items()
        },
        "duplicate_records": 0,
        "pixel_duplicate_records": 0,
        "source_group_leakage": [],
        "image_files_validated": len(all_rows),
        "rows": splits,
    }


class RGBManifestDataset(Dataset[tuple[torch.Tensor, int, str, str]]):
    """RGB dataset with optional resolution augmentation."""

    def __init__(
        self,
        rows: list[ManifestRow],
        manifest_dir: Path,
        *,
        training: bool = False,
        augment_degradation: bool = False,
        resolution_strategy: ResolutionStrategy | None = None,
        model_input_size: tuple[int, int] = (224, 224),
        input_contract: InputContract | None = None,
    ):
        self.rows = rows
        self.manifest_dir = manifest_dir
        self.training = training
        self.augment_degradation = augment_degradation
        self.resolution_strategy = resolution_strategy
        self.input_contract = input_contract
        self.model_input_size = (
            input_contract.model_input_size if input_contract else model_input_size
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str, str]:
        row = self.rows[index]
        path = _resolve_path(row.path, self.manifest_dir)
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")

            # Apply degradation augmentation first
            image = apply_training_degradation(image, self.augment_degradation and self.training)

            # Apply resolution augmentation if configured
            if self.training and self.resolution_strategy is not None:
                image = apply_resolution_augmentation(image, self.resolution_strategy, training=True)
            else:
                image = image.resize(
                    (self.model_input_size[1], self.model_input_size[0]),
                    Image.Resampling.BILINEAR,
                )
                if self.training and random.random() < 0.5:
                    image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

            tensor = preprocess_rgb(
                image,
                contract=self.input_contract,
                target_size=self.model_input_size,
            )
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise RuntimeError(f"Unable to load training image {path}: {exc}") from exc
        return tensor, row.label, row.path, row.group_id


def build_model(
    model_type: str = "resnet18",
    *,
    pretrained: bool = True,
    width_multiplier: float | None = 1.0,
    **removed_options: Any,
) -> nn.Module:
    """Build the supported fixed-input RGB classifier."""
    if "use_adaptive_pool" in removed_options:
        raise ValueError(
            "use_adaptive_pool was removed; RGB inference uses fixed-size inputs."
        )
    if removed_options:
        names = ", ".join(sorted(removed_options))
        raise TypeError(f"Unexpected build_model option(s): {names}")
    if model_type not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported model_type {model_type!r}; supported architectures: "
            f"{', '.join(SUPPORTED_ARCHITECTURES)}"
        )
    if isinstance(width_multiplier, bool) or (
        width_multiplier is not None and width_multiplier != 1
    ):
        raise ValueError("width_multiplier must be 1 or None for the supported ResNet-18.")

    loaded = False
    if pretrained:
        try:
            weights = ResNet18_Weights.DEFAULT
            model = resnet18(weights=weights)
            loaded = True
        except (OSError, RuntimeError):
            model = resnet18(weights=None)
    else:
        model = resnet18(weights=None)

    model._pretrained_weights_loaded = loaded
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def _metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model.eval()
    total = correct = 0
    loss_sum = 0.0
    labels_all: list[int] = []
    scores_all: list[float] = []
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                images, labels, _, _ = batch
                logits = model(images.to(device))
            else:
                rgb, fft, labels, _, _ = batch
                logits = model(rgb.to(device), fft.to(device))
            labels = labels.to(device)
            loss_sum += float(criterion(logits, labels).item()) * len(labels)
            predictions = logits.argmax(dim=1)
            correct += int((predictions == labels).sum().item())
            labels_all.extend(labels.cpu().tolist())
            scores_all.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            total += len(labels)
    binary_predictions = [int(value >= 0.5) for value in scores_all]
    roc_auc = roc_auc_score(labels_all, scores_all) if len(set(labels_all)) == 2 else None
    return {
        "loss": loss_sum / total,
        "accuracy": accuracy_score(labels_all, binary_predictions),
        "precision": precision_score(labels_all, binary_predictions, zero_division=0),
        "recall": recall_score(labels_all, binary_predictions, zero_division=0),
        "f1": f1_score(labels_all, binary_predictions, zero_division=0),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(labels_all, binary_predictions, labels=[0, 1]).tolist(),
    }


def train(config: TrainingConfig) -> dict[str, Any]:
    config = load_manifest_provenance(config)
    seed_everything(config.seed)
    input_contract = InputContract.for_training(
        config.manifest_dir,
        source_resolution=config.source_resolution,
        model_input_size=config.model_input_size,
        task=config.detection_task or DATASET_TO_TASK[config.task],
    )
    validation = validate_task_manifests(config)
    rows = validation.pop("rows")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build the supported fixed-input RGB model.
    model = build_model(
        config.model_type,
        pretrained=config.pretrained,
        width_multiplier=config.width_multiplier,
    ).to(device)

    # Create resolution strategy if augmentation is enabled
    resolution_strategy = None
    if config.resolution_augmentation:
        resolution_strategy = ResolutionStrategy(
            min_size=config.min_resolution,
            max_size=config.max_resolution,
            output_size=(
                input_contract.model_input_size[1],
                input_contract.model_input_size[0],
            ),
        )

    # Create datasets with optional resolution augmentation
    train_dataset = RGBManifestDataset(
        rows["train"],
        config.manifest_dir,
        training=True,
        augment_degradation=config.augment_degradation,
        resolution_strategy=resolution_strategy,
        input_contract=input_contract,
    )
    val_dataset = RGBManifestDataset(
        rows["val"], config.manifest_dir, input_contract=input_contract
    )
    test_dataset = RGBManifestDataset(
        rows["test"], config.manifest_dir, input_contract=input_contract
    )

    train_loader = make_loader(train_dataset, config, shuffle=True)
    val_loader = make_loader(val_dataset, config, shuffle=False)
    test_loader = make_loader(test_dataset, config, shuffle=False)

    external_loader = None
    if config.task == "cifake":
        external_rows = read_manifest(
            config.manifest_dir / "external-test.csv",
            "external-test",
            max_records=config.max_records,
        )
        external_dataset = RGBManifestDataset(
            external_rows, config.manifest_dir, input_contract=input_contract
        )
        external_loader = make_loader(external_dataset, config, shuffle=False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    criterion, scheduler, scaler, amp_enabled, class_weights = build_training_controls(
        config,
        rows["train"],
        optimizer,
        device,
    )
    config.output_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    epochs_without_improvement = 0
    history: list[dict[str, float | int]] = []
    best_path = config.output_dir / f"{config.task}-rgb-resnet18-best.pt"
    for epoch in range(1, config.epochs + 1):
        model.train()
        total_loss = 0.0
        for images, labels, _, _ in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp_enabled):
                logits = model(images.to(device))
                loss = criterion(logits, labels.to(device))
            optimizer_step(
                loss,
                model,
                optimizer,
                scaler,
                config.grad_clip_norm,
            )
            total_loss += float(loss.item()) * len(labels)
        val_metrics = _metrics(model, val_loader, device)
        if scheduler is not None:
            scheduler.step()
        item = {"epoch": epoch, "train_loss": total_loss / len(train_loader.dataset), **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(item)
        if val_metrics["accuracy"] > best_accuracy:
            best_accuracy = val_metrics["accuracy"]
            epochs_without_improvement = 0
            save_checkpoint(
                best_path,
                model,
                {
                    "config": json_safe_config(
                        config,
                        source_resolution=list(input_contract.source_resolution),
                        model_input_size=list(input_contract.model_input_size),
                        training_controls={
                            "class_weights": class_weights,
                            "amp_enabled": amp_enabled,
                            "scheduler": "cosine_annealing" if scheduler else None,
                            "grad_clip_norm": config.grad_clip_norm,
                            "early_stopping_patience": config.early_stopping_patience,
                        },
                    ),
                    "epoch": epoch,
                    "val_metrics": json_safe_value(val_metrics),
                },
            )
        else:
            epochs_without_improvement += 1
        if (
            config.early_stopping_patience is not None
            and epochs_without_improvement >= config.early_stopping_patience
        ):
            break
    checkpoint = load_checkpoint(best_path)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = _metrics(model, test_loader, device)
    (config.output_dir / f"{config.task}-rgb-resnet18-history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (config.output_dir / f"{config.task}-rgb-resnet18-config.json").write_text(
        json.dumps(
            {
                **json_safe_config(
                    config,
                    source_resolution=list(input_contract.source_resolution),
                    model_input_size=list(input_contract.model_input_size),
                    training_controls={
                        "class_weights": class_weights,
                        "amp_enabled": amp_enabled,
                        "scheduler": "cosine_annealing" if scheduler else None,
                        "grad_clip_norm": config.grad_clip_norm,
                        "early_stopping_patience": config.early_stopping_patience,
                    },
                ),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    report = {
        **validation, "device": str(device), "pretrained_weights_requested": config.pretrained,
        "pretrained_weights_loaded": bool(getattr(model, "_pretrained_weights_loaded", False)),
        "pretrained_weights_source": str(ResNet18_Weights.DEFAULT) if config.pretrained else None,
        "best_checkpoint": str(best_path), "best_epoch": checkpoint["epoch"],
        "best_validation_metrics": checkpoint["val_metrics"], "test_metrics": test_metrics,
        "external_test_metrics": _metrics(model, external_loader, device) if external_loader else None,
        "training_controls": {
            "class_weights": class_weights,
            "amp_requested": config.amp,
            "amp_enabled": amp_enabled,
            "cosine_annealing": config.cosine_annealing,
            "grad_clip_norm": config.grad_clip_norm,
            "early_stopping_patience": config.early_stopping_patience,
            "class_imbalance": config.class_imbalance,
        },
    }
    (config.output_dir / f"{config.task}-rgb-resnet18-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=(*SUPPORTED_DETECTION_TASKS, *DATASET_TO_TASK),
        required=True,
        help="Detection task; legacy dataset names remain accepted as aliases",
    )
    parser.add_argument(
        "--dataset",
        choices=tuple(DATASET_TO_TASK),
        help="Source dataset; required for face_manipulation",
    )
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("experiments/rgb-baseline"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--cosine-annealing", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--grad-clip-norm", type=float)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--class-imbalance", action="store_true")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--source-frame-manifest", type=Path)
    parser.add_argument("--augment-degradation", action="store_true")
    parser.add_argument("--model-type", choices=SUPPORTED_ARCHITECTURES, default="resnet18", help="Model architecture")
    parser.add_argument("--width-multiplier", type=float, default=1.0, help="Must be 1 for the supported ResNet-18")
    parser.add_argument("--resolution-augmentation", action="store_true", help="Enable resolution augmentation during training")
    parser.add_argument("--min-resolution", type=int, default=128, help="Minimum training resolution")
    parser.add_argument("--max-resolution", type=int, default=320, help="Maximum training resolution")
    parser.add_argument("--source-resolution", help="Dataset source dimensions, e.g. 32x32")
    parser.add_argument("--model-input-size", type=int, default=224)
    args = parser.parse_args()
    try:
        dataset, detection_task = resolve_training_task(args.task, args.dataset)
        config = TrainingConfig(
            task=dataset,
            detection_task=detection_task,
            manifest_dir=args.manifest_dir,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            cosine_annealing=args.cosine_annealing,
            amp=args.amp,
            grad_clip_norm=args.grad_clip_norm,
            early_stopping_patience=args.early_stopping_patience,
            class_imbalance=args.class_imbalance,
            num_workers=args.num_workers,
            seed=args.seed,
            max_records=args.max_records,
            pretrained=not args.no_pretrained,
            source_frame_manifest=args.source_frame_manifest,
            augment_degradation=args.augment_degradation,
            model_type=args.model_type,
            width_multiplier=args.width_multiplier,
            resolution_augmentation=args.resolution_augmentation,
            min_resolution=args.min_resolution,
            max_resolution=args.max_resolution,
            source_resolution=args.source_resolution,
            model_input_size=args.model_input_size,
        )
        if args.preflight_only:
            print(json.dumps({key: value for key, value in validate_task_manifests(config).items() if key != "rows"}, indent=2))
            return 0
        print(json.dumps(train(config), indent=2))
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"RGB baseline failed: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
