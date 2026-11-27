#!/usr/bin/env python3
"""Compare fixed RGB input sizes using training and validation manifests only."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import random
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image, UnidentifiedImageError
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.input_contract import InputContract
from backend.app.preprocessing import preprocess_rgb
from backend.app.resolution_augmentation import (
    AugmentationConfig,
    apply_class_independent_augmentation,
)
from backend.training.checkpoint_io import load_checkpoint, save_checkpoint
from backend.training.metrics import (
    bootstrap_confidence_intervals,
    compute_metrics,
    select_threshold,
)
from backend.training.manifest_schema import TASKS
from backend.training.rgb_baseline import (
    ManifestRow,
    _resolve_path,
    build_model,
    read_manifest_rows,
    seed_everything,
)
from scripts.validate_manifest import validate_manifest_rows


class ComparisonDataset(Dataset[tuple[torch.Tensor, int]]):
    def __init__(
        self,
        rows: list[ManifestRow],
        manifest_path: Path,
        contract: InputContract,
        *,
        training: bool,
        augmentation: AugmentationConfig,
    ) -> None:
        self.rows = rows
        self.manifest_path = manifest_path
        self.contract = contract
        self.training = training
        self.augmentation = augmentation

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        path = _resolve_path(row.path, self.manifest_path.parent)
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
            if self.training:
                image = apply_class_independent_augmentation(
                    image, self.augmentation
                )
            tensor = preprocess_rgb(
                image,
                contract=self.contract,
                crop_mode="random" if self.training else None,
            )
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise RuntimeError(f"Unable to load training image {path}: {exc}") from exc
        return tensor, row.label


def _read_manifest_once(
    path: Path,
    role: str,
    *,
    expected_task: str | None = None,
) -> tuple[list[ManifestRow], list[dict[str, str]], list[str]]:
    if not path.is_file():
        raise FileNotFoundError(f"{role} manifest does not exist: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        raw_rows = list(reader)
    violations = validate_manifest_rows(
        path, fieldnames, raw_rows, expected_roles=(role,)
    )
    if violations:
        raise ValueError(
            f"{role} manifest failed validation:\n" + "\n".join(violations)
        )
    rows = read_manifest_rows(
        raw_rows, path, role, expected_task=expected_task
    )
    return rows, raw_rows, fieldnames


def _source_resolution(
    rows: list[ManifestRow],
    manifest_path: Path,
) -> tuple[list[int], dict[str, int]]:
    heights: list[int] = []
    widths: list[int] = []
    for row in rows:
        path = _resolve_path(row.path, manifest_path.parent)
        try:
            with Image.open(path) as image:
                width, height = image.size
        except (OSError, UnidentifiedImageError) as exc:
            raise ValueError(f"Unable to read training image dimensions {path}: {exc}") from exc
        widths.append(width)
        heights.append(height)
    short_sides = [min(width, height) for width, height in zip(widths, heights)]
    source_resolution = [
        int(round(statistics.median(heights))),
        int(round(statistics.median(widths))),
    ]
    stats = {
        "min_short_side": min(short_sides),
        "median_short_side": int(round(statistics.median(short_sides))),
        "max_short_side": max(short_sides),
    }
    return source_resolution, stats


def _new_run_directory(output_root: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = output_root / f"run_{timestamp}"
    suffix = 1
    while candidate.exists():
        candidate = output_root / f"run_{timestamp}_{suffix}"
        suffix += 1
    return candidate


def _memory_bytes(device: torch.device) -> tuple[int, str]:
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated(device)), "gpu"
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        process = ctypes.windll.kernel32.GetCurrentProcess()
        if not ctypes.windll.psapi.GetProcessMemoryInfo(
            process, ctypes.byref(counters), counters.cb
        ):
            raise OSError("Unable to read peak process memory")
        return int(counters.PeakWorkingSetSize), "process"
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024), "process"


def _score_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[int], list[float], float]:
    model.eval()
    labels: list[int] = []
    scores: list[float] = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    with torch.inference_mode():
        for images, batch_labels in loader:
            logits = model(images.to(device))
            scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            labels.extend(batch_labels.tolist())
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    latency = elapsed / len(labels) if labels else 0.0
    return labels, scores, latency


def _contract_metadata(
    *,
    task: str,
    source_resolution: list[int],
    source_resolution_stats: dict[str, int],
    size: int,
) -> dict[str, Any]:
    return {
        "task": task,
        "source_resolution": source_resolution,
        "source_resolution_stats": source_resolution_stats,
        "model_input_size": [size, size],
        "aspect_ratio_policy": "shorter_side_center_crop",
        "score_type": "P(label_name == 'fake')",
    }


def _run_one(
    *,
    size: int,
    seed: int,
    config: dict[str, Any],
    train_rows: list[ManifestRow],
    val_rows: list[ManifestRow],
    train_manifest: Path,
    val_manifest: Path,
    contract: InputContract,
    source_resolution_stats: dict[str, int],
    augmentation: AugmentationConfig,
    run_directory: Path,
) -> dict[str, Any]:
    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_sizes = {int(key): int(value) for key, value in config["batch_sizes"].items()}
    batch_size = batch_sizes[size]
    train_dataset = ComparisonDataset(
        train_rows, train_manifest, contract, training=True, augmentation=augmentation
    )
    val_dataset = ComparisonDataset(
        val_rows, val_manifest, contract, training=False, augmentation=augmentation
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(config.get("num_workers", 0)),
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(config.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    model = build_model(
        str(config["architecture"]),
        pretrained=bool(config["pretrained"]),
    ).to(device)
    if config["pretrained"] and not getattr(model, "_pretrained_weights_loaded", False):
        raise RuntimeError("Pretrained ResNet-18 weights were requested but not loaded")
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    criterion = nn.CrossEntropyLoss()
    checkpoint_path = run_directory / "checkpoints" / f"size_{size}_seed_{seed}.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    best_balanced_accuracy = -1.0
    best_epoch = 0
    epochs_without_improvement = 0
    epoch_seconds: list[float] = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, int(config["epochs"]) + 1):
        started = time.perf_counter()
        model.train()
        for images, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(images.to(device))
            loss = criterion(logits, labels.to(device))
            loss.backward()
            optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_seconds.append(time.perf_counter() - started)
        val_labels, val_scores, _ = _score_model(model, val_loader, device)
        current_balanced_accuracy = compute_metrics(
            val_labels, val_scores, 0.5
        )["balanced_accuracy"]
        if current_balanced_accuracy is None:
            raise ValueError("Validation manifest must contain both labels")
        if current_balanced_accuracy > best_balanced_accuracy:
            best_balanced_accuracy = current_balanced_accuracy
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                checkpoint_path,
                model,
                {
                    **_contract_metadata(
                        task=contract.task,
                        source_resolution=list(contract.source_resolution),
                        source_resolution_stats=source_resolution_stats,
                        size=size,
                    ),
                    "architecture": config["architecture"],
                    "pretrained": bool(config["pretrained"]),
                    "seed": seed,
                    "epoch": epoch,
                    "validation_balanced_accuracy_at_0_5": current_balanced_accuracy,
                },
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= int(config["early_stopping_patience"]):
                break

    checkpoint = load_checkpoint(checkpoint_path)
    model.load_state_dict(checkpoint["model_state"])
    val_labels, val_scores, latency = _score_model(model, val_loader, device)
    threshold = select_threshold(
        val_labels, val_scores, rule=str(config["threshold_rule"])
    )
    validation_metrics = compute_metrics(val_labels, val_scores, threshold)
    confidence_intervals = bootstrap_confidence_intervals(
        val_labels, val_scores, threshold, resamples=1000, seed=seed
    )
    checkpoint_meta = {
        **checkpoint["meta"],
        "threshold": threshold,
        "threshold_rule": config["threshold_rule"],
        "validation_metrics": validation_metrics,
        "validation_confidence_intervals": confidence_intervals,
    }
    save_checkpoint(checkpoint_path, model, checkpoint_meta)
    peak_memory, memory_device = _memory_bytes(device)
    return {
        "size": size,
        "seed": seed,
        "best_epoch": best_epoch,
        "validation_metrics": validation_metrics,
        "validation_confidence_intervals": confidence_intervals,
        "seconds_per_epoch": statistics.mean(epoch_seconds),
        "epoch_seconds": epoch_seconds,
        "peak_memory_bytes": peak_memory,
        "peak_memory_device": memory_device,
        "inference_latency_seconds_per_image": latency,
        "checkpoint_path": str(checkpoint_path),
        "threshold": threshold,
    }


def _choose_size(results: list[dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        grouped[int(result["size"])].append(result)
    summaries = {
        size: {
            "mean_validation_balanced_accuracy": statistics.mean(
                item["validation_metrics"]["balanced_accuracy"] for item in items
            ),
            "mean_latency": statistics.mean(
                item["inference_latency_seconds_per_image"] for item in items
            ),
            "mean_peak_memory_bytes": statistics.mean(
                item["peak_memory_bytes"] for item in items
            ),
        }
        for size, items in grouped.items()
    }
    chosen_size = max(
        summaries,
        key=lambda size: (
            summaries[size]["mean_validation_balanced_accuracy"],
            -summaries[size]["mean_latency"],
            -summaries[size]["mean_peak_memory_bytes"],
            -size,
        ),
    )
    chosen_run = max(
        grouped[chosen_size],
        key=lambda item: (
            item["validation_metrics"]["balanced_accuracy"],
            -item["inference_latency_seconds_per_image"],
            -item["peak_memory_bytes"],
        ),
    )
    return chosen_size, {
        "size_summaries": summaries,
        "chosen_seed": chosen_run["seed"],
        "chosen_checkpoint": chosen_run["checkpoint_path"],
    }


def _write_results(path: Path, results: list[dict[str, Any]]) -> None:
    fields = (
        "size",
        "seed",
        "best_epoch",
        "validation_metrics",
        "validation_confidence_intervals",
        "seconds_per_epoch",
        "epoch_seconds",
        "peak_memory_bytes",
        "peak_memory_device",
        "inference_latency_seconds_per_image",
        "checkpoint_path",
        "threshold",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    **result,
                    "validation_metrics": json.dumps(result["validation_metrics"]),
                    "validation_confidence_intervals": json.dumps(
                        result["validation_confidence_intervals"]
                    ),
                    "epoch_seconds": json.dumps(result["epoch_seconds"]),
                }
            )


def _resolve_task(config: dict[str, Any], requested_task: str | None) -> str:
    config_task = config.get("task")
    if requested_task is not None and config_task and requested_task != config_task:
        raise ValueError(
            f"Requested task {requested_task!r} does not match config task "
            f"{config_task!r}"
        )
    task = requested_task or config_task
    if task not in TASKS:
        raise ValueError(
            f"Comparison task must be one of {sorted(TASKS)}; got {task!r}"
        )
    return str(task)


def run_comparison(
    config_path: Path,
    requested_task: str | None = None,
) -> Path:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid experiment config: {config_path}")
    task = _resolve_task(config, requested_task)
    paths = {
        role: (REPO_ROOT / Path(value)).resolve()
        for role, value in config["manifest_paths"].items()
    }
    manifest_root = (REPO_ROOT / "manifests_v2").resolve()
    if any(manifest_root not in path.parents for path in paths.values()):
        raise ValueError("All comparison manifests must be under manifests_v2/")
    for required_role in ("train", "val", "test"):
        if required_role not in paths:
            raise ValueError(f"manifest_paths is missing {required_role!r}")

    train_rows, train_raw, train_fields = _read_manifest_once(
        paths["train"], "train", expected_task=task
    )
    val_rows, val_raw, _ = _read_manifest_once(
        paths["val"], "val", expected_task=task
    )
    train_val_violations = validate_manifest_rows(
        paths["train"],
        train_fields,
        train_raw + val_raw,
        expected_roles=("train", "val"),
    )
    if train_val_violations:
        raise ValueError(
            "Train/validation manifests failed combined validation:\n"
            + "\n".join(train_val_violations)
        )
    if {row.label for row in train_rows} != {0, 1}:
        raise ValueError("Training manifest must contain both labels")
    if {row.label for row in val_rows} != {0, 1}:
        raise ValueError("Validation manifest must contain both labels")
    source_resolution, source_resolution_stats = _source_resolution(
        train_rows, paths["train"]
    )
    augmentation = AugmentationConfig.from_mapping(config["augmentation"])
    output_root = (REPO_ROOT / Path(config["output_root"])).resolve()
    run_directory = _new_run_directory(output_root)
    results: list[dict[str, Any]] = []

    for size in config["sizes"]:
        size = int(size)
        if size not in {int(key) for key in config["batch_sizes"]}:
            raise ValueError(f"Missing batch size for model input size {size}")
        contract = InputContract(
            tuple(source_resolution),
            (size, size),
            task,
            aspect_ratio_policy="shorter_side_center_crop",
        )
        for seed in config["seeds"]:
            results.append(
                _run_one(
                    size=size,
                    seed=int(seed),
                    config=config,
                    train_rows=train_rows,
                    val_rows=val_rows,
                    train_manifest=paths["train"],
                    val_manifest=paths["val"],
                    contract=contract,
                    source_resolution_stats=source_resolution_stats,
                    augmentation=augmentation,
                    run_directory=run_directory,
                )
            )

    chosen_size, selection = _choose_size(results)
    run_directory.mkdir(parents=True, exist_ok=True)
    results_path = run_directory / "results.csv"
    _write_results(results_path, results)
    selection["chosen_size"] = chosen_size
    selection["selection_basis"] = (
        "Mean validation balanced accuracy; ties are broken by measured validation "
        "inference latency, peak memory, then smaller input size."
    )
    (run_directory / "selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    test_rows, test_raw, _ = _read_manifest_once(
        paths["test"], "test", expected_task=task
    )
    all_split_violations = validate_manifest_rows(
        paths["train"],
        train_fields,
        train_raw + val_raw + test_raw,
        expected_roles=("train", "val", "test"),
    )
    if all_split_violations:
        raise ValueError(
            "Train/validation/test manifests failed combined validation:\n"
            + "\n".join(all_split_violations)
        )
    if {row.label for row in test_rows} != {0, 1}:
        raise ValueError("Test manifest must contain both labels")
    chosen_run = next(
        item
        for item in results
        if item["size"] == chosen_size and item["seed"] == selection["chosen_seed"]
    )
    checkpoint = load_checkpoint(Path(chosen_run["checkpoint_path"]))
    chosen_contract = InputContract.from_meta(checkpoint["meta"])
    model = build_model(str(config["architecture"]), pretrained=False).to(
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    device = next(model.parameters()).device
    model.load_state_dict(checkpoint["model_state"])
    test_dataset = ComparisonDataset(
        test_rows,
        paths["test"],
        chosen_contract,
        training=False,
        augmentation=augmentation,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(config["batch_sizes"][chosen_size]),
        shuffle=False,
        num_workers=int(config.get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )
    test_labels, test_scores, test_latency = _score_model(model, test_loader, device)
    test_threshold = float(checkpoint["meta"]["threshold"])
    test_result = {
        "chosen_size": chosen_size,
        "chosen_seed": selection["chosen_seed"],
        "threshold_from_validation": test_threshold,
        "metrics": compute_metrics(test_labels, test_scores, test_threshold),
        "inference_latency_seconds_per_image": test_latency,
    }
    (run_directory / "chosen_size_test_result.json").write_text(
        json.dumps(test_result, indent=2), encoding="utf-8"
    )
    return results_path


def print_plan(config_path: Path, requested_task: str | None = None) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    task = _resolve_task(config, requested_task)
    print(f"Config: {config_path.resolve()}")
    print(f"Task: {task}")
    print(f"Architecture: {config['architecture']} (pretrained={config['pretrained']})")
    print(f"Aspect-ratio policy: {config['aspect_ratio_policy']}")
    print(f"Batch memory note: {config['batch_size_memory_note']}")
    for role, value in config["manifest_paths"].items():
        resolved = (REPO_ROOT / Path(value)).resolve()
        suffix = "; content deferred until final selection" if role == "test" else ""
        print(f"{role} manifest: {resolved}{suffix}")
    print(f"Output root: {(REPO_ROOT / Path(config['output_root'])).resolve()}")
    print("Planned runs (no model construction, manifest reads, or training):")
    for size in config["sizes"]:
        for seed in config["seeds"]:
            print(
                f"  size={int(size)} seed={int(seed)} "
                f"batch_size={int(config['batch_sizes'][int(size)])}"
            )
    print("After validation-only selection, the chosen run's internal test split is evaluated once.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "experiments_config" / "size_comparison.yaml",
    )
    parser.add_argument("--task", choices=sorted(TASKS))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print_plan(args.config, args.task)
        return 0
    results_path = run_comparison(args.config.resolve(), args.task)
    print(f"Validation results: {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
