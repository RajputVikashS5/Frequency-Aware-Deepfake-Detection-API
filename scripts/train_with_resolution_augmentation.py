#!/usr/bin/env python3
"""Run RGB, FFT, and fusion training stages with optional RGB resolution augmentation."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

TASK_BY_DATASET = {
    "cifake": "ai_generated_vs_real",
    "faceforensicspp": "face_manipulation",
    "forgerynet": "face_manipulation",
}
DETECTION_TASKS = ("ai_generated_vs_real", "face_manipulation")


def repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_task_and_dataset(task: str, dataset: str | None) -> tuple[str, str]:
    if task in TASK_BY_DATASET:
        dataset = dataset or task
        detection_task = TASK_BY_DATASET[task]
    elif task in DETECTION_TASKS:
        detection_task = task
        if dataset is None and task == "ai_generated_vs_real":
            dataset = "cifake"
        if dataset is None:
            raise ValueError(
                "--dataset is required with --task face_manipulation"
            )
    else:
        raise ValueError(f"Unsupported task {task!r}")
    if dataset not in TASK_BY_DATASET:
        raise ValueError(f"Unsupported dataset {dataset!r}")
    if TASK_BY_DATASET[dataset] != detection_task:
        raise ValueError(
            f"Dataset {dataset!r} is incompatible with task {detection_task!r}"
        )
    return detection_task, dataset


def _width_multiplier(value: str) -> float:
    try:
        multiplier = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("width_multiplier must be 1") from exc
    if multiplier != 1.0:
        raise argparse.ArgumentTypeError("width_multiplier must be 1 for the supported ResNet-18")
    return multiplier


def _run_stage(stage: str, command: list[str], *, dry_run: bool) -> int:
    root = repository_root()
    print(f"Stage: {stage}")
    print(f"  cwd: {root}")
    print(f"  command: {subprocess.list2cmdline(command)}")
    if dry_run:
        return 0
    return subprocess.run(command, check=False, cwd=root).returncode


def train_rgb_baseline(
    task: str,
    manifest_dir: Path,
    output_dir: Path,
    *,
    dataset: str | None = None,
    epochs: int = 10,
    batch_size: int = 16,
    resolution_augmentation: bool = False,
    min_resolution: int = 128,
    max_resolution: int = 320,
    model_type: str = "resnet18",
    width_multiplier: float | None = 1.0,
    dry_run: bool = False,
) -> int:
    """Run the RGB training stage and return its process exit code."""

    if model_type != "resnet18":
        raise ValueError("model_type must be 'resnet18'; no other RGB architecture is supported")
    if isinstance(width_multiplier, bool) or (
        width_multiplier is not None and width_multiplier != 1.0
    ):
        raise ValueError("width_multiplier must be 1 or None for the supported ResNet-18")
    task, dataset = _resolve_task_and_dataset(task, dataset)

    command = [
        sys.executable,
        "-m",
        "backend.training.rgb_baseline",
        "--task",
        task,
        "--dataset",
        dataset,
        "--manifest-dir",
        str(manifest_dir),
        "--output-dir",
        str(output_dir),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
        "--model-type",
        model_type,
    ]
    if width_multiplier is not None:
        command.extend(["--width-multiplier", str(width_multiplier)])
    if resolution_augmentation:
        command.append("--resolution-augmentation")
    if min_resolution:
        command.extend(["--min-resolution", str(min_resolution)])
    if max_resolution:
        command.extend(["--max-resolution", str(max_resolution)])

    return _run_stage("RGB", command, dry_run=dry_run)


def train_fft_baseline(
    task: str,
    manifest_dir: Path,
    output_dir: Path,
    *,
    dataset: str | None = None,
    epochs: int = 5,
    batch_size: int = 32,
    dry_run: bool = False,
) -> int:
    """Run the FFT training stage and return its process exit code."""

    task, dataset = _resolve_task_and_dataset(task, dataset)
    command = [
        sys.executable,
        "-m",
        "backend.training.fft_baseline",
        "--task",
        task,
        "--dataset",
        dataset,
        "--manifest-dir",
        str(manifest_dir),
        "--output-dir",
        str(output_dir),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
    ]
    return _run_stage("FFT", command, dry_run=dry_run)


def train_fusion_baseline(
    task: str,
    manifest_dir: Path,
    output_dir: Path,
    *,
    dataset: str | None = None,
    epochs: int = 5,
    batch_size: int = 32,
    dry_run: bool = False,
) -> int:
    """Run the fusion training stage and return its process exit code."""

    task, dataset = _resolve_task_and_dataset(task, dataset)
    command = [
        sys.executable,
        "-m",
        "backend.training.fusion_baseline",
        "--task",
        task,
        "--dataset",
        dataset,
        "--manifest-dir",
        str(manifest_dir),
        "--output-dir",
        str(output_dir),
        "--epochs",
        str(epochs),
        "--batch-size",
        str(batch_size),
    ]
    return _run_stage("Fusion", command, dry_run=dry_run)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run RGB, FFT, and fusion training stages."
    )
    parser.add_argument(
        "--task",
        choices=(*DETECTION_TASKS, *TASK_BY_DATASET),
        required=True,
    )
    parser.add_argument("--dataset", choices=tuple(TASK_BY_DATASET))
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--model-type", choices=("resnet18",), default="resnet18")
    parser.add_argument("--width-multiplier", type=_width_multiplier, default=1.0)
    parser.add_argument(
        "--resolution-augmentation",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--min-resolution", type=int, default=128)
    parser.add_argument("--max-resolution", type=int, default=320)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print all stage commands and working directories without running them",
    )
    args = parser.parse_args(argv)
    try:
        task, dataset = _resolve_task_and_dataset(args.task, args.dataset)
    except ValueError as exc:
        parser.error(str(exc))

    variant = "augmented" if args.resolution_augmentation else "standard"
    outputs = {
        "rgb": repository_root()
        / "experiments"
        / f"rgb-baseline-{args.model_type}"
        / variant,
        "fft": repository_root() / "experiments" / "fft-baseline" / variant,
        "fusion": repository_root() / "experiments" / "fusion-baseline" / variant,
    }
    if args.output_dir:
        outputs = {
            "rgb": args.output_dir / "rgb",
            "fft": args.output_dir / "fft",
            "fusion": args.output_dir / "fusion",
        }

    stages = (
        lambda: train_rgb_baseline(
            task,
            args.manifest_dir,
            outputs["rgb"],
            dataset=dataset,
            epochs=args.epochs,
            batch_size=args.batch_size,
            resolution_augmentation=args.resolution_augmentation,
            min_resolution=args.min_resolution,
            max_resolution=args.max_resolution,
            model_type=args.model_type,
            width_multiplier=args.width_multiplier,
            dry_run=args.dry_run,
        ),
        lambda: train_fft_baseline(
            task,
            args.manifest_dir,
            outputs["fft"],
            dataset=dataset,
            epochs=max(3, args.epochs // 2),
            batch_size=min(64, args.batch_size * 2),
            dry_run=args.dry_run,
        ),
        lambda: train_fusion_baseline(
            task,
            args.manifest_dir,
            outputs["fusion"],
            dataset=dataset,
            epochs=max(3, args.epochs // 2),
            batch_size=min(64, args.batch_size * 2),
            dry_run=args.dry_run,
        ),
    )
    for run_stage in stages:
        return_code = run_stage()
        if return_code:
            return return_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
