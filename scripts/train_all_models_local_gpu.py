#!/usr/init/env python3
"""
SpectraGuard Local GPU Training Orchestrator (Updated with Verified Staging Paths)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class ExperimentConfig:
    task_name: str
    task_identifier: str
    dataset: str
    model_type: str
    architecture: str
    manifest_dir: Path
    source_frame_manifest: Path | None
    output_dir: Path
    epochs: int = 10
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    cosine_annealing: bool = True
    amp: bool = True
    grad_clip_norm: float | None = 1.0
    early_stopping_patience: int | None = 3
    class_imbalance: bool = False
    augment_degradation: bool = False
    seed: int = 42
    num_workers: int = 0


@dataclass
class ExperimentTracker:
    experiment_id: str
    config: ExperimentConfig
    status: str = "pending"
    started_at: str | None = None
    completed_at: str | None = None
    duration_seconds: float | None = None
    best_checkpoint: str | None = None
    test_metrics: dict[str, Any] = field(default_factory=dict)
    error_message: str | None = None


class TrainingOrchestrator:
    EXPERIMENTS: dict[str, ExperimentConfig] = {
        "A1": ExperimentConfig(
            task_name="face_manipulation",
            task_identifier="face_manipulation",
            dataset="deepfake_2026",
            model_type="rgb",
            architecture="ResNet-18",
            manifest_dir=Path("external_datasets/_staging/kaggle/deepfake_2026/v1/manifests"),
            source_frame_manifest=None,
            output_dir=Path("experiments/kaggle-2026/deepfake-2026/rgb"),
            epochs=10,
            batch_size=32,
            learning_rate=1e-4,
        ),
        "A2": ExperimentConfig(
            task_name="face_manipulation",
            task_identifier="face_manipulation",
            dataset="deepfake_2026",
            model_type="fft",
            architecture="ResNet-18",
            manifest_dir=Path("external_datasets/_staging/kaggle/deepfake_2026/v1/manifests"),
            source_frame_manifest=None,
            output_dir=Path("experiments/kaggle-2026/deepfake-2026/fft"),
            epochs=10,
            batch_size=32,
            learning_rate=1e-4,
        ),
        "A3": ExperimentConfig(
            task_name="face_manipulation",
            task_identifier="face_manipulation",
            dataset="deepfake_2026",
            model_type="fusion",
            architecture="Two-branch ResNet-18",
            manifest_dir=Path("external_datasets/_staging/kaggle/deepfake_2026/v1/manifests"),
            source_frame_manifest=None,
            output_dir=Path("experiments/kaggle-2026/deepfake-2026/fusion"),
            epochs=10,
            batch_size=16,
            learning_rate=1e-4,
        ),
        "B1": ExperimentConfig(
            task_name="ai_generated_vs_real",
            task_identifier="ai_generated_vs_real",
            dataset="ai_vs_human",
            model_type="rgb",
            architecture="ResNet-18",
            manifest_dir=Path("experiments/kaggle-2026/ai-generated-kaggle/_full/manifest"),
            source_frame_manifest=None,
            output_dir=Path("experiments/kaggle-2026/ai-generated-kaggle/rgb-full"),
            epochs=5,
            batch_size=16,
            learning_rate=1e-4,
        ),
        "B2": ExperimentConfig(
            task_name="ai_generated_vs_real",
            task_identifier="ai_generated_vs_real",
            dataset="ai_vs_human",
            model_type="fft",
            architecture="ResNet-18",
            manifest_dir=Path("experiments/kaggle-2026/ai-generated-kaggle/_full/manifest"),
            source_frame_manifest=None,
            output_dir=Path("experiments/kaggle-2026/ai-generated-kaggle/fft-full"),
            epochs=5,
            batch_size=16,
            learning_rate=1e-4,
        ),
        "B3": ExperimentConfig(
            task_name="ai_generated_vs_real",
            task_identifier="ai_generated_vs_real",
            dataset="ai_vs_human",
            model_type="fusion",
            architecture="Two-branch ResNet-18",
            manifest_dir=Path("experiments/kaggle-2026/ai-generated-kaggle/_full/manifest"),
            source_frame_manifest=None,
            output_dir=Path("experiments/kaggle-2026/ai-generated-kaggle/fusion-full"),
            epochs=5,
            batch_size=8,
            learning_rate=1e-4,
        ),
    }

    EXECUTION_ORDER = ["A1", "A2", "A3", "B1", "B2", "B3"]

    def __init__(self, state_file: Path | None = None):
        self.state_file = state_file or Path("reports/training/TRAINING_ORCHESTRATOR_STATE.json")
        self.trackers: dict[str, ExperimentTracker] = {}
        self._load_state()

    def _load_state(self) -> None:
        if self.state_file.exists():
            try:
                data = json.loads(self.state_file.read_text(encoding="utf-8"))
                for exp_id, tracker_data in data.items():
                    if exp_id in self.EXPERIMENTS:
                        config = self.EXPERIMENTS[exp_id]
                        tracker = ExperimentTracker(
                            experiment_id=exp_id,
                            config=config,
                            **{k: v for k, v in tracker_data.items() if k != "config"}
                        )
                        self.trackers[exp_id] = tracker
            except Exception as e:
                print(f"[WARNING] Failed to load state: {e}")

    def _save_state(self) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        data = {
            exp_id: {
                k: v for k, v in asdict(tracker).items()
                if k not in {"config"}
            }
            for exp_id, tracker in self.trackers.items()
        }
        self.state_file.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def _build_training_command(self, config: ExperimentConfig) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            f"backend.training.{config.model_type}_baseline",
            "--task", config.dataset,
            "--manifest-dir", str(config.manifest_dir),
            "--output-dir", str(config.output_dir),
            "--epochs", str(config.epochs),
            "--batch-size", str(config.batch_size),
            "--learning-rate", str(config.learning_rate),
            "--weight-decay", str(config.weight_decay),
            "--seed", str(config.seed),
            "--num-workers", str(config.num_workers),
        ]
        if config.cosine_annealing:
            cmd.append("--cosine-annealing")
        if config.amp:
            cmd.append("--amp")
        if config.grad_clip_norm is not None:
            cmd.extend(["--grad-clip-norm", str(config.grad_clip_norm)])
        if config.early_stopping_patience is not None:
            cmd.extend(["--early-stopping-patience", str(config.early_stopping_patience)])
        if config.class_imbalance:
            cmd.append("--class-imbalance")
        if config.augment_degradation:
            cmd.append("--augment-degradation")
        if config.model_type == "fft":
            cmd.extend(["--fft-norm", "minmax"])
        return cmd

    def _run_experiment(self, exp_id: str, config: ExperimentConfig) -> bool:
        print(f"\n{'='*70}")
        print(f"[TRAIN] Experiment {exp_id}: {config.task_name} + {config.model_type.upper()}")
        print(f"{'='*70}")
        print(f"Dataset: {config.dataset} -> {config.output_dir}")
        print(f"Manifests: {config.manifest_dir}")
        print(f"Config: {config.epochs} epochs, batch_size={config.batch_size}, lr={config.learning_rate}")
        print(f"Device: CUDA (RTX 3050 6GB)")

        tracker = ExperimentTracker(
            experiment_id=exp_id,
            config=config,
            status="running",
            started_at=datetime.utcnow().isoformat() + "Z"
        )
        self.trackers[exp_id] = tracker
        self._save_state()

        try:
            cmd = self._build_training_command(config)
            start = time.perf_counter()
            subprocess.run(cmd, check=True, capture_output=False, text=True)
            duration = time.perf_counter() - start

            report_path = config.output_dir / f"{config.dataset}-{config.model_type}-resnet18-report.json"
            if report_path.exists():
                try:
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    tracker.test_metrics = report.get("test_metrics", {})
                    tracker.best_checkpoint = report.get("best_checkpoint", "")
                except Exception as e:
                    print(f"[WARNING] Failed to parse report: {e}")

            tracker.status = "completed"
            tracker.completed_at = datetime.utcnow().isoformat() + "Z"
            tracker.duration_seconds = duration
            self.trackers[exp_id] = tracker
            self._save_state()
            print(f"\n[SUCCESS] Experiment {exp_id} completed in {duration:.1f}s")
            return True
        except subprocess.CalledProcessError as e:
            tracker.status = "failed"
            tracker.error_message = str(e)
            self.trackers[exp_id] = tracker
            self._save_state()
            print(f"\n[ERROR] Experiment {exp_id} failed: {e}")
            return False

    def run_all(self, skip_completed: bool = True) -> dict[str, bool]:
        print("\n" + "="*70)
        print("SPECTRAGUARD LOCAL GPU TRAINING ORCHESTRATOR")
        print("="*70)
        print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

        results = {}
        for exp_id in self.EXECUTION_ORDER:
            config = self.EXPERIMENTS[exp_id]
            report_path = config.output_dir / f"{config.dataset}-{config.model_type}-resnet18-report.json"
            if report_path.exists() and skip_completed:
                print(f"\n[SKIP] Experiment {exp_id} already has report at {report_path}")
                results[exp_id] = True
                continue
            success = self._run_experiment(exp_id, config)
            results[exp_id] = success
            if not success:
                break
        return results

    def print_status(self) -> None:
        print("\n" + "="*70)
        print("TRAINING ORCHESTRATOR STATUS")
        print("="*70)
        for exp_id in self.EXECUTION_ORDER:
            config = self.EXPERIMENTS[exp_id]
            report_path = config.output_dir / f"{config.dataset}-{config.model_type}-resnet18-report.json"
            exists = report_path.exists()
            status = "COMPLETED (on disk)" if exists else "PENDING"
            if exists:
                try:
                    rep = json.loads(report_path.read_text(encoding="utf-8"))
                    test_acc = rep.get("test_metrics", {}).get("accuracy", 0)
                    test_auc = rep.get("test_metrics", {}).get("roc_auc", 0)
                    status += f" [Test Acc: {test_acc:.4f}, AUC: {test_auc:.4f}]"
                except Exception:
                    pass
            print(f"{exp_id} ({config.task_name} - {config.model_type.upper()}): {status}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run all 6 experiments")
    parser.add_argument("--status", action="store_true", help="Print execution status")
    parser.add_argument("--skip-completed", action="store_true", default=True)
    args = parser.parse_args()

    orchestrator = TrainingOrchestrator()
    if args.status:
        orchestrator.print_status()
        return 0
    if args.all:
        results = orchestrator.run_all(skip_completed=args.skip_completed)
        orchestrator.print_status()
        return 0 if all(results.values()) else 1

    orchestrator.print_status()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
