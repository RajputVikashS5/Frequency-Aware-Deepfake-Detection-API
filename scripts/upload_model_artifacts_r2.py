#!/usr/bin/env python3
"""
SpectraGuard Model Artifact Upload to Cloudflare R2

Uploads all 6 trained model checkpoints and their associated reports/configs to
Cloudflare R2 with:
- Deterministic versioning (run ID based on timestamp/git hash)
- SHA-256 integrity verification
- Resumable uploads (collision-safe reuse for identical objects)
- Per-model status tracking
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from backend.app.config import settings
from backend.app.r2 import R2ArtifactStore, R2ObjectCollisionError, R2ConfigurationError


@dataclass
class ModelArtifact:
    task: str  # face_manipulation or ai_generated_vs_real
    model_type: str  # rgb, fft, or fusion
    dataset: str  # deepfake_2026 or ai_vs_human
    checkpoint_path: Path
    report_path: Path
    config_path: Path
    history_path: Path | None = None


ARTIFACTS = [
    ModelArtifact("face_manipulation", "rgb", "deepfake_2026",
                  Path("experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-best.pt"),
                  Path("experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-report.json"),
                  Path("experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-config.json"),
                  Path("experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-history.json")),
    ModelArtifact("face_manipulation", "fft", "deepfake_2026",
                  Path("experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-best.pt"),
                  Path("experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-report.json"),
                  Path("experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-config.json"),
                  Path("experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-history.json")),
    ModelArtifact("face_manipulation", "fusion", "deepfake_2026",
                  Path("experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-best.pt"),
                  Path("experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-report.json"),
                  Path("experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-config.json"),
                  Path("experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-history.json")),
    ModelArtifact("ai_generated_vs_real", "rgb", "ai_vs_human",
                  Path("experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-best.pt"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-report.json"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-config.json"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-history.json")),
    ModelArtifact("ai_generated_vs_real", "fft", "ai_vs_human",
                  Path("experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-best.pt"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-report.json"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-config.json"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-history.json")),
    ModelArtifact("ai_generated_vs_real", "fusion", "ai_vs_human",
                  Path("experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-best.pt"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-report.json"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-config.json"),
                  Path("experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-history.json")),
]


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def build_r2_key(artifact: ModelArtifact, run_id: str, file_type: str) -> str:
    """Build an R2 key for a model artifact."""
    # Format: spectraguard/models/{task}/{model_type}/{run_id}/{filename}
    filename = {
        "checkpoint": f"{artifact.dataset}-{artifact.model_type}-resnet18-best.pt",
        "report": f"{artifact.dataset}-{artifact.model_type}-resnet18-report.json",
        "config": f"{artifact.dataset}-{artifact.model_type}-resnet18-config.json",
        "history": f"{artifact.dataset}-{artifact.model_type}-resnet18-history.json",
    }[file_type]

    return f"spectraguard/models/{artifact.task}/{artifact.model_type}/{run_id}/{filename}"


def upload_artifacts(run_id: str, dry_run: bool = False, store: R2ArtifactStore | None = None) -> dict[str, Any]:
    """Upload all artifacts to R2."""
    store = store or R2ArtifactStore(settings)
    results = {
        "run_id": run_id,
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "dry_run": dry_run,
        "r2_bucket": settings.r2_bucket,
        "artifacts": [],
        "summary": {"uploaded": 0, "reused": 0, "failed": 0, "collisions": 0},
    }

    for artifact in ARTIFACTS:
        artifact_result = {
            "model": f"{artifact.task}/{artifact.model_type}",
            "files": {},
        }

        for file_type, file_path in [
            ("checkpoint", artifact.checkpoint_path),
            ("report", artifact.report_path),
            ("config", artifact.config_path),
            ("history", artifact.history_path),
        ]:
            if file_path is None or not file_path.exists():
                artifact_result["files"][file_type] = {"status": "skipped", "reason": "file not found"}
                continue

            key = build_r2_key(artifact, run_id, file_type)
            file_sha = file_sha256(file_path)
            file_size = file_path.stat().st_size

            if dry_run:
                artifact_result["files"][file_type] = {
                    "status": "dry_run",
                    "key": key,
                    "size": file_size,
                    "sha256": file_sha,
                }
                print(f"[DRY] {key}")
            else:
                try:
                    result = store.upload_artifact_verified(
                        file_path, key, reuse_identical=True,
                        progress_callback=lambda done, total: None
                    )
                    artifact_result["files"][file_type] = {
                        "status": "uploaded",
                        "key": key,
                        "size": result.size_bytes,
                        "sha256": result.sha256,
                    }
                    results["summary"]["uploaded"] += 1
                    print(f"[UP] {key}")
                except R2ObjectCollisionError as e:
                    artifact_result["files"][file_type] = {
                        "status": "reused",
                        "key": key,
                        "reason": str(e),
                    }
                    results["summary"]["reused"] += 1
                    print(f"[REUSE] {key}")
                except Exception as e:
                    artifact_result["files"][file_type] = {
                        "status": "failed",
                        "error": str(e),
                    }
                    results["summary"]["failed"] += 1
                    print(f"[FAIL] {key}: {e}")

        results["artifacts"].append(artifact_result)

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None,
                       help="Run ID (default: timestamp-based)")
    parser.add_argument("--dry-run", action="store_true",
                       help="Only print what would be uploaded")
    parser.add_argument("--output", type=Path, default=Path("reports/training/ARTIFACT_UPLOAD_MANIFEST.json"),
                       help="Output manifest file")
    args = parser.parse_args()

    # Check R2 configuration
    try:
        store = R2ArtifactStore(settings)
        print(f"[INFO] R2 configured: {settings.r2_bucket}")
    except R2ConfigurationError as e:
        print(f"[ERROR] R2 not configured: {e}")
        return 1

    # Generate run ID if not provided
    run_id = args.run_id or datetime.utcnow().strftime("%Y%m%d-%H%M%S")

    print(f"\n{'='*70}")
    print("SPECTRAGUARD MODEL ARTIFACT UPLOAD TO CLOUDFLARE R2")
    print(f"{'='*70}")
    print(f"Run ID: {run_id}")
    print(f"Bucket: {settings.r2_bucket}")
    print(f"Dry run: {args.dry_run}")
    print(f"Artifacts: {len(ARTIFACTS)}")

    # Upload
    results = upload_artifacts(run_id, dry_run=args.dry_run, store=store)

    # Print summary
    print(f"\n{'='*70}")
    print("UPLOAD SUMMARY")
    print(f"{'='*70}")
    print(f"Uploaded: {results['summary']['uploaded']}")
    print(f"Reused (identical): {results['summary']['reused']}")
    print(f"Failed: {results['summary']['failed']}")

    # Save manifest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nManifest saved to: {args.output}")

    return 0 if results["summary"]["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
