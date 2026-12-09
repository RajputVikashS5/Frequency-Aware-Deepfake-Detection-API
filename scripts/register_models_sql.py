#!/usr/bin/env python3
"""
Supabase Model Registration Workaround (SQL Script Generator)

This script generates SQL INSERT statements for model_versions table without
requiring the deepfake_owner role. It can be executed:

1. Directly via psql as the owner role
2. Through Supabase SQL Editor (with owner credentials)
3. As a standalone script with owner role connection

The SQL uses PostgreSQL's ON CONFLICT DO NOTHING to make the registration
idempotent across multiple runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional


@dataclass
class ModelArtifactMetadata:
    """Metadata for a trained model checkpoint."""
    model_id: str  # e.g., "A1", "B2"
    task: str  # face_manipulation or ai_generated_vs_real
    model_type: str  # rgb, fft, or fusion
    dataset: str  # deepfake_2026 or ai_vs_human
    checkpoint_path: Path
    report_path: Path
    config_path: Path
    architecture: str
    dataset_version: str = "1"


MODELS = [
    ModelArtifactMetadata(
        "A1", "face_manipulation", "rgb", "deepfake_2026",
        Path("experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-best.pt"),
        Path("experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-report.json"),
        Path("experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-config.json"),
        "ResNet-18",
    ),
    ModelArtifactMetadata(
        "A2", "face_manipulation", "fft", "deepfake_2026",
        Path("experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-best.pt"),
        Path("experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-report.json"),
        Path("experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-config.json"),
        "ResNet-18",
    ),
    ModelArtifactMetadata(
        "A3", "face_manipulation", "fusion", "deepfake_2026",
        Path("experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-best.pt"),
        Path("experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-report.json"),
        Path("experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-config.json"),
        "Two-branch ResNet-18",
    ),
    ModelArtifactMetadata(
        "B1", "ai_generated_vs_real", "rgb", "ai_vs_human",
        Path("experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-best.pt"),
        Path("experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-report.json"),
        Path("experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-config.json"),
        "ResNet-18",
    ),
    ModelArtifactMetadata(
        "B2", "ai_generated_vs_real", "fft", "ai_vs_human",
        Path("experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-best.pt"),
        Path("experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-report.json"),
        Path("experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-config.json"),
        "ResNet-18",
    ),
    ModelArtifactMetadata(
        "B3", "ai_generated_vs_real", "fusion", "ai_vs_human",
        Path("experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-best.pt"),
        Path("experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-report.json"),
        Path("experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-config.json"),
        "Two-branch ResNet-18",
    ),
]


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hash of a file."""
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    """Load checkpoint config JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def load_report(path: Path) -> dict[str, Any]:
    """Load checkpoint report JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def generate_sql_insert(model: ModelArtifactMetadata) -> str:
    """Generate a single INSERT statement for one model."""
    if not model.checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model.checkpoint_path}")
    if not model.config_path.exists():
        raise FileNotFoundError(f"Config not found: {model.config_path}")
    if not model.report_path.exists():
        raise FileNotFoundError(f"Report not found: {model.report_path}")

    checkpoint_hash = file_sha256(model.checkpoint_path)
    config = load_config(model.config_path)
    report = load_report(model.report_path)

    # Extract values from config and report
    mis = config.get("model_input_size", 224)
    model_input_size = mis[0] if isinstance(mis, list) else mis
    sr = config.get("source_resolution", 1080)
    source_resolution = sr[0] if isinstance(sr, list) else sr
    label_map = config.get("class_to_idx") or config.get("normalized_label_mapping")
    training_epoch = report.get("best_epoch", 10)
    test_metrics = report.get("test_metrics", {})
    val_accuracy = test_metrics.get("accuracy", 0.0)

    # Build the INSERT statement
    checkpoint_filename = model.checkpoint_path.name
    checkpoint_path_str = str(model.checkpoint_path.resolve())

    # SQL values
    id_val = f"gen_random_uuid()"
    created_at = f"NOW()"
    task_val = f"'{model.task}'"
    checkpoint_hash_val = f"'{checkpoint_hash}'"
    checkpoint_path_val = f"'{checkpoint_path_str.replace(chr(39), chr(39)*2)}'"  # Escape single quotes
    checkpoint_filename_val = f"'{checkpoint_filename}'"
    architecture_val = f"'{model.architecture}'"
    model_input_size_val = model_input_size
    source_resolution_val = source_resolution
    label_map_val = f"'{json.dumps(label_map)}'" if label_map else "NULL"
    dataset_val = f"'{model.dataset}'"
    dataset_version_val = f"'{model.dataset_version}'"
    training_epoch_val = training_epoch
    val_accuracy_val = val_accuracy

    sql = f"""
-- Model {model.model_id}: {model.task} / {model.model_type}
INSERT INTO model_versions (
    id,
    created_at,
    updated_at,
    checkpoint_hash,
    checkpoint_path,
    checkpoint_filename,
    task,
    architecture,
    model_input_size,
    source_resolution,
    label_map,
    dataset,
    dataset_version,
    training_epoch,
    val_accuracy,
    is_available,
    unavailable_reason
) VALUES (
    {id_val},
    {created_at},
    {created_at},
    {checkpoint_hash_val},
    {checkpoint_path_val},
    {checkpoint_filename_val},
    {task_val},
    {architecture_val},
    {model_input_size_val},
    {source_resolution_val},
    {label_map_val},
    {dataset_val},
    {dataset_version_val},
    {training_epoch_val},
    {val_accuracy_val},
    true,
    NULL
)
ON CONFLICT (checkpoint_hash) DO NOTHING;
"""
    return sql


def generate_all_sql(models: list[ModelArtifactMetadata]) -> str:
    """Generate all INSERT statements."""
    header = """-- ============================================================================
-- SpectraGuard Model Version Registration SQL
-- ============================================================================
--
-- Generated for Supabase PostgreSQL
-- Date: {}
--
-- Usage:
-- 1. Run as deepfake_owner role:
--    psql -h <HOST> -U deepfake_owner -d <DB> -f register_models.sql
--
-- 2. Or paste into Supabase SQL Editor while logged in as owner role
--
-- 3. Or run via Python:
--    python scripts/register_models_sql.py --execute --connection-string <URL>
--
-- The ON CONFLICT DO NOTHING clause makes this idempotent; running multiple
-- times will not create duplicates.
--
-- ============================================================================

BEGIN;

""".format(datetime.utcnow().isoformat())

    statements = []
    for model in models:
        try:
            stmt = generate_sql_insert(model)
            statements.append(stmt)
        except FileNotFoundError as e:
            print(f"[WARNING] Skipping {model.model_id}: {e}", file=sys.stderr)

    footer = """
-- Summary
SELECT
    task,
    COUNT(*) as models,
    MAX(created_at) as latest_registration,
    STRING_AGG(checkpoint_filename, ', ') as checkpoints
FROM model_versions
WHERE dataset IN ('deepfake_2026', 'ai_vs_human')
GROUP BY task
ORDER BY task;

COMMIT;
"""

    return header + "\n".join(statements) + footer


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("scripts/register_models.sql"),
                       help="Output SQL file path")
    parser.add_argument("--execute", action="store_true",
                       help="Execute SQL against database (requires owner connection)")
    parser.add_argument("--connection-string", type=str,
                       help="PostgreSQL connection string for --execute")
    parser.add_argument("--dry-run", action="store_true",
                       help="Print SQL without writing or executing")
    args = parser.parse_args()

    print("Generating SQL registration statements...", file=sys.stderr)

    try:
        sql = generate_all_sql(MODELS)
    except Exception as e:
        print(f"[ERROR] Failed to generate SQL: {e}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(sql)
        return 0

    # Write to file
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(sql, encoding="utf-8")
    print(f"[OK] SQL written to: {args.output}", file=sys.stderr)

    # Execute if requested
    if args.execute:
        if not args.connection_string:
            print("[ERROR] --execute requires --connection-string", file=sys.stderr)
            return 1

        try:
            import psycopg
            conn = psycopg.connect(args.connection_string)
            conn.set_session(autocommit=False)
            with conn.cursor() as cur:
                # Verify owner role
                cur.execute("SELECT current_user")
                current_role = cur.fetchone()[0]
                if current_role != "deepfake_owner":
                    print(f"[ERROR] Must connect as deepfake_owner, got {current_role}", file=sys.stderr)
                    return 1

                # Execute the SQL
                cur.execute(sql)
                conn.commit()
                print(f"[OK] Registered models in database", file=sys.stderr)
        except Exception as e:
            print(f"[ERROR] Database execution failed: {e}", file=sys.stderr)
            return 1

    print(f"\n[INFO] Next step: Execute SQL with owner credentials:")
    print(f"       psql -h <HOST> -U deepfake_owner -d <DB> < {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
