#!/usr/bin/env python3
"""Report-only release gates for candidate image-detection checkpoints."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.input_contract import InputContract
from backend.app.preprocessing import Normalization
from backend.training.checkpoint_io import checkpoint_metadata, load_checkpoint
from backend.training.manifest_schema import TASKS
from scripts.validate_manifest import validate_manifest, validate_manifest_rows

METRIC_KEYS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "brier_score",
    "expected_calibration_error",
)
BOOTSTRAP_KEYS = ("accuracy", "balanced_accuracy", "roc_auc")
GROUP_COLUMNS = (
    "dataset",
    "generator_or_method",
    "generator",
    "method",
    "resolution",
    "width",
    "height",
    "compression_note",
    "compression",
)
TRANSFORM_STAGES = ("training", "validation", "serving")
TRANSFORM_FUNCTION = "backend.app.preprocessing.preprocess_rgb"


def _gate(name: str, passed: bool, reason: str) -> dict[str, Any]:
    return {
        "name": name,
        "status": "PASS" if passed else "FAIL",
        "reason": reason,
    }


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read JSON report {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON report {path} must contain an object")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _modified_at(path: Path) -> str | None:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
    except OSError:
        return None


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _matches_numeric_sequence(value: Any, expected: tuple[float, ...]) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == len(expected)
        and all(
            _finite_number(item) and math.isclose(float(item), target, rel_tol=0, abs_tol=1e-8)
            for item, target in zip(value, expected)
        )
    )


def _dataset_versions(metadata: dict[str, Any]) -> set[str]:
    versions = metadata.get("dataset_versions")
    if isinstance(versions, dict):
        return {
            str(value).strip()
            for value in versions.values()
            if str(value).strip()
        }
    if isinstance(versions, (list, tuple)):
        return {str(value).strip() for value in versions if str(value).strip()}
    if isinstance(versions, str) and versions.strip():
        return {versions.strip()}
    return set()


def _manifest_paths(
    metadata: dict[str, Any],
    internal_report: dict[str, Any] | None,
    repository_root: Path,
) -> dict[str, Path]:
    configured = metadata.get("manifest_paths")
    if not isinstance(configured, dict) and internal_report is not None:
        configured = internal_report.get("manifest_paths")
    if isinstance(configured, dict):
        paths = {
            role: Path(value).expanduser()
            for role, value in configured.items()
            if role in {"train", "val", "test"} and value
        }
    else:
        directory_value = metadata.get("manifest_dir")
        if not directory_value and internal_report is not None:
            directory_value = internal_report.get("manifest_dir")
        if not directory_value:
            return {}
        directory = Path(str(directory_value)).expanduser()
        if not directory.is_absolute():
            directory = repository_root / directory
        paths = {role: directory / f"{role}.csv" for role in ("train", "val", "test")}
    return {
        role: (path if path.is_absolute() else repository_root / path).resolve()
        for role, path in paths.items()
    }


def _read_manifest_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or ()), list(reader)


def _validate_training_manifests(
    paths: dict[str, Path],
    requested_task: str,
    recorded_versions: set[str],
) -> tuple[bool, str, set[str], set[str], list[str]]:
    if set(paths) != {"train", "val", "test"}:
        return (
            False,
            "Checkpoint or internal report does not identify train, val, and test manifests.",
            set(),
            set(),
            [],
        )

    all_fields: set[str] = set()
    manifest_versions: set[str] = set()
    acquired_dates: set[str] = set()
    all_rows: list[dict[str, str]] = []
    violations: list[str] = []
    for role in ("train", "val", "test"):
        path = paths[role]
        if not path.is_file():
            violations.append(f"{role} manifest is missing: {path}")
            continue
        try:
            violations.extend(validate_manifest(path, expected_roles=(role,)))
            fields, rows = _read_manifest_rows(path)
        except (OSError, UnicodeDecodeError, csv.Error) as exc:
            violations.append(f"Unable to read {role} manifest {path}: {exc}")
            continue
        all_fields.update(fields)
        all_rows.extend(rows)
        for line_no, row in enumerate(rows, start=2):
            row_role = str(row.get("role") or "").strip()
            row_task = str(row.get("task") or "").strip()
            if row_role == "external":
                violations.append(
                    f"{path}:line {line_no}: external rows are forbidden in training manifests"
                )
            elif row_role != role:
                violations.append(
                    f"{path}:line {line_no}: role {row_role!r} does not match {role!r}"
                )
            if row_task != requested_task:
                violations.append(
                    f"{path}:line {line_no}: task {row_task!r} does not match "
                    f"requested task {requested_task!r}"
                )
            version = str(row.get("dataset_version") or "").strip()
            if version:
                manifest_versions.add(version)
            acquired_on = str(row.get("acquired_on") or "").strip()
            if acquired_on:
                acquired_dates.add(acquired_on)

    if all_rows:
        violations.extend(
            validate_manifest_rows(
                paths["train"],
                all_fields,
                all_rows,
                expected_roles=("train", "val", "test"),
            )
        )

    if recorded_versions and manifest_versions != recorded_versions:
        violations.append(
            "Manifest dataset versions do not match checkpoint metadata: "
            f"metadata={sorted(recorded_versions)}, manifests={sorted(manifest_versions)}"
        )
    elif not recorded_versions:
        violations.append("Checkpoint metadata has no dataset_versions value.")

    return (
        not violations,
        "All train/val/test manifests validate and contain no external rows."
        if not violations
        else "; ".join(violations),
        all_fields,
        manifest_versions,
        sorted(acquired_dates),
    )


def _load_report(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not path.is_file():
        return None, f"Report does not exist: {path}"
    try:
        return _read_json(path), None
    except ValueError as exc:
        return None, str(exc)


def _report_metrics(report: dict[str, Any] | None) -> dict[str, Any]:
    if report is None:
        return {}
    metrics = report.get("metrics")
    return metrics if isinstance(metrics, dict) else {}


def _interval_is_valid(interval: Any) -> bool:
    return (
        isinstance(interval, dict)
        and _finite_number(interval.get("lower_95"))
        and _finite_number(interval.get("upper_95"))
        and 0 <= interval["lower_95"] <= interval["upper_95"] <= 1
    )


def _report_class_counts(report: dict[str, Any]) -> dict[int, int]:
    counts = report.get("class_counts")
    if isinstance(counts, dict):
        result: dict[int, int] = {}
        for label in (0, 1):
            value = counts.get(str(label), counts.get(label))
            if type(value) is int and value >= 0:
                result[label] = value
        if set(result) == {0, 1}:
            return result

    matrix = _report_metrics(report).get("confusion_matrix")
    if (
        isinstance(matrix, list)
        and len(matrix) == 2
        and all(isinstance(row, list) and len(row) == 2 for row in matrix)
        and all(type(value) is int and value >= 0 for row in matrix for value in row)
    ):
        return {label: sum(matrix[label]) for label in (0, 1)}
    return {}


def _test_suite(repo_root: Path) -> tuple[int, str]:
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.returncode, "\n".join(
        part for part in (completed.stdout, completed.stderr) if part
    )


def _pytest_summary(exit_code: int, output: str) -> tuple[bool, str]:
    passed = re.search(r"\b(\d+)\s+passed\b", output)
    failed = re.search(r"\b(\d+)\s+failed\b", output)
    errors = re.search(r"\b(\d+)\s+error(?:s)?\b", output)
    summary = output.strip().splitlines()[-1] if output.strip() else "No pytest output."
    has_counts = passed is not None or (
        exit_code == 0 and "no tests ran" in output.lower()
    )
    success = exit_code == 0 and has_counts and failed is None and errors is None
    return success, f"exit={exit_code}; {summary}"


def _commit_hash(repo_root: Path) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable ({exc})"
    value = completed.stdout.strip()
    return value or "unavailable (empty git output)"


def check_candidate(
    checkpoint_path: Path,
    task: str,
    internal_report_path: Path,
    external_report_path: Path,
    min_external_per_class: int,
    min_balanced_accuracy: float,
    *,
    repo_root: Path = REPO_ROOT,
    test_runner: Callable[[Path], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    checkpoint_path = checkpoint_path.expanduser().resolve()
    internal_report_path = internal_report_path.expanduser().resolve()
    external_report_path = external_report_path.expanduser().resolve()
    generated_at = datetime.now(timezone.utc).isoformat()
    checkpoint_sha256: str | None = None
    checkpoint_modified: str | None = None
    metadata: dict[str, Any] = {}
    contract: InputContract | None = None
    safe_load_error: str | None = None
    hash_error: str | None = None
    metadata_error: str | None = None
    if checkpoint_path.is_file():
        try:
            checkpoint_sha256 = _sha256(checkpoint_path)
            checkpoint_modified = _modified_at(checkpoint_path)
        except OSError as exc:
            hash_error = f"{type(exc).__name__}: {exc}"
    try:
        payload = load_checkpoint(checkpoint_path)
        safe_load_ok = True
        safe_load_reason = "Loaded using the weights-only safe checkpoint loader."
    except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        safe_load_ok = False
        safe_load_error = f"{type(exc).__name__}: {exc}"
        safe_load_reason = safe_load_error
        payload = None
    if safe_load_ok and isinstance(payload, dict):
        try:
            metadata = checkpoint_metadata(payload)
        except (ValueError, TypeError, KeyError) as exc:
            metadata_error = f"{type(exc).__name__}: {exc}"
        if metadata_error is None:
            try:
                contract = InputContract.from_meta(metadata)
            except (ValueError, TypeError, KeyError) as exc:
                metadata_error = f"{type(exc).__name__}: {exc}"
    if metadata_error:
        safe_load_error = metadata_error

    gates: list[dict[str, Any]] = [
        _gate("a. Safe load", safe_load_ok, safe_load_reason)
    ]

    manifest_dir_for_reports: dict[str, Any] | None = None
    internal_report, internal_error = _load_report(internal_report_path)
    external_report, external_error = _load_report(external_report_path)
    if internal_report is not None:
        manifest_dir_for_reports = internal_report

    required_metadata: list[str] = []
    architecture = metadata.get("architecture") or metadata.get("model_type")
    if not isinstance(architecture, str) or not architecture.strip():
        required_metadata.append("architecture")
    if not metadata.get("preprocessing"):
        required_metadata.append("preprocessing")
    if not isinstance(metadata.get("label_map"), dict):
        required_metadata.append("label_map")
    if not _dataset_versions(metadata):
        required_metadata.append("dataset_versions")
    seed = metadata.get("seed")
    if not isinstance(seed, int) or isinstance(seed, bool):
        required_metadata.append("seed")
    if not _finite_number(metadata.get("threshold")) or not 0 <= metadata.get("threshold", -1) <= 1:
        required_metadata.append("decision threshold")
    contract_fields = (
        "source_resolution",
        "model_input_size",
        "aspect_ratio_policy",
        "task",
    )
    absent_contract_fields = [field for field in contract_fields if field not in metadata]
    if absent_contract_fields:
        required_metadata.extend(
            f"InputContract.{field}" for field in absent_contract_fields
        )
    if contract is None:
        required_metadata.append("valid InputContract")
    elif contract.task != task:
        required_metadata.append(
            f"InputContract.task={task!r} (metadata has {contract.task!r})"
        )
    if metadata_error:
        required_metadata.append(metadata_error)
    gates.append(
        _gate(
            "b. Metadata complete",
            safe_load_ok and metadata_error is None and not required_metadata,
            "Required checkpoint metadata is complete."
            if safe_load_ok and metadata_error is None and not required_metadata
            else "Missing or invalid metadata: "
            + ", ".join(
                required_metadata
                or [
                    metadata_error
                    or safe_load_error
                    or "checkpoint could not be loaded"
                ]
            ),
        )
    )

    label_map = metadata.get("label_map")
    label_map_ok = (
        isinstance(label_map, dict)
        and set(label_map) == {"real", "fake"}
        and type(label_map.get("real")) is int
        and type(label_map.get("fake")) is int
        and label_map["real"] == 0
        and label_map["fake"] == 1
    )
    gates.append(
        _gate(
            "c. Label map",
            label_map_ok,
            "Checkpoint label_map is real=0, fake=1."
            if label_map_ok
            else f"Expected {{'real': 0, 'fake': 1}}, found {label_map!r}.",
        )
    )

    threshold_provenance = str(
        metadata.get("threshold_source")
        or metadata.get("threshold_provenance")
        or ""
    ).strip()
    provenance_lower = threshold_provenance.lower()
    provenance_ok = (
        "validation" in provenance_lower
        and "external" not in provenance_lower
        and "test" not in provenance_lower
    )
    gates.append(
        _gate(
            "d. Threshold provenance",
            provenance_ok,
            f"Threshold provenance: {threshold_provenance}"
            if provenance_ok
            else "Checkpoint metadata must state that its threshold was selected on validation data.",
        )
    )

    manifest_paths = _manifest_paths(metadata, manifest_dir_for_reports, repo_root)
    (
        manifests_ok,
        manifests_reason,
        manifest_fields,
        manifest_versions,
        acquired_dates,
    ) = _validate_training_manifests(
        manifest_paths, task, _dataset_versions(metadata)
    )
    gates.append(_gate("e. Training manifests", manifests_ok, manifests_reason))

    required_metrics_missing: list[str] = []
    metrics = _report_metrics(internal_report)
    if internal_report is None:
        required_metrics_missing.append(internal_error or "internal report unavailable")
    else:
        required_metrics_missing.extend(
            key for key in METRIC_KEYS if not _finite_number(metrics.get(key))
        )
        bootstrap = internal_report.get("bootstrap_95")
        if not isinstance(bootstrap, dict) or any(
            not _interval_is_valid(bootstrap.get(key)) for key in BOOTSTRAP_KEYS
        ):
            required_metrics_missing.append(
                "bootstrap_95 intervals for accuracy, balanced_accuracy, and roc_auc"
            )
        if internal_report.get("score_direction_warning"):
            required_metrics_missing.append("score_direction_warning must be absent or null")
        if internal_report.get("task") not in (None, task):
            required_metrics_missing.append(
                f"internal report task must be {task!r}"
            )
    gates.append(
        _gate(
            "f. Internal report",
            internal_report is not None and not required_metrics_missing,
            "Internal report contains required metrics and confidence intervals."
            if internal_report is not None and not required_metrics_missing
            else "Missing or invalid report fields: " + ", ".join(required_metrics_missing),
        )
    )

    external_reason_parts: list[str] = []
    external_metrics = _report_metrics(external_report)
    external_ok = external_report is not None
    if external_report is None:
        external_reason_parts.append(external_error or "external report unavailable")
    same_report_file = external_report_path == internal_report_path
    if not same_report_file and external_report_path.is_file() and internal_report_path.is_file():
        try:
            same_report_file = os.path.samefile(external_report_path, internal_report_path)
        except OSError:
            same_report_file = False
    if same_report_file:
        external_ok = False
        external_reason_parts.append("external report must be a different file from the internal report")
    if external_report is not None:
        if external_report.get("task") not in (None, task):
            external_ok = False
            external_reason_parts.append(f"external report task must be {task!r}")
        if not _finite_number(external_metrics.get("balanced_accuracy")):
            external_ok = False
            external_reason_parts.append("external report is missing balanced_accuracy")
        class_counts = _report_class_counts(external_report)
        if any(class_counts.get(label, 0) < min_external_per_class for label in (0, 1)):
            external_ok = False
            external_reason_parts.append(
                f"external class counts {class_counts} do not meet "
                f"{min_external_per_class} per class"
            )
        external_bootstrap = external_report.get("bootstrap_95")
        balanced_interval = (
            external_bootstrap.get("balanced_accuracy")
            if isinstance(external_bootstrap, dict)
            else None
        )
        lower_bound = (
            balanced_interval.get("lower_95")
            if isinstance(balanced_interval, dict)
            else None
        )
        if not _finite_number(lower_bound) or lower_bound < min_balanced_accuracy:
            external_ok = False
            external_reason_parts.append(
                "external balanced_accuracy lower confidence bound "
                f"{lower_bound!r} is below required {min_balanced_accuracy}"
            )
    gates.append(
        _gate(
            "g. External report",
            external_ok,
            "; ".join(external_reason_parts)
            if external_reason_parts
            else "External report is separate, sufficiently sized, and meets the balanced-accuracy lower bound.",
        )
    )

    existing_group_columns = [
        column for column in GROUP_COLUMNS if column in manifest_fields
    ]
    missing_manifest_group_categories = [
        category
        for category, aliases in (
            ("generator or method", ("generator_or_method", "generator", "method")),
            ("resolution", ("resolution", "width", "height")),
            ("compression", ("compression_note", "compression")),
        )
        if not any(alias in manifest_fields for alias in aliases)
    ]
    per_group = (
        internal_report.get("per_group_metrics")
        if internal_report is not None
        else None
    )
    missing_group_reports = [
        column
        for column in existing_group_columns
        if not isinstance(per_group, dict) or column not in per_group
    ]
    groups_ok = (
        "dataset" in existing_group_columns
        and not missing_group_reports
    )
    group_reason = (
        f"Reported per-group columns: {existing_group_columns or 'none'}."
    )
    if missing_group_reports:
        group_reason += f" Missing report breakdowns: {missing_group_reports}."
    if missing_manifest_group_categories:
        group_reason += (
            f" Manifest has no column for: {missing_manifest_group_categories}."
        )
    gates.append(_gate("h. Per-group breakdown", groups_ok, group_reason))

    baseline = internal_report.get("trivial_baseline") if internal_report else None
    baseline_fit_split = (
        baseline.get("fit_split") or baseline.get("fitted_on")
        if isinstance(baseline, dict)
        else None
    )
    baseline_ok = isinstance(baseline, dict) and bool(baseline) and baseline_fit_split == "train"
    gates.append(
        _gate(
            "i. Training-only baseline",
            baseline_ok,
            "Baseline report records fit_split=train."
            if baseline_ok
            else "Internal report must include a baseline with explicit fit_split='train' provenance.",
        )
    )

    preprocessing = metadata.get("preprocessing")
    transform_stages: dict[str, Any] = (
        preprocessing if isinstance(preprocessing, dict) else {}
    )
    transform_errors: list[str] = []
    normalized_transforms: list[dict[str, Any]] = []
    for stage in TRANSFORM_STAGES:
        transform = transform_stages.get(stage)
        if not isinstance(transform, dict):
            transform_errors.append(f"{stage} transform metadata is missing")
            continue
        if transform.get("function") != TRANSFORM_FUNCTION:
            transform_errors.append(
                f"{stage} transform must use {TRANSFORM_FUNCTION}"
            )
        parameters = transform.get("parameters")
        if not isinstance(parameters, dict) or not parameters:
            transform_errors.append(f"{stage} transform parameters are missing")
        elif contract is None:
            transform_errors.append("valid InputContract is required to compare parameters")
        else:
            input_size = parameters.get("input_size")
            if (
                not isinstance(input_size, (list, tuple))
                or tuple(input_size) != contract.model_input_size
            ):
                transform_errors.append(
                    f"{stage} transform input_size does not match the InputContract"
                )
            if parameters.get("aspect_ratio_policy") != contract.aspect_ratio_policy:
                transform_errors.append(
                    f"{stage} transform aspect_ratio_policy does not match the InputContract"
                )
            normalization = Normalization()
            if not _matches_numeric_sequence(
                parameters.get("normalization_mean"), normalization.mean
            ):
                transform_errors.append(f"{stage} ImageNet normalization mean is missing or incorrect")
            if not _matches_numeric_sequence(
                parameters.get("normalization_std"), normalization.std
            ):
                transform_errors.append(f"{stage} ImageNet normalization std is missing or incorrect")
        normalized_transforms.append(transform)
    if len(normalized_transforms) == len(TRANSFORM_STAGES) and not all(
        transform == normalized_transforms[0]
        for transform in normalized_transforms[1:]
    ):
        transform_errors.append(
            "training, validation, and serving transform metadata differ"
        )
    gates.append(
        _gate(
            "j. Shared serving transform",
            not transform_errors,
            "Training, validation, and serving use the same shared transform and parameters."
            if not transform_errors
            else "; ".join(transform_errors),
        )
    )

    try:
        runner = test_runner or _test_suite
        test_exit_code, test_output = runner(repo_root)
        pytest_ok, pytest_reason = _pytest_summary(test_exit_code, test_output)
    except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
        pytest_ok = False
        pytest_reason = f"Unable to run pytest -q: {type(exc).__name__}: {exc}"
        test_output = ""
    gates.append(_gate("k. Full test suite", pytest_ok, pytest_reason))

    contract_report = (
        {
            "source_resolution": list(contract.source_resolution),
            "model_input_size": list(contract.model_input_size),
            "aspect_ratio_policy": contract.aspect_ratio_policy,
            "task": contract.task,
        }
        if contract is not None
        else None
    )
    return {
        "generated_at": generated_at,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_hash_error": hash_error,
        "checkpoint_modified_at": checkpoint_modified,
        "task": task,
        "contract": contract_report,
        "architecture": metadata.get("architecture", metadata.get("model_type")),
        "dataset_versions": sorted(_dataset_versions(metadata)),
        "acquired_on_dates": acquired_dates,
        "internal_report": str(internal_report_path),
        "internal_report_modified_at": _modified_at(internal_report_path),
        "internal_metrics": metrics,
        "external_report": str(external_report_path),
        "external_report_modified_at": _modified_at(external_report_path),
        "external_metrics": external_metrics,
        "manifest_paths": {key: str(value) for key, value in manifest_paths.items()},
        "manifest_dataset_versions": sorted(manifest_versions),
        "commit_hash": _commit_hash(repo_root),
        "pytest_output": test_output,
        "gates": gates,
    }


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Candidate Checkpoint Release Gate",
        "",
        f"- **Task:** `{result['task']}`",
        f"- **Checkpoint:** `{result['checkpoint']}`",
        f"- **Checkpoint SHA-256:** `{result['checkpoint_sha256'] or 'unavailable'}`",
        f"- **Checkpoint modified (UTC):** `{result['checkpoint_modified_at'] or 'unavailable'}`",
        f"- **Internal report modified (UTC):** `{result['internal_report_modified_at'] or 'unavailable'}`",
        f"- **External report modified (UTC):** `{result['external_report_modified_at'] or 'unavailable'}`",
        f"- **Report generated (UTC):** `{result['generated_at']}`",
        f"- **Commit:** `{result['commit_hash']}`",
        f"- **Architecture:** `{result['architecture'] or 'unavailable'}`",
        f"- **Dataset versions:** `{json.dumps(result['dataset_versions'])}`",
        f"- **Manifest acquired_on dates:** `{json.dumps(result['acquired_on_dates'])}`",
        "",
        "## Input contract",
        "",
        "```json",
        json.dumps(result["contract"], indent=2) if result["contract"] else "null",
        "```",
        "",
        "## Gates",
        "",
        "| Gate | Result | Reason |",
        "| --- | --- | --- |",
    ]
    for gate in result["gates"]:
        reason = str(gate["reason"]).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {gate['name']} | **{gate['status']}** | {reason} |")
    lines.extend(
        [
            "",
            "## Internal report metrics",
            "",
            "```json",
            json.dumps(result["internal_metrics"], indent=2, sort_keys=True),
            "```",
            "",
            "## External report metrics",
            "",
            "```json",
            json.dumps(result["external_metrics"], indent=2, sort_keys=True),
            "```",
            "",
            "## Manifests",
            "",
            "```json",
            json.dumps(result["manifest_paths"], indent=2, sort_keys=True),
            "```",
            "",
            f"Dataset versions found in manifests: `{json.dumps(result['manifest_dataset_versions'])}`",
            "",
            "## Test suite",
            "",
            "```text",
            result["pytest_output"].strip() or "No test output captured.",
            "```",
            "",
            "> This is a report-only check. It does not update application configuration, registry mappings, or production checkpoint selection.",
            "",
        ]
    )
    return "\n".join(lines)


def _protected_output(path: Path, repo_root: Path) -> bool:
    protected_roots = (
        repo_root / "data",
        repo_root / "external_datasets",
        repo_root / "experiments",
        repo_root / "evaluation_results",
        repo_root / "manifests_v2",
        repo_root / "migrated_checkpoints",
        repo_root / ".venv",
        repo_root / "jupyter-project" / ".venv",
        repo_root / "notebooks",
    )
    if any(path == root.resolve() or root.resolve() in path.parents for root in protected_roots):
        return True
    return any(
        part.lower() == ".env"
        or any(marker in part.lower() for marker in ("secret", "credential", "password", "token"))
        for part in path.parts
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=sorted(TASKS), required=True)
    parser.add_argument("--internal-report", type=Path, required=True)
    parser.add_argument("--external-report", type=Path, required=True)
    parser.add_argument("--min-external-per-class", type=int, required=True)
    parser.add_argument("--min-balanced-accuracy", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.min_external_per_class < 1:
        parser.error("--min-external-per-class must be at least 1")
    if not 0 <= args.min_balanced_accuracy <= 1:
        parser.error("--min-balanced-accuracy must be between 0 and 1")

    checkpoint_path = args.checkpoint.expanduser().resolve()
    internal_report_path = args.internal_report.expanduser().resolve()
    external_report_path = args.external_report.expanduser().resolve()
    output_path = args.output.expanduser()
    if not output_path.is_absolute():
        output_path = REPO_ROOT / output_path
    output_path = output_path.resolve()
    if output_path in {checkpoint_path, internal_report_path, external_report_path}:
        parser.error("Output must be a new file, separate from the checkpoint and input reports")
    if _protected_output(output_path, REPO_ROOT):
        parser.error(f"Refusing to write a release report under a protected or sensitive path: {output_path}")
    if output_path.exists():
        parser.error(f"Refusing to overwrite existing output: {output_path}")

    result = check_candidate(
        checkpoint_path,
        args.task,
        internal_report_path,
        external_report_path,
        args.min_external_per_class,
        args.min_balanced_accuracy,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_markdown(result), encoding="utf-8")
    failed = [gate for gate in result["gates"] if gate["status"] == "FAIL"]
    print(f"Release-gate report: {output_path}")
    print(f"Result: {'FAIL' if failed else 'PASS'} ({len(failed)} failed gates)")
    for gate in result["gates"]:
        print(f"{gate['status']}: {gate['name']} - {gate['reason']}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
