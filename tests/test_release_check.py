import csv
import json
from pathlib import Path

import pytest
import torch

from backend.training.checkpoint_io import save_checkpoint
from backend.training.manifest_schema import REQUIRED_COLUMNS, OPTIONAL_COLUMNS
from scripts import release_check


TASK = "face_manipulation"
TRANSFORM = {
    "function": release_check.TRANSFORM_FUNCTION,
    "parameters": {
        "input_size": [224, 224],
        "aspect_ratio_policy": "shorter_side_center_crop",
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
    },
}


def _write_manifest(directory: Path, role: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{role}.csv"
    fields = [*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label_name, label in (("real", 0), ("fake", 1)):
            writer.writerow(
                {
                    "path": f"{role}-{label_name}.png",
                    "label": label,
                    "label_name": label_name,
                    "task": TASK,
                    "dataset": "synthetic",
                    "dataset_version": "v1",
                    "source": "synthetic test fixture",
                    "access_terms": "synthetic",
                    "acquired_on": "2026-01-01",
                    "role": role,
                    "group_key": f"{role}-{label_name}",
                    "group_key_quality": "real",
                    "width": 224,
                    "height": 224,
                    "format": "PNG",
                    "sha256": f"{role}{label}".ljust(64, "0"),
                    "generator_or_method": "synthetic",
                    "compression_note": "none",
                }
            )
    return path


def _report(*, external: bool = False) -> dict:
    report = {
        "task": TASK,
        "manifest_dir": "",
        "metrics": {
            "accuracy": 1.0,
            "balanced_accuracy": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "f1": 1.0,
            "roc_auc": 1.0,
            "pr_auc": 1.0,
            "brier_score": 0.01,
            "expected_calibration_error": 0.01,
            "confusion_matrix": [[2, 0], [0, 2]],
        },
        "class_counts": {"0": 2, "1": 2},
        "bootstrap_95": {
            metric: {"lower_95": 0.9, "upper_95": 1.0}
            for metric in ("accuracy", "balanced_accuracy", "roc_auc")
        },
        "score_direction_warning": None,
    }
    if not external:
        report["per_group_metrics"] = {
            column: {} for column in release_check.GROUP_COLUMNS
        }
        report["trivial_baseline"] = {
            "accuracy": 0.75,
            "fit_split": "train",
            "fit_count": 4,
        }
    return report


def _make_candidate_files(tmp_path: Path) -> dict[str, Path]:
    manifest_dir = tmp_path / "manifests"
    for role in ("train", "val", "test"):
        _write_manifest(manifest_dir, role)

    metadata = {
        "architecture": "resnet18",
        "preprocessing": {
            stage: TRANSFORM for stage in release_check.TRANSFORM_STAGES
        },
        "label_map": {"real": 0, "fake": 1},
        "dataset_versions": {"synthetic": "v1"},
        "seed": 11,
        "threshold": 0.5,
        "threshold_source": "validation split: balanced_accuracy",
        "source_resolution": [224, 224],
        "model_input_size": [224, 224],
        "aspect_ratio_policy": "shorter_side_center_crop",
        "task": TASK,
        "manifest_dir": str(manifest_dir),
    }
    checkpoint = tmp_path / "candidate.pt"
    save_checkpoint(checkpoint, torch.nn.Linear(2, 1), metadata)

    internal = _report()
    internal["manifest_dir"] = str(manifest_dir)
    internal_path = tmp_path / "internal.json"
    internal_path.write_text(json.dumps(internal), encoding="utf-8")
    external_path = tmp_path / "external.json"
    external_path.write_text(json.dumps(_report(external=True)), encoding="utf-8")
    return {
        "checkpoint": checkpoint,
        "internal": internal_path,
        "external": external_path,
        "manifest_dir": manifest_dir,
    }


def _run_check(files: dict[str, Path], *, test_result=(0, "8 passed in 1.0s")):
    return release_check.check_candidate(
        files["checkpoint"],
        TASK,
        files["internal"],
        files["external"],
        2,
        0.8,
        test_runner=lambda _: test_result,
    )


def _gate_status(result: dict, gate_name: str) -> str:
    return next(gate["status"] for gate in result["gates"] if gate["name"] == gate_name)


def _load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_report(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value), encoding="utf-8")


def test_all_release_gates_pass_for_complete_synthetic_candidate(tmp_path, monkeypatch):
    files = _make_candidate_files(tmp_path)
    monkeypatch.setattr(release_check, "_commit_hash", lambda _: "test-commit")

    result = _run_check(files)

    assert all(gate["status"] == "PASS" for gate in result["gates"])
    assert len(result["checkpoint_sha256"]) == 64
    assert result["contract"]["task"] == TASK
    assert result["acquired_on_dates"] == ["2026-01-01"]


@pytest.mark.parametrize(
    ("broken_gate", "mutation"),
    [
        ("a. Safe load", "unsafe_checkpoint"),
        ("b. Metadata complete", "missing_seed"),
        ("c. Label map", "wrong_label_map"),
        ("d. Threshold provenance", "missing_threshold_source"),
        ("e. Training manifests", "external_training_row"),
        ("f. Internal report", "missing_internal_metric"),
        ("g. External report", "insufficient_external_class"),
        ("h. Per-group breakdown", "missing_group_breakdown"),
        ("i. Training-only baseline", "baseline_fit_on_test"),
        ("j. Shared serving transform", "different_serving_transform"),
        ("k. Full test suite", "pytest_failure"),
    ],
)
def test_each_release_gate_fails_when_its_condition_is_broken(
    tmp_path, monkeypatch, broken_gate, mutation
):
    files = _make_candidate_files(tmp_path)
    if mutation == "unsafe_checkpoint":
        files["checkpoint"].write_bytes(b"not a safe checkpoint")
    elif mutation == "missing_seed":
        payload = release_check.load_checkpoint(files["checkpoint"])
        payload["meta"].pop("seed")
        save_checkpoint(
            files["checkpoint"], torch.nn.Linear(2, 1), payload["meta"]
        )
    elif mutation == "wrong_label_map":
        report = _load_report(files["internal"])
        payload = release_check.load_checkpoint(files["checkpoint"])
        payload["meta"]["label_map"] = {"real": 1, "fake": 0}
        save_checkpoint(
            files["checkpoint"], torch.nn.Linear(2, 1), payload["meta"]
        )
        _write_report(files["internal"], report)
    elif mutation == "missing_threshold_source":
        payload = release_check.load_checkpoint(files["checkpoint"])
        payload["meta"].pop("threshold_source")
        save_checkpoint(
            files["checkpoint"], torch.nn.Linear(2, 1), payload["meta"]
        )
    elif mutation == "external_training_row":
        path = files["manifest_dir"] / "train.csv"
        with path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        rows[0]["role"] = "external"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    elif mutation == "missing_internal_metric":
        report = _load_report(files["internal"])
        report["metrics"].pop("f1")
        _write_report(files["internal"], report)
    elif mutation == "insufficient_external_class":
        report = _load_report(files["external"])
        report["class_counts"]["0"] = 1
        _write_report(files["external"], report)
    elif mutation == "missing_group_breakdown":
        report = _load_report(files["internal"])
        report["per_group_metrics"].pop("width")
        _write_report(files["internal"], report)
    elif mutation == "baseline_fit_on_test":
        report = _load_report(files["internal"])
        report["trivial_baseline"]["fit_split"] = "test"
        _write_report(files["internal"], report)
    elif mutation == "different_serving_transform":
        payload = release_check.load_checkpoint(files["checkpoint"])
        payload["meta"]["preprocessing"]["serving"]["parameters"] = {
            "input_size": [448, 448]
        }
        save_checkpoint(
            files["checkpoint"], torch.nn.Linear(2, 1), payload["meta"]
        )

    monkeypatch.setattr(release_check, "_commit_hash", lambda _: "test-commit")
    test_result = (
        (1, "1 failed, 7 passed in 1.0s")
        if mutation == "pytest_failure"
        else (0, "8 passed in 1.0s")
    )

    result = _run_check(files, test_result=test_result)

    assert _gate_status(result, broken_gate) == "FAIL"


def test_external_gate_fails_when_balanced_accuracy_bound_is_too_low(tmp_path):
    files = _make_candidate_files(tmp_path)
    report = _load_report(files["external"])
    report["bootstrap_95"]["balanced_accuracy"]["lower_95"] = 0.79
    _write_report(files["external"], report)

    result = _run_check(files)

    assert _gate_status(result, "g. External report") == "FAIL"


def test_external_gate_rejects_reusing_the_internal_report(tmp_path):
    files = _make_candidate_files(tmp_path)

    result = release_check.check_candidate(
        files["checkpoint"],
        TASK,
        files["internal"],
        files["internal"],
        2,
        0.8,
        test_runner=lambda _: (0, "8 passed in 1.0s"),
    )

    assert _gate_status(result, "g. External report") == "FAIL"


def test_shared_transform_gate_rejects_malformed_input_size(tmp_path):
    files = _make_candidate_files(tmp_path)
    payload = release_check.load_checkpoint(files["checkpoint"])
    payload["meta"]["preprocessing"]["serving"]["parameters"]["input_size"] = 224
    save_checkpoint(files["checkpoint"], torch.nn.Linear(2, 1), payload["meta"])

    result = _run_check(files)
    gate = next(
        gate for gate in result["gates"] if gate["name"] == "j. Shared serving transform"
    )

    assert gate["status"] == "FAIL"
    assert "input_size" in gate["reason"]


def test_main_writes_markdown_report_without_changing_checkpoint_selection(
    tmp_path, monkeypatch, capsys
):
    files = _make_candidate_files(tmp_path)
    output = tmp_path / "release-report.md"
    monkeypatch.setattr(release_check, "_test_suite", lambda _: (0, "8 passed in 1.0s"))
    monkeypatch.setattr(release_check, "_commit_hash", lambda _: "test-commit")

    exit_code = release_check.main(
        [
            "--checkpoint",
            str(files["checkpoint"]),
            "--task",
            TASK,
            "--internal-report",
            str(files["internal"]),
            "--external-report",
            str(files["external"]),
            "--min-external-per-class",
            "2",
            "--min-balanced-accuracy",
            "0.8",
            "--output",
            str(output),
        ]
    )

    report_text = output.read_text(encoding="utf-8")
    assert exit_code == 0
    assert "Checkpoint SHA-256" in report_text
    assert "test-commit" in report_text
    assert "report-only" in report_text
    assert "Result: PASS" in capsys.readouterr().out


def test_cli_writes_markdown_report_and_returns_failure_status(
    tmp_path, monkeypatch
):
    files = _make_candidate_files(tmp_path)
    output = tmp_path / "release-report.md"
    monkeypatch.setattr(release_check, "_commit_hash", lambda _: "test-commit")
    monkeypatch.setattr(
        release_check, "_test_suite", lambda _: (1, "1 failed, 7 passed in 1.0s")
    )

    exit_code = release_check.main(
        [
            "--checkpoint",
            str(files["checkpoint"]),
            "--task",
            TASK,
            "--internal-report",
            str(files["internal"]),
            "--external-report",
            str(files["external"]),
            "--min-external-per-class",
            "2",
            "--min-balanced-accuracy",
            "0.8",
            "--output",
            str(output),
        ]
    )

    content = output.read_text(encoding="utf-8")
    assert exit_code == 1
    assert "Candidate Checkpoint Release Gate" in content
    assert "Checkpoint SHA-256" in content
    assert "test-commit" in content
    assert "k. Full test suite" in content
    assert "does not update application configuration" in content
