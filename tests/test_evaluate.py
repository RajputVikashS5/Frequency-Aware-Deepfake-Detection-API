import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from backend.app.input_contract import InputContract
from backend.training import evaluate as evaluate_module
from backend.training.metrics import (
    bootstrap_confidence_intervals,
    compute_metrics,
    roc_auc,
)
from backend.training.rgb_baseline import ManifestRow


def test_bootstrap_intervals_are_bounded_and_reproducible():
    labels = np.array([0, 0, 1, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.7])

    first = evaluate_module.bootstrap_intervals(
        labels, scores, threshold=0.5, seed=7, iterations=100
    )
    second = evaluate_module.bootstrap_intervals(
        labels, scores, threshold=0.5, seed=7, iterations=100
    )

    assert first == second
    assert set(first) >= {"accuracy", "balanced_accuracy", "roc_auc"}
    for interval in first.values():
        assert 0.0 <= interval["lower_95"] <= interval["upper_95"] <= 1.0


def test_perfectly_separable_scores_have_auc_one():
    metrics = compute_metrics(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5
    )

    assert metrics["roc_auc"] == 1.0
    assert metrics["balanced_accuracy"] == 1.0
    assert metrics["pr_auc"] == 1.0


def test_random_scores_have_uncertain_auc_on_small_sample():
    labels = np.array([0] * 10 + [1] * 10)
    scores = np.random.default_rng(11).random(20)

    auc = roc_auc(labels, scores)
    intervals = bootstrap_confidence_intervals(labels, scores, 0.5)

    assert 0.3 <= auc <= 0.7
    assert intervals["roc_auc"]["upper_95"] - intervals["roc_auc"]["lower_95"] > 0.3


def _manifest_row(path: Path, label: int, split: str, index: int) -> ManifestRow:
    image_path = path / f"{split}-{index}.png"
    Image.new("RGB", (4, 4), (index * 30, index * 20, index * 10)).save(image_path)
    return ManifestRow(str(image_path), label, "fake" if label else "real", f"{split}-{index}", split)


def test_evaluate_fits_baseline_on_train_and_warns_on_inverted_test_scores(
    tmp_path, monkeypatch
):
    train_rows = [
        _manifest_row(tmp_path, label, "train", index)
        for index, label in enumerate([0, 1, 0, 1])
    ]
    test_rows = [
        _manifest_row(tmp_path, label, "test", index)
        for index, label in enumerate([0, 1])
    ]
    captured: dict[str, np.ndarray] = {}

    class Baseline:
        def __init__(self, random_state):
            assert random_state == 42

        def fit(self, features, labels):
            captured["train_features"] = np.asarray(features)
            captured["train_labels"] = np.asarray(labels)
            return self

        def predict_proba(self, features):
            captured["baseline_test_features"] = np.asarray(features)
            return np.asarray([[0.1, 0.9], [0.9, 0.1]])

    monkeypatch.setattr(evaluate_module, "LogisticRegression", Baseline)
    monkeypatch.setattr(
        evaluate_module,
        "read_manifest",
        lambda path, split: train_rows if split == "train" else test_rows,
    )
    contract = InputContract((32, 32), (224, 224), "ai_generated_vs_real")
    monkeypatch.setattr(
        evaluate_module, "_load_model", lambda model_name, checkpoint: (object(), contract)
    )
    monkeypatch.setattr(
        evaluate_module,
        "select_threshold",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("evaluate must not select a threshold")
        ),
    )

    def inverted_scores(model_name, model, rows, **kwargs):
        assert rows == test_rows
        return np.asarray([0, 1]), np.asarray([0.9, 0.1])

    monkeypatch.setattr(evaluate_module, "_scores", inverted_scores)
    report = evaluate_module.evaluate(
        "rgb",
        tmp_path / "checkpoint.pt",
        tmp_path,
        threshold=0.95,
    )

    assert captured["train_features"].shape[0] == len(train_rows)
    assert captured["train_labels"].tolist() == [0, 1, 0, 1]
    assert captured["baseline_test_features"].shape[0] == len(test_rows)
    assert report["metrics"]["roc_auc"] == 0.0
    assert "labels or score direction may be inverted" in report["score_direction_warning"]
    assert report["score_semantics"] == (
        "scores are P(label_name == 'fake'); numeric label 1 means fake"
    )
    assert report["threshold"] == 0.95
    assert report["trivial_baseline"]["fit_split"] == "train"
    assert report["trivial_baseline"]["fit_count"] == len(train_rows)
    assert report["metrics"]["accuracy"] == 0.5
    assert report["metrics"]["balanced_accuracy"] == 0.5


def test_main_selects_threshold_from_validation_and_writes_requested_output(
    tmp_path, monkeypatch, capsys
):
    validation_rows = [
        ManifestRow("unused", label, "fake" if label else "real", str(index), "val")
        for index, label in enumerate([0, 0, 1, 1])
    ]
    selected: dict[str, object] = {}
    monkeypatch.setattr(
        evaluate_module,
        "read_manifest",
        lambda path, split: validation_rows,
    )
    contract = InputContract((32, 32), (224, 224), "ai_generated_vs_real")
    monkeypatch.setattr(
        evaluate_module, "_load_model", lambda model_name, checkpoint: (object(), contract)
    )

    def validation_scores(model_name, model, rows, **kwargs):
        assert rows == validation_rows
        return np.asarray([0, 0, 1, 1]), np.asarray([0.3, 0.4, 0.6, 0.7])

    monkeypatch.setattr(evaluate_module, "_scores", validation_scores)

    def fake_evaluate(*args, **kwargs):
        selected.update(kwargs)
        return {"threshold": kwargs["threshold"]}

    monkeypatch.setattr(evaluate_module, "evaluate", fake_evaluate)
    output = tmp_path / "evaluation.json"

    result = evaluate_module.main([
        "--eval-only",
        "--model", "rgb",
        "--task", "ai_generated_vs_real",
        "--checkpoint", str(tmp_path / "checkpoint.pt"),
        "--manifest-dir", str(tmp_path),
        "--output", str(output),
    ])

    assert result == 0
    assert selected["threshold"] == 0.6
    assert selected["threshold_source"] == "validation split: balanced_accuracy"
    assert selected["task"] == "ai_generated_vs_real"
    assert json.loads(output.read_text(encoding="utf-8")) == {"threshold": 0.6}
    assert '"threshold": 0.6' in capsys.readouterr().out


def test_evaluation_rejects_mixed_task_rows_with_counts(tmp_path):
    rows = [
        SimpleNamespace(task="ai_generated_vs_real"),
        SimpleNamespace(task="face_manipulation"),
        SimpleNamespace(task="face_manipulation"),
    ]

    with pytest.raises(
        ValueError,
        match=r"mixed task values.*ai_generated_vs_real.*face_manipulation",
    ):
        evaluate_module._validate_task_rows(
            rows,
            expected_task="face_manipulation",
            manifest_path=tmp_path / "manifests",
        )


def test_group_reader_reports_missing_columns_without_writing_manifest(tmp_path):
    manifest_path = tmp_path / "test.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "dataset"])
        writer.writeheader()
        writer.writerows([{"path": "a.png", "dataset": "one"}, {"path": "b.png", "dataset": "two"}])
    original = manifest_path.read_bytes()

    values, missing = evaluate_module._read_group_values(
        manifest_path, ["dataset", "generator"], expected_rows=2
    )

    assert values == {"dataset": ["one", "two"]}
    assert missing == ["generator"]
    assert manifest_path.read_bytes() == original


def test_per_group_metrics_are_computed_for_each_value():
    grouped = evaluate_module._per_group_metrics(
        np.asarray([0, 1, 0, 1]),
        np.asarray([0.1, 0.9, 0.9, 0.1]),
        {"dataset": ["a", "a", "b", "b"]},
        0.5,
    )

    assert grouped["dataset"]["a"]["roc_auc"] == 1.0
    assert grouped["dataset"]["b"]["roc_auc"] == 0.0


def test_main_refuses_to_overwrite_without_force(tmp_path, monkeypatch):
    output = tmp_path / "existing.json"
    output.write_text("unchanged", encoding="utf-8")
    monkeypatch.setattr(
        evaluate_module,
        "read_manifest",
        lambda *args: (_ for _ in ()).throw(AssertionError("evaluation should not start")),
    )

    try:
        evaluate_module.main([
            "--eval-only",
            "--model", "rgb",
            "--task", "ai_generated_vs_real",
            "--checkpoint", str(tmp_path / "checkpoint.pt"),
            "--manifest-dir", str(tmp_path),
            "--output", str(output),
        ])
    except FileExistsError as exc:
        assert "--force" in str(exc)
    else:
        raise AssertionError("an existing output must not be overwritten")
    assert output.read_text(encoding="utf-8") == "unchanged"


def test_main_force_replaces_requested_output(tmp_path, monkeypatch, capsys):
    output = tmp_path / "existing.json"
    output.write_text("old report", encoding="utf-8")
    validation_rows = [
        ManifestRow("unused", label, "fake" if label else "real", str(index), "val")
        for index, label in enumerate([0, 1])
    ]
    monkeypatch.setattr(
        evaluate_module, "read_manifest", lambda path, split: validation_rows
    )
    contract = InputContract((32, 32), (224, 224), "ai_generated_vs_real")
    monkeypatch.setattr(
        evaluate_module, "_load_model", lambda model_name, checkpoint: (object(), contract)
    )
    monkeypatch.setattr(
        evaluate_module,
        "_scores",
        lambda *args, **kwargs: (np.asarray([0, 1]), np.asarray([0.1, 0.9])),
    )
    monkeypatch.setattr(
        evaluate_module, "evaluate", lambda *args, **kwargs: {"complete": True}
    )

    assert evaluate_module.main([
        "--eval-only",
        "--model", "rgb",
        "--task", "ai_generated_vs_real",
        "--checkpoint", str(tmp_path / "checkpoint.pt"),
        "--manifest-dir", str(tmp_path),
        "--output", str(output),
        "--force",
    ]) == 0

    assert json.loads(output.read_text(encoding="utf-8")) == {"complete": True}
    capsys.readouterr()
