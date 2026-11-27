"""Binary classification metrics for real=0 and fake=1 scores."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    precision_score,
    precision_recall_curve,
    recall_score,
    roc_auc_score,
)


def _validated_inputs(
    labels: Any,
    scores: Any,
    threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    labels_array = np.asarray(labels)
    scores_array = np.asarray(scores, dtype=np.float64)
    if labels_array.ndim != 1 or scores_array.ndim != 1:
        raise ValueError("labels and scores must be one-dimensional")
    if labels_array.size == 0 or labels_array.size != scores_array.size:
        raise ValueError("labels and scores must have the same non-zero length")
    if not np.isin(labels_array, (0, 1)).all():
        raise ValueError("labels must use 0=real and 1=fake")
    if not np.isfinite(scores_array).all() or np.any(scores_array < 0) or np.any(scores_array > 1):
        raise ValueError("scores must be finite probabilities between 0 and 1")
    if threshold is not None and (
        not np.isfinite(threshold) or threshold < 0 or threshold > 1
    ):
        raise ValueError("threshold must be a probability between 0 and 1")
    return labels_array.astype(int), scores_array


def _predictions(labels: Any, scores: Any, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    labels_array, scores_array = _validated_inputs(labels, scores, threshold)
    return labels_array, (scores_array >= threshold).astype(int)


def confusion_matrix(labels: Any, scores: Any, threshold: float) -> list[list[int]]:
    labels_array, predictions = _predictions(labels, scores, threshold)
    true_negative = int(np.sum((labels_array == 0) & (predictions == 0)))
    false_positive = int(np.sum((labels_array == 0) & (predictions == 1)))
    false_negative = int(np.sum((labels_array == 1) & (predictions == 0)))
    true_positive = int(np.sum((labels_array == 1) & (predictions == 1)))
    return [[true_negative, false_positive], [false_negative, true_positive]]


def accuracy(labels: Any, scores: Any, threshold: float) -> float:
    labels_array, predictions = _predictions(labels, scores, threshold)
    return float(accuracy_score(labels_array, predictions))


def balanced_accuracy(labels: Any, scores: Any, threshold: float) -> float | None:
    labels_array, predictions = _predictions(labels, scores, threshold)
    if np.unique(labels_array).size < 2:
        return None
    return float(balanced_accuracy_score(labels_array, predictions))


def precision(labels: Any, scores: Any, threshold: float) -> float:
    labels_array, predictions = _predictions(labels, scores, threshold)
    return float(precision_score(labels_array, predictions, zero_division=0))


def recall(labels: Any, scores: Any, threshold: float) -> float:
    labels_array, predictions = _predictions(labels, scores, threshold)
    return float(recall_score(labels_array, predictions, zero_division=0))


def f1(labels: Any, scores: Any, threshold: float) -> float:
    labels_array, predictions = _predictions(labels, scores, threshold)
    return float(f1_score(labels_array, predictions, zero_division=0))


def roc_auc(labels: Any, scores: Any) -> float | None:
    labels_array, scores_array = _validated_inputs(labels, scores)
    if np.unique(labels_array).size < 2:
        return None
    return float(roc_auc_score(labels_array, scores_array))


def pr_auc(labels: Any, scores: Any) -> float | None:
    labels_array, scores_array = _validated_inputs(labels, scores)
    if np.unique(labels_array).size < 2:
        return None
    precision_values, recall_values, _ = precision_recall_curve(
        labels_array, scores_array
    )
    return float(auc(recall_values, precision_values))


def brier_score(labels: Any, scores: Any) -> float:
    labels_array, scores_array = _validated_inputs(labels, scores)
    return float(brier_score_loss(labels_array, scores_array))


def expected_calibration_error(
    labels: Any,
    scores: Any,
    *,
    bins: int = 10,
) -> float:
    if bins < 1:
        raise ValueError("bins must be a positive integer")
    labels_array, scores_array = _validated_inputs(labels, scores)
    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    bin_indices = np.minimum(np.digitize(scores_array, bin_edges[1:-1]), bins - 1)
    error = 0.0
    for bin_index in range(bins):
        mask = bin_indices == bin_index
        if mask.any():
            error += float(mask.mean()) * abs(
                float(scores_array[mask].mean()) - float(labels_array[mask].mean())
            )
    return float(error)


def compute_metrics(
    labels: Any,
    scores: Any,
    threshold: float,
) -> dict[str, Any]:
    labels_array, scores_array = _validated_inputs(labels, scores, threshold)
    return {
        "accuracy": accuracy(labels_array, scores_array, threshold),
        "balanced_accuracy": balanced_accuracy(labels_array, scores_array, threshold),
        "precision": precision(labels_array, scores_array, threshold),
        "recall": recall(labels_array, scores_array, threshold),
        "f1": f1(labels_array, scores_array, threshold),
        "roc_auc": roc_auc(labels_array, scores_array),
        "pr_auc": pr_auc(labels_array, scores_array),
        "brier_score": brier_score(labels_array, scores_array),
        "expected_calibration_error": expected_calibration_error(
            labels_array, scores_array
        ),
        "confusion_matrix": confusion_matrix(labels_array, scores_array, threshold),
    }


def bootstrap_confidence_intervals(
    labels: Any,
    scores: Any,
    threshold: float,
    *,
    resamples: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float | None]]:
    if resamples < 1:
        raise ValueError("resamples must be positive")
    labels_array, scores_array = _validated_inputs(labels, scores, threshold)
    names = (
        "accuracy",
        "balanced_accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
    )
    values: dict[str, list[float]] = {name: [] for name in names}
    rng = np.random.default_rng(seed)
    for _ in range(resamples):
        indexes = rng.integers(0, labels_array.size, size=labels_array.size)
        sample_labels = labels_array[indexes]
        sample_scores = scores_array[indexes]
        predictions = (sample_scores >= threshold).astype(int)
        metrics = {
            "accuracy": float(accuracy_score(sample_labels, predictions)),
            "balanced_accuracy": (
                float(balanced_accuracy_score(sample_labels, predictions))
                if np.unique(sample_labels).size == 2
                else None
            ),
            "precision": float(
                precision_score(sample_labels, predictions, zero_division=0)
            ),
            "recall": float(recall_score(sample_labels, predictions, zero_division=0)),
            "f1": float(f1_score(sample_labels, predictions, zero_division=0)),
            "roc_auc": (
                float(roc_auc_score(sample_labels, sample_scores))
                if np.unique(sample_labels).size == 2
                else None
            ),
        }
        for name in names:
            if metrics[name] is not None:
                values[name].append(float(metrics[name]))
    intervals: dict[str, dict[str, float | None]] = {}
    for name, samples in values.items():
        intervals[name] = {
            "lower_95": float(np.percentile(samples, 2.5)) if samples else None,
            "upper_95": float(np.percentile(samples, 97.5)) if samples else None,
        }
    return intervals


def select_threshold(
    val_labels: Any,
    val_scores: Any,
    rule: str = "balanced_accuracy",
) -> float:
    labels_array, scores_array = _validated_inputs(val_labels, val_scores)
    if np.unique(labels_array).size < 2:
        raise ValueError("validation data must contain both labels to select a threshold")
    if rule != "balanced_accuracy":
        raise ValueError(f"Unsupported threshold-selection rule: {rule}")

    candidates = np.unique(np.concatenate(([0.0, 1.0], scores_array)))
    best_threshold = 0.5
    best_key = (-np.inf, -np.inf, -np.inf)
    for candidate in candidates:
        score = balanced_accuracy(labels_array, scores_array, float(candidate))
        if score is None:
            raise ValueError("validation data must contain both labels to select a threshold")
        key = (score, -abs(float(candidate) - 0.5), -float(candidate))
        if key > best_key:
            best_key = key
            best_threshold = float(candidate)
    return best_threshold
