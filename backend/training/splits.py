"""Leakage-aware grouped train/validation/test assignment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from backend.training.manifest_schema import GROUP_KEY_QUALITIES, ROLES

SPLIT_WARNING = (
    "group_key_quality is unavailable for at least one row; leakage between "
    "related images cannot be ruled out."
)


def _normalize_ratios(ratios: Sequence[float] | Mapping[str, float]) -> dict[str, float]:
    if isinstance(ratios, Mapping):
        names = ("train", "val", "test")
        if set(ratios) != set(names):
            raise ValueError("ratios mapping must contain train, val, and test")
        values = {name: float(ratios[name]) for name in names}
    else:
        if len(ratios) != 3:
            raise ValueError("ratios must contain train, val, and test values")
        values = dict(zip(("train", "val", "test"), map(float, ratios)))
    if any(value <= 0 for value in values.values()):
        raise ValueError("all train, val, and test ratios must be positive")
    total = sum(values.values())
    return {name: value / total for name, value in values.items()}


def _best_group_holdout(
    positions: np.ndarray,
    groups: np.ndarray,
    fraction: float,
    *,
    seed: int,
    strata: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    candidate_count = 64 if strata is not None else 1
    splitter = GroupShuffleSplit(
        n_splits=candidate_count,
        test_size=fraction,
        random_state=seed,
    )
    x = np.zeros((len(positions), 1), dtype=np.uint8)
    best: tuple[float, np.ndarray, np.ndarray] | None = None
    for keep_local, hold_local in splitter.split(x, groups=groups):
        keep = positions[keep_local]
        hold = positions[hold_local]
        size_error = abs(len(hold) / len(positions) - fraction)
        stratification_error = 0.0
        if strata is not None:
            all_values = strata[positions]
            hold_values = strata[hold]
            for value in pd.unique(all_values):
                whole_rate = float(np.mean(all_values == value))
                hold_rate = float(np.mean(hold_values == value)) if len(hold) else 0.0
                stratification_error += abs(whole_rate - hold_rate)
        score = size_error + stratification_error
        if best is None or score < best[0]:
            best = (score, keep, hold)
    if best is None or len(best[1]) == 0 or len(best[2]) == 0:
        raise ValueError("Grouped split could not produce non-empty partitions")
    return best[1], best[2]


def grouped_split(
    manifest: pd.DataFrame | Sequence[dict[str, Any]] | Path,
    group_col: str,
    ratios: Sequence[float] | Mapping[str, float],
    seed: int,
    stratify_col: str | None = None,
) -> pd.DataFrame:
    """Assign train/val/test roles without splitting any known group."""

    if isinstance(manifest, Path):
        frame = pd.read_csv(manifest)
    elif isinstance(manifest, pd.DataFrame):
        frame = manifest.copy()
    else:
        frame = pd.DataFrame(manifest)
    if frame.empty:
        raise ValueError("manifest must contain at least one row")
    for column in (group_col, "role", "group_key_quality"):
        if column not in frame.columns:
            raise ValueError(f"manifest is missing required column {column!r}")
    if stratify_col is not None and stratify_col not in frame.columns:
        raise ValueError(f"manifest is missing stratification column {stratify_col!r}")

    normalized_ratios = _normalize_ratios(ratios)
    row_roles = frame["role"].astype(str).str.strip().str.lower().to_numpy()
    invalid_roles = sorted(set(row_roles) - ROLES)
    if invalid_roles:
        raise ValueError(f"manifest has invalid roles: {', '.join(invalid_roles)}")
    qualities = frame["group_key_quality"].astype(str).str.strip().str.lower().to_numpy()
    invalid_qualities = sorted(set(qualities) - GROUP_KEY_QUALITIES)
    if invalid_qualities:
        raise ValueError(
            f"manifest has invalid group_key_quality values: {', '.join(invalid_qualities)}"
        )

    unavailable_found = bool(np.any(qualities == "unavailable"))
    group_tokens: list[tuple[str, str | int]] = []
    for position, (value, quality) in enumerate(
        zip(frame[group_col].tolist(), qualities)
    ):
        empty = pd.isna(value) or not str(value).strip()
        if empty and quality == "real":
            raise ValueError(
                f"row {position} has group_key_quality=real but an empty {group_col!r}"
            )
        if empty or (group_col == "group_key" and quality == "unavailable"):
            group_tokens.append(("unavailable-row", position))
        else:
            group_tokens.append(("known-group", str(value).strip()))

    token_to_id: dict[tuple[str, str | int], int] = {}
    group_ids = np.asarray(
        [
            token_to_id.setdefault(token, len(token_to_id))
            for token in group_tokens
        ],
        dtype=np.int64,
    )
    external_groups = {
        group_tokens[index]
        for index, role in enumerate(row_roles)
        if role == "external" and group_tokens[index][0] == "known-group"
    }
    conflicting_external = {
        group_tokens[index][1]
        for index, role in enumerate(row_roles)
        if role != "external" and group_tokens[index] in external_groups
    }
    if conflicting_external:
        raise ValueError(
            "Known group_key values occur in both external and non-external rows: "
            + ", ".join(sorted(map(str, conflicting_external)))
        )

    eligible = np.flatnonzero(row_roles != "external")
    eligible_groups = group_ids[eligible]
    unique_groups = np.unique(eligible_groups)
    if len(unique_groups) < 3:
        raise ValueError("At least three distinct groups are required for three splits")
    strata = (
        frame[stratify_col].to_numpy(dtype=object)
        if stratify_col is not None
        else None
    )
    train_val_positions, test_positions = _best_group_holdout(
        eligible,
        eligible_groups,
        normalized_ratios["test"],
        seed=seed,
        strata=strata,
    )
    train_positions, val_positions = _best_group_holdout(
        train_val_positions,
        group_ids[train_val_positions],
        normalized_ratios["val"]
        / (normalized_ratios["train"] + normalized_ratios["val"]),
        seed=seed + 1,
        strata=strata,
    )

    assigned = row_roles.copy()
    assigned[train_positions] = "train"
    assigned[val_positions] = "val"
    assigned[test_positions] = "test"
    result = frame.copy()
    result["role"] = assigned
    result["split_warning"] = SPLIT_WARNING if unavailable_found else ""
    if unavailable_found:
        print(SPLIT_WARNING)

    for token in set(group_tokens):
        roles_for_group = {
            assigned[index]
            for index, row_token in enumerate(group_tokens)
            if row_token == token
        }
        if len(roles_for_group) > 1:
            raise RuntimeError(
                f"Grouped split assigned group {token[1]!r} to multiple roles"
            )
    return result
