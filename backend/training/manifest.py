"""Shared dataset-manifest label validation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

LABEL_MAP = {"real": 0, "fake": 1}


def validate_row(row: Mapping[str, Any], line_no: int) -> tuple[str, int]:
    """Normalize and validate a manifest row's label mapping."""

    file_name = str(row.get("__file__", "<manifest>"))
    raw_name = row.get("label_name")
    label_name = str(raw_name).strip().lower() if raw_name is not None else ""
    if label_name not in LABEL_MAP:
        raise ValueError(
            f"{file_name}:line {line_no}: unknown label_name={raw_name!r}; "
            f"expected one of {sorted(LABEL_MAP)}"
        )

    raw_label = row.get("label")
    try:
        label = int(raw_label)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{file_name}:line {line_no}: invalid label={raw_label!r}; "
            "expected integer 0 or 1"
        ) from exc
    if label not in (0, 1):
        raise ValueError(
            f"{file_name}:line {line_no}: invalid label={raw_label!r}; "
            "expected 0 or 1"
        )

    expected_label = LABEL_MAP[label_name]
    if expected_label != label:
        raise ValueError(
            f"{file_name}:line {line_no}: contradictory label mapping "
            f"label_name={label_name!r}, label={label}; "
            f"expected {label_name!r}={expected_label}"
        )
    return label_name, label
