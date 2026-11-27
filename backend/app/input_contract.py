"""Checkpoint-bound source and model input resolution contract."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL_INPUT_SIZE = (224, 224)
# Provisional domain allowance; choose this factor using validation data.
DOMAIN_SIDE_FACTOR = 4


def parse_image_size(value: Any, *, field_name: str) -> tuple[int, int]:
    """Parse dimensions into the tensor convention (height, width)."""
    if isinstance(value, int):
        size = (value, value)
    elif isinstance(value, str):
        match = re.fullmatch(r"\s*(\d+)\s*[xX]\s*(\d+)\s*", value)
        if match:
            size = (int(match.group(2)), int(match.group(1)))
        elif value.strip().isdigit():
            number = int(value.strip())
            size = (number, number)
        else:
            raise ValueError(f"{field_name} must be an integer or WIDTHxHEIGHT")
    elif isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            size = (int(value[0]), int(value[1]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{field_name} must contain two integer dimensions") from exc
    else:
        raise ValueError(f"{field_name} must be an integer or WIDTHxHEIGHT")
    if any(dimension <= 0 for dimension in size):
        raise ValueError(f"{field_name} dimensions must be positive")
    return size


@dataclass(frozen=True)
class InputContract:
    source_resolution: tuple[int, int]
    model_input_size: tuple[int, int]
    task: str
    aspect_ratio_policy: str = "stretch"

    def __post_init__(self) -> None:
        if not self.task:
            raise ValueError("InputContract task is required")
        if self.aspect_ratio_policy not in {
            "stretch",
            "shorter_side_center_crop",
        }:
            raise ValueError(
                f"Unsupported aspect_ratio_policy: {self.aspect_ratio_policy!r}"
            )

    @classmethod
    def from_meta(cls, meta: dict[str, Any]) -> "InputContract":
        if "source_resolution" not in meta:
            raise ValueError("Checkpoint metadata is missing required source_resolution")
        if "model_input_size" not in meta:
            raise ValueError("Checkpoint metadata is missing required model_input_size")
        if not meta.get("task"):
            raise ValueError("Checkpoint metadata is missing required task")
        return cls(
            source_resolution=parse_image_size(
                meta["source_resolution"], field_name="source_resolution"
            ),
            model_input_size=parse_image_size(
                meta["model_input_size"], field_name="model_input_size"
            ),
            task=str(meta["task"]),
            aspect_ratio_policy=str(meta.get("aspect_ratio_policy", "stretch")),
        )

    @classmethod
    def for_training(
        cls,
        manifest_dir: Path,
        *,
        source_resolution: Any = None,
        model_input_size: Any = DEFAULT_MODEL_INPUT_SIZE,
        task: str,
        aspect_ratio_policy: str = "stretch",
    ) -> "InputContract":
        resolution = source_resolution
        if resolution is None:
            card_paths = (
                manifest_dir / "dataset-card.json",
                manifest_dir / "training-source" / "dataset-card.json",
            )
            card_path = next((path for path in card_paths if path.is_file()), None)
            if card_path is None:
                raise ValueError(
                    "source_resolution is required; provide it with --source-resolution "
                    "or add it to the dataset card"
                )
            try:
                card = json.loads(card_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Unable to read dataset card {card_path}: {exc}") from exc
            resolution = card.get("source_resolution", card.get("image_dimensions"))
            if resolution is None:
                raise ValueError(
                    f"Dataset card {card_path} is missing source_resolution or image_dimensions; "
                    "provide --source-resolution"
                )
        return cls(
            source_resolution=parse_image_size(resolution, field_name="source_resolution"),
            model_input_size=parse_image_size(
                model_input_size, field_name="model_input_size"
            ),
            task=task,
            aspect_ratio_policy=aspect_ratio_policy,
        )

    def in_domain(self, width: int, height: int) -> bool:
        if width <= 0 or height <= 0:
            raise ValueError("upload dimensions must be positive")
        return min(width, height) <= min(self.source_resolution) * DOMAIN_SIDE_FACTOR

    def warning(self, width: int, height: int) -> str | None:
        if self.in_domain(width, height):
            return None
        return (
            f"Upload {width}x{height} is outside the input domain for source resolution "
            f"{self.source_resolution[1]}x{self.source_resolution[0]} and model input "
            f"{self.model_input_size[1]}x{self.model_input_size[0]}; "
            "the result is inconclusive."
        )
