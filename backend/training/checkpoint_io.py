"""Safe checkpoint serialization and loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


def to_builtin(obj: Any) -> Any:
    """Convert metadata containers and NumPy/0-D torch values to built-in types."""

    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, torch.Tensor):
        if obj.ndim == 0:
            return obj.item()
        return obj
    if isinstance(obj, dict):
        return {str(key): to_builtin(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [to_builtin(value) for value in obj]
    if isinstance(obj, tuple):
        return tuple(to_builtin(value) for value in obj)
    return obj


def save_checkpoint(path: str | Path, model: torch.nn.Module, meta: dict[str, Any]) -> None:
    """Save a state dict and builtin metadata, then verify safe reloadability."""

    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta)
    payload: dict[str, Any] = {
        "model_state": model.state_dict(),
        "meta": to_builtin(meta),
    }
    if "config" in meta:
        payload["config"] = to_builtin(meta["config"])
    for key in ("epoch", "val_metrics"):
        if key in meta:
            payload[key] = to_builtin(meta[key])

    torch.save(payload, checkpoint_path)
    try:
        torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise RuntimeError(
            f"Checkpoint failed safe reload verification: {checkpoint_path}: {exc}"
        ) from exc


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint using the weights-only safe loader."""

    checkpoint_path = Path(path)
    try:
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    except Exception as exc:
        raise ValueError(
            f"Unable to safely load checkpoint {checkpoint_path}: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint {checkpoint_path} does not contain a dictionary")
    return payload


def checkpoint_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    """Return canonical checkpoint metadata, supporting the safe legacy config key."""
    meta = payload.get("meta")
    config = payload.get("config")
    if isinstance(meta, dict):
        nested_config = meta.get("config")
        metadata = nested_config if isinstance(nested_config, dict) else meta
    elif isinstance(config, dict):
        metadata = config
    else:
        raise ValueError("Checkpoint is missing metadata")

    if isinstance(config, dict):
        meta_task = metadata.get("task")
        config_task = config.get("task")
        if meta_task is not None and config_task is not None and meta_task != config_task:
            raise ValueError(
                f"Checkpoint task metadata conflicts: meta.task={meta_task!r}, "
                f"config.task={config_task!r}"
            )
    return dict(metadata)
