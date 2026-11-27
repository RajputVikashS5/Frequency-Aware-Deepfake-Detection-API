#!/usr/bin/env python3
"""Convert a trusted checkpoint to a safely reloadable migrated checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_repo_root = str(Path(__file__).resolve().parents[1])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from backend.training.checkpoint_io import load_checkpoint, to_builtin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--i-created-this-file", action="store_true", required=True)
    parser.add_argument(
        "--set-meta",
        action="append",
        default=[],
        metavar="KEY=INTEGER",
        help="Set an integer value in checkpoint config metadata; may be repeated",
    )
    args = parser.parse_args()

    if not args.i_created_this_file:
        parser.error("--i-created-this-file is required")
    if not args.input.is_file():
        raise FileNotFoundError(f"Trusted checkpoint does not exist: {args.input}")

    exact_safe_globals = [np._core.multiarray.scalar]
    with torch.serialization.safe_globals(exact_safe_globals):
        payload = torch.load(
            args.input,
            map_location="cpu",
            weights_only=True,
        )
    if not isinstance(payload, dict):
        raise ValueError("Trusted checkpoint must contain a dictionary")
    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("Trusted checkpoint config must be a dictionary")
    if "training_resolution" in config and "model_input_size" not in config:
        config["model_input_size"] = config.pop("training_resolution")

    for entry in args.set_meta:
        key, separator, raw_value = entry.partition("=")
        if not separator or not key or not raw_value:
            parser.error(f"--set-meta must use KEY=INTEGER, got {entry!r}")
        try:
            value = int(raw_value)
        except ValueError:
            parser.error(f"--set-meta value must be an integer, got {raw_value!r}")
        config[key] = value
    payload["config"] = config
    meta = payload.get("meta")
    if isinstance(meta, dict):
        meta_config = meta.get("config")
        if isinstance(meta_config, dict):
            meta_config.update(config)

    output_dir = Path(__file__).resolve().parents[1] / "migrated_checkpoints"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{args.input.stem}-safe.pt"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite migrated checkpoint: {output_path}")

    converted: dict[str, Any] = {}
    for key, value in payload.items():
        converted[str(key)] = to_builtin(value)
    if "model_state" not in converted:
        raise ValueError("Trusted checkpoint does not contain model_state")

    torch.save(converted, output_path)
    load_checkpoint(output_path)
    print(f"Migrated checkpoint written to: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
