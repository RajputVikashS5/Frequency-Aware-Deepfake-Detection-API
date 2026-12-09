#!/usr/bin/env python3
"""Read-only exact and perceptual duplicate candidate finder for images."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_EXTENSIONS = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
)
HASH_BLOCKS = ((0, 13), (13, 13), (26, 13), (39, 13), (52, 12))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def difference_hash(path: Path) -> int:
    with Image.open(path) as image:
        pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        values = pixels.load()
    result = 0
    for row in range(8):
        for column in range(8):
            if values[column, row] > values[column + 1, row]:
                result |= 1 << (row * 8 + column)
    return result


def _bucket_candidates(hashes: list[int]) -> set[tuple[int, int]]:
    buckets: dict[tuple[int, int], list[int]] = defaultdict(list)
    candidates: set[tuple[int, int]] = set()
    for index, value in enumerate(hashes):
        for shift, width in HASH_BLOCKS:
            bucket_key = (shift, (value >> shift) & ((1 << width) - 1))
            for other in buckets[bucket_key]:
                candidates.add((other, index))
            buckets[bucket_key].append(index)
    return candidates


def find_duplicates(image_folder: Path, *, distance_limit: int = 4) -> dict[str, Any]:
    if distance_limit < 0 or distance_limit > 64:
        raise ValueError("distance_limit must be between 0 and 64")
    root = image_folder.resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Image folder does not exist: {image_folder}")

    image_paths = [
        path.resolve()
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    exact_buckets: dict[str, list[str]] = defaultdict(list)
    readable_paths: list[Path] = []
    perceptual_hashes: list[int] = []
    unreadable: list[dict[str, str]] = []
    for path in image_paths:
        digest = _sha256(path)
        exact_buckets[digest].append(str(path))
        try:
            perceptual_hashes.append(difference_hash(path))
            readable_paths.append(path)
        except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as exc:
            unreadable.append({"path": str(path), "reason": str(exc)})

    exact_duplicates = [
        {"sha256": digest, "paths": paths}
        for digest, paths in sorted(exact_buckets.items())
        if len(paths) > 1
    ]
    near_duplicates: list[dict[str, Any]] = []
    for left, right in sorted(_bucket_candidates(perceptual_hashes)):
        distance = (perceptual_hashes[left] ^ perceptual_hashes[right]).bit_count()
        if distance <= distance_limit:
            near_duplicates.append(
                {
                    "path_a": str(readable_paths[left]),
                    "path_b": str(readable_paths[right]),
                    "hamming_distance": distance,
                }
            )
    return {
        "image_count": len(image_paths),
        "exact_duplicates": exact_duplicates,
        "near_duplicate_candidates": near_duplicates,
        "unreadable_images": unreadable,
        "near_duplicate_distance_limit": distance_limit,
        "bucket_strategy": "five disjoint hash blocks; candidates verified by full 64-bit Hamming distance",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-folder", type=Path, required=True)
    parser.add_argument("--distance-limit", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    report = find_duplicates(args.image_folder, distance_limit=args.distance_limit)
    serialized = json.dumps(report, indent=2)
    if args.output is None:
        print(serialized)
    else:
        output_path = args.output.resolve()
        protected_roots = (
            REPO_ROOT / "data",
            REPO_ROOT / "external_datasets",
            REPO_ROOT / "experiments",
            REPO_ROOT / "evaluation_results",
            REPO_ROOT / ".venv",
            REPO_ROOT / "jupyter-project" / ".venv",
            REPO_ROOT / "notebooks",
        )
        if args.image_folder.resolve() == output_path or args.image_folder.resolve() in output_path.parents:
            raise ValueError("Duplicate reports cannot be written inside the scanned image folder")
        if any(
            output_path == protected.resolve()
            or protected.resolve() in output_path.parents
            for protected in protected_roots
        ):
            raise ValueError(f"Refusing to write duplicate report under a protected path: {output_path}")
        output_name = output_path.name.lower()
        if output_name.startswith(".env") or any(
            marker in output_name
            for marker in ("secret", "credential", "password", "token")
        ):
            raise ValueError(f"Refusing to write duplicate report to a sensitive-looking path: {output_path}")
        if output_path.exists():
            raise FileExistsError(f"Refusing to overwrite duplicate report: {output_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
        print(f"Duplicate report written to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
