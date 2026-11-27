#!/usr/bin/env python3
"""Summarize validation metrics and measured costs from a comparison results CSV."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def summarize_results(path: Path) -> tuple[dict[int, dict[str, float]], int]:
    by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            metrics = json.loads(row["validation_metrics"])
            by_size[int(row["size"])].append(
                {
                    "balanced_accuracy": float(metrics["balanced_accuracy"]),
                    "latency": float(row["inference_latency_seconds_per_image"]),
                    "memory": float(row["peak_memory_bytes"]),
                }
            )
    if not by_size:
        raise ValueError(f"No comparison result rows found in {path}")

    summary: dict[int, dict[str, float]] = {}
    for size, rows in by_size.items():
        summary[size] = {
            "balanced_accuracy_mean": statistics.mean(
                row["balanced_accuracy"] for row in rows
            ),
            "balanced_accuracy_std": (
                statistics.stdev(row["balanced_accuracy"] for row in rows)
                if len(rows) > 1
                else 0.0
            ),
            "latency_mean": statistics.mean(row["latency"] for row in rows),
            "latency_std": (
                statistics.stdev(row["latency"] for row in rows)
                if len(rows) > 1
                else 0.0
            ),
            "peak_memory_mean": statistics.mean(row["memory"] for row in rows),
        }
    chosen_size = max(
        summary,
        key=lambda size: (
            summary[size]["balanced_accuracy_mean"],
            -summary[size]["latency_mean"],
            -summary[size]["peak_memory_mean"],
            -size,
        ),
    )
    return summary, chosen_size


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_csv", type=Path)
    args = parser.parse_args(argv)
    summary, chosen_size = summarize_results(args.results_csv)
    for size in sorted(summary):
        values = summary[size]
        print(
            f"{size}: val balanced accuracy "
            f"{values['balanced_accuracy_mean']:.4f} ± "
            f"{values['balanced_accuracy_std']:.4f}; latency "
            f"{values['latency_mean']:.6f} ± {values['latency_std']:.6f} s/image; "
            f"mean peak memory {values['peak_memory_mean']:.0f} bytes"
        )
    chosen = summary[chosen_size]
    print(
        f"Recommendation: {chosen_size}px balances the highest mean validation "
        f"balanced accuracy ({chosen['balanced_accuracy_mean']:.4f}) against "
        f"measured latency ({chosen['latency_mean']:.6f} s/image) and memory "
        f"({chosen['peak_memory_mean']:.0f} bytes). This recommendation uses "
        "validation metrics and measured cost only; no test split is read."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
