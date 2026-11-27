from __future__ import annotations

import csv
import json
import numpy as np
import torch
import yaml
import pytest
from PIL import Image

from backend.app.input_contract import InputContract
from backend.app.preprocessing import preprocess_rgb
from backend.app import resolution_augmentation
from backend.app.resolution_augmentation import (
    AugmentationConfig,
    apply_class_independent_augmentation,
)
from scripts import run_size_comparison
from scripts.summarize_size_comparison import summarize_results


class _TracingRandom:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    def random(self) -> float:
        self.calls.append(("random",))
        return 0.0

    def randint(self, lower: int, upper: int) -> int:
        self.calls.append(("randint", lower, upper))
        return lower

    def uniform(self, lower: float, upper: float) -> float:
        self.calls.append(("uniform", lower, upper))
        return lower


def test_real_and_fake_augmentations_use_the_same_config_values(monkeypatch) -> None:
    config = AugmentationConfig.from_mapping(
        yaml.safe_load(
            (run_size_comparison.REPO_ROOT / "experiments_config" / "size_comparison.yaml")
            .read_text(encoding="utf-8")
        )["augmentation"]
    )
    noise_calls: list[tuple[float, float]] = []

    def fixed_noise(mean: float, standard_deviation: float, shape: tuple[int, ...]):
        noise_calls.append((mean, standard_deviation))
        return np.zeros(shape, dtype=np.float32)

    monkeypatch.setattr(resolution_augmentation.np.random, "normal", fixed_noise)
    real_rng = _TracingRandom()
    fake_rng = _TracingRandom()
    real_image = Image.new("RGB", (24, 24), color=(200, 200, 200))
    fake_image = Image.new("RGB", (24, 24), color=(30, 30, 30))

    real_augmented = apply_class_independent_augmentation(
        real_image, config, rng=real_rng
    )
    fake_augmented = apply_class_independent_augmentation(
        fake_image, config, rng=fake_rng
    )

    assert real_rng.calls == fake_rng.calls
    assert real_rng.calls == [
        ("random",),
        ("randint", *config.jpeg_quality),
        ("random",),
        ("uniform", *config.downscale_scale),
        ("random",),
        ("uniform", *config.blur_radius),
        ("random",),
        ("uniform", *config.noise_std),
    ]
    assert noise_calls == [(0.0, config.noise_std[0]), (0.0, config.noise_std[0])]
    assert real_augmented.size == fake_augmented.size == (24, 24)


def test_dry_run_prints_planned_runs_without_running_comparison(
    tmp_path, monkeypatch, capsys
) -> None:
    config_path = tmp_path / "comparison.yaml"
    output_root = tmp_path / "not-created"
    config_path.write_text(
        yaml.safe_dump(
            {
                "task": "face_manipulation",
                "architecture": "resnet18",
                "pretrained": True,
                "aspect_ratio_policy": "shorter_side_center_crop",
                "batch_size_memory_note": "test values",
                "manifest_paths": {
                    "train": "manifests_v2/train.csv",
                    "val": "manifests_v2/val.csv",
                    "test": "manifests_v2/test.csv",
                },
                "output_root": str(output_root),
                "sizes": [224, 384],
                "seeds": [1, 2],
                "batch_sizes": {224: 8, 384: 2},
            }
        ),
        encoding="utf-8",
    )

    def unexpected_run(*args, **kwargs):
        raise AssertionError("dry-run must not start a comparison")

    monkeypatch.setattr(run_size_comparison, "run_comparison", unexpected_run)
    assert run_size_comparison.main([
        "--config", str(config_path), "--task", "face_manipulation", "--dry-run"
    ]) == 0

    output = capsys.readouterr().out
    assert sum(line.startswith("  size=") for line in output.splitlines()) == 4
    assert "size=224 seed=1 batch_size=8" in output
    assert "size=384 seed=2 batch_size=2" in output
    assert "content deferred until final selection" in output
    assert not output_root.exists()


def test_dry_run_rejects_task_that_conflicts_with_config(tmp_path):
    config_path = tmp_path / "comparison.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "task": "face_manipulation",
                "architecture": "resnet18",
                "pretrained": True,
                "aspect_ratio_policy": "shorter_side_center_crop",
                "batch_size_memory_note": "test values",
                "manifest_paths": {},
                "output_root": str(tmp_path / "not-created"),
                "sizes": [224],
                "seeds": [1],
                "batch_sizes": {224: 8},
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match config task"):
        run_size_comparison.main([
            "--config",
            str(config_path),
            "--task",
            "ai_generated_vs_real",
            "--dry-run",
        ])


def test_comparison_transform_uses_center_crop_for_validation_and_random_for_training(
    monkeypatch,
) -> None:
    image = Image.fromarray(
        np.tile(np.array([0, 50, 100, 150], dtype=np.uint8)[None, :, None], (2, 1, 3)),
        mode="RGB",
    )
    contract = InputContract(
        (32, 32),
        (2, 2),
        "face_manipulation",
        aspect_ratio_policy="shorter_side_center_crop",
    )

    validation_tensor = preprocess_rgb(image, contract=contract, normalization=None)
    monkeypatch.setattr("backend.app.preprocessing.random.randint", lambda low, high: 0)
    training_tensor = preprocess_rgb(
        image, contract=contract, normalization=None, crop_mode="random"
    )

    assert validation_tensor.shape == training_tensor.shape == (3, 2, 2)
    assert torch.allclose(
        validation_tensor,
        torch.from_numpy(
            np.asarray(image.crop((1, 0, 3, 2)), dtype=np.float32)
            .transpose(2, 0, 1)
            .copy()
            / 255.0
        ),
    )
    assert not torch.equal(validation_tensor, training_tensor)


def test_summary_recommends_from_validation_metrics_and_measured_cost_only(
    tmp_path,
) -> None:
    results_path = tmp_path / "results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "size",
                "validation_metrics",
                "inference_latency_seconds_per_image",
                "peak_memory_bytes",
            ),
        )
        writer.writeheader()
        writer.writerow(
            {
                "size": 224,
                "validation_metrics": json.dumps({"balanced_accuracy": 0.8}),
                "inference_latency_seconds_per_image": 0.01,
                "peak_memory_bytes": 100,
            }
        )
        writer.writerow(
            {
                "size": 384,
                "validation_metrics": json.dumps({"balanced_accuracy": 0.9}),
                "inference_latency_seconds_per_image": 0.02,
                "peak_memory_bytes": 200,
            }
        )

    summary, chosen_size = summarize_results(results_path)

    assert chosen_size == 384
    assert summary[384]["balanced_accuracy_mean"] == 0.9
