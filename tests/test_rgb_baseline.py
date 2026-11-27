import ast
import csv
import json
import numpy as np
from pathlib import Path

import pytest
import torch
from PIL import Image

from backend.app.input_contract import InputContract
from backend.app.resolution_augmentation import ResolutionStrategy
from backend.training.rgb_baseline import (
    ManifestRow,
    RGBManifestDataset,
    SUPPORTED_ARCHITECTURES,
    TrainingConfig,
    build_model,
    validate_task_manifests,
    json_safe_config,
)


def _write_fixture(root: Path) -> Path:
    source = root / "images"
    source.mkdir()
    rows = {name: [] for name in ("train", "val", "test")}
    for split in rows:
        for label_name, label in (("real", 0), ("fake", 1)):
            path = source / f"{split}-{label_name}.jpg"
            pixels = np.random.default_rng(hash(split + label_name) & 0xFFFF).integers(
                0, 256, size=(16, 16, 3), dtype=np.uint8
            )
            Image.fromarray(pixels, "RGB").save(path)
            rows[split].append({
                "path": str(path), "label_name": label_name, "label": label,
                "group_id": f"{split}-{label_name}", "split": split,
            })
    manifest = root / "manifests"
    manifest.mkdir()
    for split, values in rows.items():
        with (manifest / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=values[0])
            writer.writeheader()
            writer.writerows(values)
    with (manifest / "external-test.csv").open("w", newline="", encoding="utf-8") as handle:
        external = []
        for label_name, label in (("real", 0), ("fake", 1)):
            path = source / f"external-{label_name}.jpg"
            pixels = np.random.default_rng(hash("external" + label_name) & 0xFFFF).integers(
                0, 256, size=(16, 16, 3), dtype=np.uint8
            )
            Image.fromarray(pixels, "RGB").save(path)
            external.append({
                "path": str(path), "label_name": label_name, "label": label,
                "group_id": f"external-{label_name}", "split": "external-test",
            })
        writer = csv.DictWriter(handle, fieldnames=external[0])
        writer.writeheader()
        writer.writerows(external)
    return manifest


def test_rgb_manifest_preflight_and_dataset_output(tmp_path):
    manifest = _write_fixture(tmp_path)
    config = TrainingConfig("cifake", manifest, tmp_path / "out", pretrained=False)
    result = validate_task_manifests(config)
    assert result["records"] == {"train": 2, "val": 2, "test": 2}
    image, label, path, group = RGBManifestDataset(
        result["rows"]["train"], manifest
    )[0]
    assert tuple(image.shape) == (3, 224, 224)
    assert label in (0, 1)
    assert path and group


def test_rgb_manifest_rejects_group_leakage(tmp_path):
    manifest = _write_fixture(tmp_path)
    val = manifest / "val.csv"
    rows = list(csv.DictReader(val.read_text(encoding="utf-8").splitlines()))
    rows[0]["group_id"] = "train-real"
    with val.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="cross splits"):
        validate_task_manifests(TrainingConfig("cifake", manifest, tmp_path / "out", pretrained=False))


def test_forgerynet_config_with_source_manifest_is_json_safe(tmp_path):
    config = TrainingConfig(
        "forgerynet",
        tmp_path / "manifests",
        tmp_path / "out",
        source_frame_manifest=tmp_path / "frames.csv",
        pretrained=False,
    )
    serialized = json.loads(json.dumps(json_safe_config(config)))
    assert serialized["source_frame_manifest"] == str(tmp_path / "frames.csv")


def test_rgb_factory_builds_supported_model_for_contract_input():
    assert SUPPORTED_ARCHITECTURES == ("resnet18",)
    model = build_model("resnet18", pretrained=False)
    model.eval()
    contract = InputContract.from_meta(
        {"source_resolution": 32, "model_input_size": 224, "task": "cifake"}
    )

    with torch.inference_mode():
        output = model(torch.zeros((1, 3, *contract.model_input_size)))

    assert tuple(output.shape) == (1, 2)


def test_rgb_factory_rejects_unsupported_model_type():
    with pytest.raises(ValueError, match="Unsupported model_type"):
        build_model("efficientnet_b0", pretrained=False)


def test_rgb_factory_rejects_unsupported_width_multiplier():
    with pytest.raises(ValueError, match="width_multiplier must be 1 or None"):
        build_model("resnet18", pretrained=False, width_multiplier=2)


def test_rgb_factory_reports_removed_adaptive_pool_option():
    with pytest.raises(ValueError, match="use_adaptive_pool was removed"):
        build_model("resnet18", pretrained=False, use_adaptive_pool=True)


def test_backend_does_not_import_incomplete_adaptive_resnet18():
    backend_dir = Path(__file__).resolve().parents[1] / "backend"
    for path in backend_dir.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert all(alias.name != "AdaptiveResNet18" for alias in node.names), path
            elif isinstance(node, ast.Import):
                assert all("AdaptiveResNet18" not in alias.name for alias in node.names), path


def _synthetic_rgb_dataset(
    tmp_path,
    pixels: np.ndarray,
    *,
    training: bool,
    resolution_strategy: ResolutionStrategy | None,
) -> RGBManifestDataset:
    image_path = tmp_path / "synthetic.png"
    Image.fromarray(pixels, "RGB").save(image_path)
    contract = InputContract(
        source_resolution=(8, 8),
        model_input_size=(8, 8),
        task="cifake",
    )
    row = ManifestRow(
        path=str(image_path),
        label=0,
        label_name="real",
        group_id="synthetic",
        split="train",
    )
    return RGBManifestDataset(
        [row],
        tmp_path,
        training=training,
        resolution_strategy=resolution_strategy,
        input_contract=contract,
    )


def test_rgb_augmentation_noop_matches_standard_preprocessing(tmp_path, monkeypatch):
    pixels = np.random.default_rng(42).integers(0, 256, (8, 8, 3), dtype=np.uint8)
    standard = _synthetic_rgb_dataset(
        tmp_path, pixels, training=True, resolution_strategy=None
    )
    augmented = _synthetic_rgb_dataset(
        tmp_path,
        pixels,
        training=True,
        resolution_strategy=ResolutionStrategy(
            random_scale=False,
            output_size=(8, 8),
        ),
    )
    monkeypatch.setattr("backend.training.rgb_baseline.random.random", lambda: 1.0)

    standard_tensor = standard[0][0]
    augmented_tensor = augmented[0][0]

    assert torch.allclose(augmented_tensor, standard_tensor)
    assert augmented_tensor.dtype == torch.float32
    assert tuple(augmented_tensor.shape) == (3, 8, 8)


def test_rgb_white_image_is_normalized_once_on_both_paths(tmp_path):
    pixels = np.full((8, 8, 3), 255, dtype=np.uint8)
    standard = _synthetic_rgb_dataset(
        tmp_path, pixels, training=False, resolution_strategy=None
    )[0][0]
    augmented = _synthetic_rgb_dataset(
        tmp_path,
        pixels,
        training=True,
        resolution_strategy=ResolutionStrategy(
            random_scale=False,
            output_size=(8, 8),
        ),
    )[0][0]
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    expected = ((1.0 - mean) / std).expand(3, 8, 8)

    assert torch.allclose(standard, expected)
    assert torch.allclose(augmented, expected)
    assert standard.dtype == augmented.dtype == torch.float32
    assert tuple(standard.shape) == tuple(augmented.shape) == (3, 8, 8)
