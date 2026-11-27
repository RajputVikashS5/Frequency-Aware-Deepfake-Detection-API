import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app import main
from backend.app.input_contract import InputContract
from backend.app.model_registry import TaskModelRegistry
from backend.training.checkpoint_io import save_checkpoint
from backend.training.rgb_baseline import build_model, read_manifest_rows


def test_training_manifest_rejects_mixed_detection_tasks():
    rows = [
        {
            "path": "real.png",
            "label_name": "real",
            "label": "0",
            "group_id": "real",
            "split": "train",
            "task": "ai_generated_vs_real",
        },
        {
            "path": "fake.png",
            "label_name": "fake",
            "label": "1",
            "group_id": "fake",
            "split": "train",
            "task": "face_manipulation",
        },
    ]

    with pytest.raises(ValueError, match=r"mixed task values.*ai_generated_vs_real.*face_manipulation"):
        read_manifest_rows(rows, "train.csv", "train")


def test_input_contract_rejects_checkpoint_without_task():
    with pytest.raises(ValueError, match="missing required task"):
        InputContract.from_meta({"source_resolution": 32, "model_input_size": 224})


def test_registry_rejects_checkpoint_task_mismatch(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    monkeypatch.setattr(
        "backend.app.model_registry.load_checkpoint",
        lambda _: {
            "meta": {
                "source_resolution": 32,
                "model_input_size": 224,
                "task": "ai_generated_vs_real",
            }
        },
    )
    registry = TaskModelRegistry(
        {"face_manipulation": checkpoint},
        default_checkpoint_path=checkpoint,
    )

    with pytest.raises(ValueError, match="Checkpoint task mismatch"):
        registry.get_binding("face_manipulation")


def test_registry_default_task_comes_from_safe_checkpoint_metadata(
    tmp_path, monkeypatch
):
    checkpoint = tmp_path / "default.pt"
    checkpoint.write_bytes(b"synthetic test checkpoint")
    monkeypatch.setattr(
        "backend.app.model_registry.load_checkpoint",
        lambda path: {
            "meta": {
                "source_resolution": 32,
                "model_input_size": 224,
                "task": "ai_generated_vs_real",
            }
        },
    )
    registry = TaskModelRegistry(
        {"ai_generated_vs_real": checkpoint},
        default_checkpoint_path=checkpoint,
        fallback_default_task="face_manipulation",
    )

    assert registry.resolve_task(None) == "ai_generated_vs_real"


@pytest.mark.parametrize("task", ["ai_generated_vs_real", "face_manipulation"])
def test_registry_safely_loads_supported_model_contract_for_each_task(
    tmp_path, task
):
    checkpoint = tmp_path / f"{task}.pt"
    model = build_model("resnet18", pretrained=False)
    save_checkpoint(
        checkpoint,
        model,
        {
            "architecture": "resnet18",
            "source_resolution": [32, 32],
            "model_input_size": [224, 224],
            "aspect_ratio_policy": "stretch",
            "task": task,
            "label_map": {"real": 0, "fake": 1},
            "threshold": 0.5,
        },
    )
    registry = TaskModelRegistry(
        {task: checkpoint},
        default_checkpoint_path=checkpoint,
    )

    binding = registry.get_binding(task)

    assert binding.task == task
    assert binding.model.available
    assert binding.input_contract.model_input_size == (224, 224)
    assert binding.label_map == {"real": 0, "fake": 1}
    assert binding.decision_threshold == 0.5


def test_api_omitted_task_uses_default_and_response_includes_task(monkeypatch):
    main.limiter._storage.reset()
    client = TestClient(main.app)
    monkeypatch.setattr(main.task_model_registry, "default_checkpoint_path", None)
    monkeypatch.setattr(
        main.task_model_registry, "validate_checkpoint_task", lambda _: False
    )
    monkeypatch.setattr(
        main.task_model_registry, "fallback_default_task", "ai_generated_vs_real"
    )
    for registry in (main.ai_model_registry, main.deepfake_model_registry):
        monkeypatch.setattr(registry, "predict_all", lambda _: {})
        monkeypatch.setattr(registry, "availability", lambda: [])
        for model in registry.models.values():
            monkeypatch.setattr(model, "_load_if_configured", lambda: None)
    buffer = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8), "RGB").save(
        buffer, format="PNG"
    )

    response = client.post(
        "/api/v1/analyze",
        files={"file": ("sample.png", io.BytesIO(buffer.getvalue()), "image/png")},
    )

    assert response.status_code == 200
    assert response.json()["task"] == "ai_generated_vs_real"


def test_api_accepts_task_and_unknown_task_returns_400(monkeypatch):
    main.limiter._storage.reset()
    client = TestClient(main.app)
    monkeypatch.setattr(main.task_model_registry, "default_checkpoint_path", None)
    monkeypatch.setattr(
        main.task_model_registry, "validate_checkpoint_task", lambda _: False
    )
    for registry in (main.ai_model_registry, main.deepfake_model_registry):
        monkeypatch.setattr(registry, "predict_all", lambda _: {})
        monkeypatch.setattr(registry, "availability", lambda: [])
        for model in registry.models.values():
            monkeypatch.setattr(model, "_load_if_configured", lambda: None)
    image = io.BytesIO()
    Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8), "RGB").save(
        image, format="PNG"
    )

    selected = client.post(
        "/api/v1/analyze?task=face_manipulation",
        files={"file": ("sample.png", io.BytesIO(image.getvalue()), "image/png")},
    )
    unknown = client.post(
        "/api/v1/analyze?task=unknown",
        files={"file": ("sample.png", io.BytesIO(image.getvalue()), "image/png")},
    )

    assert selected.status_code == 200
    assert selected.json()["task"] == "face_manipulation"
    assert unknown.status_code == 400
    assert "Unknown task" in unknown.json()["detail"]


def test_api_rejects_checkpoint_task_mismatch(monkeypatch):
    main.limiter._storage.reset()
    client = TestClient(main.app)
    monkeypatch.setattr(
        main.task_model_registry, "resolve_task", lambda _: "ai_generated_vs_real"
    )
    monkeypatch.setattr(
        main.task_model_registry,
        "validate_checkpoint_task",
        lambda _: (_ for _ in ()).throw(
            ValueError("Checkpoint task mismatch for configured path")
        ),
    )
    image = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8), "RGB").save(
        image, format="PNG"
    )

    response = client.post(
        "/api/v1/analyze?task=ai_generated_vs_real",
        files={"file": ("sample.png", io.BytesIO(image.getvalue()), "image/png")},
    )

    assert response.status_code == 400
    assert "Checkpoint task mismatch" in response.json()["detail"]
