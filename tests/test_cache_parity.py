import hashlib
import io
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from backend.app import main as app_module
from backend.app.model_inference import InferenceResult


class _MemoryResultCache:
    def __init__(self):
        self.values = {}

    def get(self, model_version_id, content_sha256):
        return self.values.get((model_version_id, content_sha256))

    def set(self, model_version_id, content_sha256, result):
        self.values[(model_version_id, content_sha256)] = result
        return True


class _Model:
    name = "Test model"
    status_message = "Test checkpoint is unavailable."


class _Registry:
    def __init__(self, results):
        self.models = {key: _Model() for key in results}
        self.results = results
        self.inference_calls = 0

    def predict_all(self, _content):
        self.inference_calls += 1
        return self.results

    def availability(self):
        return []


class _InferenceModel:
    available = True
    checkpoint_path = Path("test-checkpoint.pt")
    task = "face_manipulation"
    label_semantics = "real/fake"
    model_version = "test-checkpoint"
    status_message = "Test checkpoint is available."


class _SettingsProxy:
    def __init__(self, settings):
        self._settings = settings
        self.persistence_enabled = False

    def __getattr__(self, name):
        return getattr(self._settings, name)


def _result(*, task, prediction, score, real_probability, fake_probability):
    return InferenceResult(
        prediction=prediction,
        score=score,
        real_probability=real_probability,
        fake_probability=fake_probability,
        model_version="test-checkpoint",
        task=task,
        label_semantics="real/fake",
        score_type="uncalibrated model probability",
        processing_time_ms=12.5,
    )


def test_cached_response_preserves_model_and_detection_details(monkeypatch):
    ai_result = _result(
        task="ai_generated_vs_real",
        prediction="likely_manipulated",
        score=0.8,
        real_probability=0.2,
        fake_probability=0.8,
    )
    deepfake_result = _result(
        task="face_manipulation",
        prediction="likely_real",
        score=0.3,
        real_probability=0.7,
        fake_probability=0.3,
    )
    ai_registry = _Registry({"rgb": ai_result})
    deepfake_registry = _Registry({"rgb": deepfake_result})
    cache = _MemoryResultCache()
    monkeypatch.setattr(app_module, "ai_model_registry", ai_registry)
    monkeypatch.setattr(app_module, "deepfake_model_registry", deepfake_registry)
    monkeypatch.setattr(app_module, "inference_model", _InferenceModel())
    monkeypatch.setattr(app_module, "result_cache", cache)
    monkeypatch.setattr(
        app_module.task_model_registry,
        "resolve_task",
        lambda _requested_task: "face_manipulation",
    )
    monkeypatch.setattr(
        app_module.task_model_registry,
        "validate_checkpoint_task",
        lambda _task: None,
    )
    monkeypatch.setattr(
        app_module, "settings", _SettingsProxy(app_module.settings)
    )

    def analyze_image(content, filename):
        return {
            "metadata": {
                "filename": filename,
                "dimensions": "10x10",
                "filesize_kb": len(content) / 1024,
                "sha256": hashlib.sha256(content).hexdigest(),
                "face_detected": True,
                "bounding_box": {"x": 1, "y": 1, "width": 8, "height": 8},
            },
            "face_crop_bytes": b"face-crop",
            "visualizations": {
                "face_crop": "",
                "fft_spectrum": "",
                "dwt_subbands": "",
                "spatial_heatmap": "",
            },
            "spectral_profile": [],
            "findings": [],
            "dwt_levels": {},
        }

    monkeypatch.setattr(app_module, "analyze_image_bytes", analyze_image)
    app_module.limiter._storage.reset()

    image = Image.new("RGB", (10, 10), color="gray")
    image_buffer = io.BytesIO()
    image.save(image_buffer, format="PNG")
    content = image_buffer.getvalue()

    with TestClient(app_module.app) as client:
        headers = {"X-Forwarded-For": f"cache-test-{uuid.uuid4()}"}
        uncached = client.post(
            "/api/v1/analyze",
            files={"file": ("sample.png", io.BytesIO(content), "image/png")},
            headers=headers,
        )
        cached = client.post(
            "/api/v1/analyze",
            files={"file": ("sample.png", io.BytesIO(content), "image/png")},
            headers=headers,
        )

    assert uncached.status_code == 200
    assert cached.status_code == 200
    assert ai_registry.inference_calls == 1
    assert deepfake_registry.inference_calls == 1

    uncached_body = uncached.json()
    cached_body = cached.json()
    assert cached_body["models"] == uncached_body["models"]
    assert cached_body["detections"] == uncached_body["detections"]
    assert cached_body["separate_detections"] == uncached_body["separate_detections"]
    assert cached_body["model_agreement"] == uncached_body["model_agreement"]
    assert cached_body["score_type"] == uncached_body["score_type"]
    assert cached_body["message"] == uncached_body["message"]
