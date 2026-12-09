import io
from datetime import datetime, timedelta
from unittest.mock import AsyncMock

import cv2
import jwt
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import SecretStr

from backend.app import main as app_module
from backend.app.main import app, inference_model
from backend.app import forensics
from backend.app.input_contract import InputContract
from backend.app.model_inference import InferenceResult

client = TestClient(app)


def test_health_endpoint_reports_dependency_states(monkeypatch):
    from backend.app.settings import settings

    monkeypatch.setattr(settings, "persistence_enabled", False)
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "s3_enabled", False)
    monkeypatch.setattr(settings, "r2_enabled", False)
    response = client.get('/health')
    assert response.status_code == 200
    payload = response.json()
    assert payload['status'] == 'ok'
    assert 'service' in payload
    assert payload['inference_available'] is inference_model.available
    assert payload["dependencies"] == {
        "postgresql": "disabled",
        "redis": "disabled",
        "object_storage": "disabled",
        "dataset_storage": "disabled",
    }


def test_health_endpoint_marks_unreachable_object_storage_degraded(monkeypatch):
    from backend.app.settings import settings

    class UnavailableStore:
        async def ping(self):
            return False

    monkeypatch.setattr(settings, "persistence_enabled", False)
    monkeypatch.setattr(settings, "redis_url", "")
    monkeypatch.setattr(settings, "s3_enabled", True)
    monkeypatch.setattr(settings, "r2_enabled", False)
    monkeypatch.setattr(
        "backend.app.storage.build_store",
        lambda _settings: UnavailableStore(),
    )

    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["dependencies"]["object_storage"] == "unavailable"
    assert "error" not in payload


def test_health_endpoint_reports_configured_but_unavailable_redis(monkeypatch):
    from backend.app.settings import settings

    monkeypatch.setattr(settings, "persistence_enabled", False)
    monkeypatch.setattr(settings, "redis_url", "rediss://configured")
    monkeypatch.setattr(settings, "s3_enabled", False)
    monkeypatch.setattr(settings, "r2_enabled", False)
    monkeypatch.setattr("backend.app.redis_client.redis_client", None)

    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "degraded"
    assert payload["dependencies"]["redis"] == "unavailable"


def test_analyze_image_endpoint_returns_diagnostic_only_response():
    dummy = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(dummy, (100, 100), 40, (255, 200, 150), -1)
    _, buf = cv2.imencode('.jpg', dummy)

    files = {'file': ('test.jpg', io.BytesIO(buf.tobytes()), 'image/jpeg')}
    response = client.post('/api/v1/analyze', files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["persisted"] is False
    assert data["id"] is None
    assert data["inference_available"] is inference_model.available
    assert data["status"] == (
        "inference_complete" if inference_model.available else "diagnostic_complete"
    )
    assert (data["model_version"] is not None) is inference_model.available
    assert "is_fake" not in data
    assert "confidence_pct" not in data
    assert "calibrated_score" not in data
    if inference_model.available:
        if data["metadata"]["face_detected"]:
            assert data["prediction"] in {"likely_real", "likely_manipulated", "inconclusive"}
        else:
            assert data["prediction"] is None
            assert data["verdict_state"] == "NOT APPLICABLE"
            assert data["real_probability"] is None
            assert data["fake_probability"] is None
        if data["metadata"]["face_detected"]:
            assert abs(data["real_probability"] + data["fake_probability"] - 1.0) < 1e-5
        assert data["checkpoint_task"] == "face_manipulation"
        assert data["task"] == "face_manipulation"
    else:
        assert "not a classification" in data["message"]
    diagnostic_text = " ".join(data["findings"]).lower()
    assert not any(term in diagnostic_text for term in ("verdict", "score", "confidence", "authentic", "generative"))
    assert 'visualizations' in data
    assert 'face_crop' in data['visualizations']
    assert 'fft_spectrum' in data['visualizations']
    assert 'dwt_subbands' in data['visualizations']


def test_analyze_database_failure_returns_no_analysis_id(monkeypatch):
    original_persistence_enabled = app_module.settings.persistence_enabled
    object.__setattr__(app_module.settings, "persistence_enabled", True)
    persist = AsyncMock(return_value=False)
    upload = AsyncMock()
    monkeypatch.setattr(app_module, "persist_analysis", persist)
    monkeypatch.setattr(app_module, "persist_retained_upload", upload)
    app_module.limiter._storage.reset()

    dummy = np.zeros((200, 200, 3), dtype=np.uint8)
    cv2.circle(dummy, (100, 100), 40, (255, 200, 150), -1)
    _, buf = cv2.imencode(".jpg", dummy)

    try:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("test.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
            headers={"X-Owner-Id": "forged-owner"},
        )
    finally:
        object.__setattr__(
            app_module.settings, "persistence_enabled", original_persistence_enabled
        )

    assert response.status_code == 200
    assert response.json()["persisted"] is False
    assert response.json()["id"] is None
    persist.assert_awaited_once()
    assert persist.await_args.kwargs["content_type"] == "image/jpeg"
    assert persist.await_args.kwargs["width"] == 200
    assert persist.await_args.kwargs["height"] == 200
    assert persist.await_args.kwargs["owner_id"] is None
    upload.assert_not_awaited()


def test_analyze_uses_verified_owner_not_x_owner_header(monkeypatch):
    from backend.app.settings import settings

    secret = "analysis-test-secret-key-at-least-32-bytes"
    monkeypatch.setattr(settings, "auth_jwt_secret", SecretStr(secret))
    monkeypatch.setattr(settings, "auth_jwt_issuer", "analysis-test-issuer")
    monkeypatch.setattr(settings, "auth_jwt_audience", "analysis-test-api")
    now = datetime.utcnow()
    token = jwt.encode(
        {
            "sub": "verified-owner",
            "roles": [],
            "iss": "analysis-test-issuer",
            "aud": "analysis-test-api",
            "iat": now,
            "exp": now + timedelta(minutes=5),
        },
        secret,
        algorithm="HS256",
    )

    original_persistence_enabled = app_module.settings.persistence_enabled
    object.__setattr__(app_module.settings, "persistence_enabled", True)
    persist = AsyncMock(return_value=True)
    upload = AsyncMock()
    monkeypatch.setattr(app_module, "persist_analysis", persist)
    monkeypatch.setattr(app_module, "persist_retained_upload", upload)
    app_module.limiter._storage.reset()

    image = Image.fromarray(np.zeros((32, 32, 3), dtype=np.uint8), "RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")

    try:
        response = client.post(
            "/api/v1/analyze",
            files={"file": ("sample.png", io.BytesIO(buffer.getvalue()), "image/png")},
            headers={
                "Authorization": f"Bearer {token}",
                "X-Owner-Id": "forged-owner",
            },
        )
    finally:
        object.__setattr__(
            app_module.settings, "persistence_enabled", original_persistence_enabled
        )

    assert response.status_code == 200
    assert response.json()["persisted"] is True
    assert response.json()["id"] is not None
    assert persist.await_args.kwargs["owner_id"] == "verified-owner"
    upload.assert_awaited_once()


def test_predict_compatibility_alias_is_diagnostic_only():
    response = client.post('/predict', files={'file': ('test.png', io.BytesIO(b''), 'image/png')})
    assert response.status_code == 400
    assert response.json()["detail"]


def test_face_detection_falls_back_when_cascade_is_empty(monkeypatch):
    class EmptyCascade:
        def empty(self):
            return True

    monkeypatch.setattr(forensics.cv2, "CascadeClassifier", lambda _: EmptyCascade())
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    crop, found, bbox = forensics.detect_and_crop_face(image)
    assert crop.shape == (256, 256, 3)
    assert found is False
    assert bbox["w"] == 32


def test_analyze_response_exposes_input_domain_warning(monkeypatch):
    image = Image.fromarray(np.zeros((200, 200, 3), dtype=np.uint8), "RGB")
    image_bytes = io.BytesIO()
    image.save(image_bytes, format="PNG")
    content = image_bytes.getvalue()
    contract = InputContract((32, 32), (224, 224), "cifake")
    warning = contract.warning(200, 200)

    monkeypatch.setattr(
        app_module,
        "analyze_image_bytes",
        lambda *_: {
            "metadata": {
                "filename": "test.png",
                "dimensions": "200x200",
                "filesize_kb": 1.0,
                "sha256": "test",
                "face_detected": True,
                "bounding_box": {"x": 0, "y": 0, "w": 200, "h": 200},
            },
            "visualizations": {
                "face_crop": "",
                "fft_spectrum": "",
                "dwt_subbands": "",
                "spatial_heatmap": "",
            },
            "spectral_profile": [],
            "findings": [],
            "face_crop_bytes": content,
            "extended": None,
            "dwt_levels": {},
        },
    )
    monkeypatch.setattr(
        app_module.task_model_registry,
        "resolve_task",
        lambda requested: "face_manipulation",
    )
    result = InferenceResult(
        prediction="inconclusive",
        score=0.9,
        real_probability=0.1,
        fake_probability=0.9,
        model_version="test",
        task="cifake",
        label_semantics="AI-generated versus real",
        score_type="raw probability",
        processing_time_ms=1.0,
        reason=warning,
        in_domain=False,
        warning=warning,
    )
    monkeypatch.setattr(
        app_module.deepfake_model_registry, "predict_all", lambda _: {"rgb": result}
    )
    monkeypatch.setattr(app_module.ai_model_registry, "predict_all", lambda _: {})
    monkeypatch.setattr(app_module.deepfake_model_registry, "availability", lambda: [])
    monkeypatch.setattr(app_module.ai_model_registry, "availability", lambda: [])

    response = client.post(
        "/api/v1/analyze",
        files={"file": ("test.png", io.BytesIO(content), "image/png")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["in_domain"] is False
    assert "32x32" in payload["warning"]
    assert "224x224" in payload["warning"]
    assert "32x32" in payload["domain_warning"]
