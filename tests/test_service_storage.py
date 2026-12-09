import asyncio
import json
from datetime import datetime
from types import SimpleNamespace

from backend.app import service


class _ObjectStore:
    def __init__(self):
        self.puts = []

    async def put(self, key, data, content_type="application/octet-stream"):
        self.puts.append((key, data, content_type))
        return key


def test_prediction_service_uses_async_object_store(monkeypatch):
    store = _ObjectStore()
    monkeypatch.setattr(service, "build_store", lambda _settings: store)
    persisted = {}
    prediction = SimpleNamespace(
        id="prediction-1",
        verdict_state="LIKELY REAL",
        created_at=datetime(2026, 1, 1),
    )

    def create_prediction(_db, prediction_data, _models, _detections):
        persisted["image_key"] = prediction_data.s3_image_key
        persisted["visualizations_key"] = prediction_data.s3_visualizations_key
        return prediction

    monkeypatch.setattr(
        service.PredictionRepository, "create_prediction", create_prediction
    )
    monkeypatch.setattr(service.redis_cache, "cache_prediction", lambda *_args: True)

    content_hash = "a" * 64
    response = {
        "metadata": {
            "sha256": content_hash,
            "filename": "sample.png",
            "filesize_kb": 1.0,
            "dimensions": "320x240",
            "face_detected": False,
            "bounding_box": {},
        },
        "visualizations": {"face_crop": "data:image/png;base64,abc"},
        "models": [],
        "detections": [],
        "verdict_state": "LIKELY REAL",
        "inference_available": True,
        "status": "inference_complete",
    }

    result = asyncio.run(
        service.PredictionService.save_prediction(
            object(),
            response,
            b"image-bytes",
            content_type="image/png",
        )
    )

    expected_image_key = f"images/legacy/{content_hash}/sample.png"
    expected_visualizations_key = f"artifacts/{content_hash}/visualizations.json"
    assert store.puts == [
        (expected_image_key, b"image-bytes", "image/png"),
        (
            expected_visualizations_key,
            json.dumps(response["visualizations"]).encode("utf-8"),
            "application/json",
        ),
    ]
    assert persisted == {
        "image_key": expected_image_key,
        "visualizations_key": expected_visualizations_key,
    }
    assert result["image_key"] == expected_image_key
    assert result["visualizations_key"] == expected_visualizations_key
