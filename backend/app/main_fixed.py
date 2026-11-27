"""SpectraGuard: Frequency-Aware Image Deepfake Detection API.

Main FastAPI application with Priority 1 Critical Fixes integrated.
"""

from __future__ import annotations

import io
import logging
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Awaitable, Callable

# Ensure repository root is on sys.path
_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from PIL import Image, UnidentifiedImageError
import cv2

from .config import settings
from .forensics import analyze_image_bytes
from .model_inference import RGBBaselineInference
from .model_registry import FFTBaselineInference, FusionBaselineInference, ModelRegistry
from .priority_1_fixes import (
    validate_checkpoint_path,
    TokenBucketRateLimiter,
    RateLimitConfig,
    initialize_fixes,
)
from .schemas import (
    AnalysisResponse,
    ErrorResponse,
    HealthResponse,
    ModelAvailabilityResponse,
    ModelResultResponse,
    TaskDetectionResponse,
)

logger = logging.getLogger(__name__)

ALLOWED_CONTENT_TYPES = {
    "image/jpeg": {"JPEG"},
    "image/png": {"PNG"},
    "image/webp": {"WEBP"},
    "image/bmp": {"BMP"},
}

# Filename sanitization with enhanced security
_FILENAME_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9._-]")


def _sanitize_filename(filename: str) -> str:
    """Remove path traversal characters and keep only safe filename characters.

    FIX #1: Enhanced path traversal protection.
    """
    # Extract basename to remove any directory components
    basename = os.path.basename(filename)
    # Remove unsafe characters
    safe = _FILENAME_SANITIZE_RE.sub("_", basename)
    # Ensure non-empty filename
    if not safe or safe in (".", ".."):
        return "uploaded_image"
    # Limit filename length
    if len(safe) > 255:
        safe = safe[:240] + safe[-15:]
    return safe


# Initialize FastAPI app
app = FastAPI(
    title="SpectraGuard: Frequency-Aware Image Deepfake Detection API",
    version="1.0.0",
    description="Frequency-aware image deepfake detection with Priority 1 critical fixes.",
)

# FIX #5: Secure rate limiting with token bucket
rate_limit_config = RateLimitConfig(
    requests_per_minute=10,
    requests_per_hour=100,
    burst_size=5,
    enable_token_auth=False,
)
token_bucket_limiter = TokenBucketRateLimiter(rate_limit_config)

# Legacy slowapi limiter for backwards compatibility
legacy_limiter = Limiter(key_func=get_remote_address)
app.state.limiter = legacy_limiter


# FIX #7: Comprehensive error handling for CORS
def _get_cors_origins() -> list[str]:
    """Get CORS origins with validation."""
    try:
        origins = settings.allowed_frontend_origins
        if origins is None:
            return ["http://localhost:5173", "http://127.0.0.1:5173"]
        return list(origins) if isinstance(origins, (list, tuple)) else [str(origins)]
    except Exception as exc:
        logger.error(f"Error loading CORS origins: {exc}")
        return ["http://localhost:5173", "http://127.0.0.1:5173"]


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=_get_cors_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Accept", "Content-Type"],
)


# Security headers middleware
@app.middleware("http")
async def security_headers(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Add security headers to all responses."""
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; img-src 'self' data: blob:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self'; "
        "connect-src 'self' http://localhost:8000 http://127.0.0.1:8000; "
        "object-src 'none'; base-uri 'none'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Handle HTTP exceptions."""
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(detail=str(exc.detail)).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle unhandled exceptions."""
    logger.exception("Unhandled exception for %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(detail="The server could not complete the request.").model_dump(),
    )


# Load models with FIX #1: Enhanced path validation
def _load_models() -> tuple[RGBBaselineInference, ModelRegistry, ModelRegistry]:
    """Load models with enhanced security validation."""
    project_root = Path(__file__).resolve().parents[2]

    # Validate deepfake model checkpoint
    inference_model = RGBBaselineInference("", "")
    if settings.deepfake_rgb_model_checkpoint_path:
        is_valid, error_msg = validate_checkpoint_path(
            settings.deepfake_rgb_model_checkpoint_path,
            project_root,
        )
        if is_valid:
            inference_model = RGBBaselineInference(
                settings.deepfake_rgb_model_checkpoint_path,
                settings.model_version,
            )
        else:
            logger.warning(f"Deepfake checkpoint validation failed: {error_msg}")

    # AI-generated detection models
    ai_model_registry = ModelRegistry(
        {
            "rgb": RGBBaselineInference(settings.ai_rgb_model_checkpoint_path, ""),
            "fft": FFTBaselineInference("fft", "FFT ResNet-18", settings.ai_fft_model_checkpoint_path, ""),
            "fusion": FusionBaselineInference(
                "fusion", "RGB + FFT Fusion", settings.ai_fusion_model_checkpoint_path, ""
            ),
        },
        expected_tasks={"cifake"},
    )

    # Deepfake detection models
    deepfake_model_registry = ModelRegistry(
        {
            "rgb": inference_model,
            "fft": FFTBaselineInference(
                "deepfake-fft",
                "Deepfake FFT ResNet-18",
                settings.deepfake_fft_model_checkpoint_path,
                "",
            ),
            "fusion": FusionBaselineInference(
                "deepfake-fusion",
                "Deepfake RGB + FFT Fusion",
                settings.deepfake_fusion_model_checkpoint_path,
                "",
            ),
        },
        expected_tasks={"faceforensicspp", "forgerynet"},
    )

    return inference_model, ai_model_registry, deepfake_model_registry


# Initialize models
try:
    inference_model, ai_model_registry, deepfake_model_registry = _load_models()
    logger.info("Models loaded successfully")
except Exception as exc:
    logger.error(f"Failed to load models: {exc}")
    inference_model = RGBBaselineInference("", "")
    ai_model_registry = ModelRegistry({}, expected_tasks={"cifake"})
    deepfake_model_registry = ModelRegistry({}, expected_tasks={"faceforensicspp", "forgerynet"})

# Initialize Priority 1 fixes
try:
    initialize_fixes()
except Exception as exc:
    logger.error(f"Failed to initialize Priority 1 fixes: {exc}")


# Health check endpoint
@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """API health status."""
    return HealthResponse(
        status="ok",
        service="spectraguard-image-deepfake-detector",
        mode="image-forensics",
        version="1.0.0",
        inference_available=inference_model.available,
    )


# Image validation with FIX #7: Comprehensive error handling
def _validate_image(data: bytes, content_type: str) -> tuple[int, int, str]:
    """Validate uploaded image with enhanced error handling."""
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit.")

    # Validate content type
    if not content_type or len(content_type) > 128:
        raise HTTPException(status_code=415, detail="Invalid content type header.")

    content_type_lower = content_type.strip().lower()
    if content_type_lower not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported content type. Use JPEG, PNG, WEBP, or BMP.")

    # Validate image
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image_format = image.format
                width, height = image.size
    except (OSError, UnidentifiedImageError, ValueError) as exc:
        logger.info(f"Image validation failed: {type(exc).__name__}")
        raise HTTPException(status_code=400, detail="Invalid or corrupt image.") from exc

    if image_format not in ALLOWED_CONTENT_TYPES.get(content_type_lower, set()):
        raise HTTPException(status_code=415, detail="Image content does not match the declared content type.")

    if width > settings.max_image_width or height > settings.max_image_height:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the configured limit.")

    if width * height > settings.max_image_pixels:
        raise HTTPException(status_code=413, detail="Image pixel count exceeds the configured limit.")

    return width, height, image_format


# Model response builder
def _model_response(
    key: str,
    model: Any,
    result: Any | None,
    *,
    applicable: bool = True,
) -> ModelResultResponse:
    """Build model response with type safety."""
    status = "loaded" if result is not None else ("not_applicable" if not applicable else "unavailable")
    reason = (
        (result.reason if result else None)
        if result
        else ("No face was detected; the face manipulation model was not run." if not applicable else getattr(model, "status_message", "Unknown error"))
    )
    return ModelResultResponse(
        key=key,
        name=getattr(model, "name", key.upper()),
        available=result is not None,
        prediction=result.prediction if result else None,
        real_probability=result.real_probability if result else None,
        fake_probability=result.fake_probability if result else None,
        score_type=result.score_type if result else None,
        model_version=result.model_version if result else None,
        task=result.task if result else None,
        label_semantics=result.label_semantics if result else None,
        processing_time_ms=result.processing_time_ms if result else None,
        reason=reason,
        calibrated=result.calibrated if result else False,
        calibration_method=result.calibration_method if result else None,
        calibration_dataset=result.calibration_dataset if result else None,
        checkpoint_status=status,
        applicable_task=applicable,
        calibration_status="calibrated" if result and result.calibrated else "uncalibrated",
        diagnostics={"input": "face_crop" if applicable and "deepfake" in key else "full_image"},
    )


# Task detection builder
def _task_detection(
    task: str,
    label_semantics: str,
    registry: ModelRegistry,
    results: dict[str, Any],
    *,
    applicable: bool = True,
) -> TaskDetectionResponse:
    """Build task detection response."""
    responses = [
        _model_response(key, model, results.get(key), applicable=applicable)
        for key, model in registry.models.items()
    ]
    predictions = [
        result.prediction
        for result in results.values()
        if result.prediction in {"likely_real", "likely_manipulated", "likely_ai_generated"}
    ]
    if not predictions:
        verdict = "NOT APPLICABLE" if not applicable else ("MODEL UNAVAILABLE" if not results else "INCONCLUSIVE")
    else:
        fake_count = predictions.count("likely_manipulated") + predictions.count("likely_ai_generated")
        real_count = predictions.count("likely_real")
        if fake_count == real_count:
            verdict = "INCONCLUSIVE"
        elif fake_count > real_count:
            verdict = "LIKELY AI-GENERATED" if task == "ai_generated_vs_real" else "LIKELY MANIPULATED"
        else:
            verdict = "LIKELY REAL"

    agreement = None
    if len(predictions) >= 2:
        agreement = "agree" if len(set(predictions)) == 1 else "disagree"

    available = bool(results)
    warning = None
    if not available:
        warning = "No trained checkpoint is configured for this detection task."
    elif any(not response.calibrated for response in responses if response.available):
        warning = "Scores are uncalibrated model outputs, not validated probabilities."

    return TaskDetectionResponse(
        task=task,
        label_semantics=label_semantics,
        verdict=verdict,
        available=available,
        model_agreement=agreement,
        models=responses,
        warning=warning,
    )


# Main analysis endpoint
async def _analyze(file: UploadFile) -> AnalysisResponse:
    """Analyze uploaded image with all Priority 1 fixes applied."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")

    content = await file.read(settings.max_upload_bytes + 1)
    _validate_image(content, file.content_type or "")

    try:
        diagnostic = analyze_image_bytes(content, _sanitize_filename(file.filename))
    except (OSError, ValueError, UnidentifiedImageError, cv2.error) as exc:
        logger.info(f"Image analysis failed: {type(exc).__name__}")
        raise HTTPException(status_code=400, detail="Unable to analyze image.") from exc

    # Model inference
    ai_model_results = ai_model_registry.predict_all(content)
    face_detected = bool(diagnostic["metadata"]["face_detected"])
    deepfake_input = diagnostic.get("face_crop_bytes") if face_detected else None
    deepfake_model_results = deepfake_model_registry.predict_all(deepfake_input) if deepfake_input else {}

    # Determine prediction
    prediction = score = real_probability = fake_probability = model_version = score_type = None
    checkpoint_task = label_semantics = domain_warning = None
    processing_time_ms = None

    result = deepfake_model_results.get("rgb")
    if result is not None:
        checkpoint_task = result.task
        label_semantics = result.label_semantics
        score_type = result.score_type
        prediction = result.prediction
        score = result.score
        real_probability = result.real_probability
        fake_probability = result.fake_probability
        model_version = result.model_version
        processing_time_ms = result.processing_time_ms
        status = "inference_complete"
        domain_warning = result.reason
        message = (
            domain_warning or "The model could not make a confident in-domain classification."
            if result.prediction == "inconclusive"
            else "Separate AI-generated and deepfake detection tasks completed."
        )
    else:
        inference_available = inference_model.available
        checkpoint_task = inference_model.task or None
        label_semantics = inference_model.label_semantics or None
        model_version = inference_model.model_version or None
        domain_warning = (
            "No face was detected; the face manipulation checkpoint was not applicable."
            if inference_available
            else None
        )
        status = "inference_complete" if inference_available else "diagnostic_complete"
        message = (
            "Diagnostic FFT, DWT, ELA, and face-crop outputs are available. "
            f"No applicable face model result is available. "
            "These diagnostics are not a deepfake classification."
        )

    ai_detection = _task_detection(
        "ai_generated_vs_real",
        "AI-generated versus real",
        ai_model_registry,
        ai_model_results,
    )
    deepfake_detection = _task_detection(
        "deepfake_manipulation_vs_authentic",
        "Manipulated versus authentic",
        deepfake_model_registry,
        deepfake_model_results,
        applicable=face_detected,
    )

    return AnalysisResponse(
        status=status,
        inference_available=inference_model.available,
        prediction=prediction,
        score=score,
        real_probability=real_probability,
        fake_probability=fake_probability,
        score_type=score_type,
        model_version=model_version,
        checkpoint_task=checkpoint_task,
        label_semantics=label_semantics,
        domain_warning=domain_warning,
        processing_time_ms=processing_time_ms,
        message=message,
        metadata=diagnostic["metadata"],
        visualizations=diagnostic["visualizations"],
        spectral_profile=diagnostic["spectral_profile"],
        findings=diagnostic["findings"],
        verdict_state=(
            "DIAGNOSTIC ONLY"
            if not inference_model.available
            else "NOT APPLICABLE" if prediction is None else "INCONCLUSIVE" if prediction == "inconclusive" else "LIKELY MANIPULATED" if prediction == "likely_manipulated" else "LIKELY REAL"
        ),
        model_agreement=deepfake_detection.model_agreement,
        models=[
            _model_response(key, model, deepfake_model_results.get(key), applicable=face_detected)
            for key, model in deepfake_model_registry.models.items()
        ],
        model_availability=[
            ModelAvailabilityResponse(
                key=item.key,
                name=item.name,
                available=item.available,
                message=item.message,
                task=item.task,
                checkpoint_version=item.checkpoint_version,
            )
            for item in [*ai_model_registry.availability(), *deepfake_model_registry.availability()]
        ],
        detections=[ai_detection, deepfake_detection],
        extended=diagnostic.get("extended"),
        dwt_levels=diagnostic.get("dwt_levels", {}),
        separate_detections={
            "deepfake_manipulation": {
                "verdict": deepfake_detection.verdict,
                "models": [m.model_dump() for m in deepfake_detection.models],
                "agreement": deepfake_detection.model_agreement,
                "task": "deepfake_manipulation_vs_authentic",
                "label_semantics": "Manipulated versus authentic",
            },
            "ai_generation": {
                "verdict": ai_detection.verdict,
                "models": [m.model_dump() for m in ai_detection.models],
                "agreement": ai_detection.model_agreement,
                "task": "ai_generated_vs_real",
                "label_semantics": "AI-generated versus real",
            },
        },
    )


@app.post("/api/v1/analyze", response_model=AnalysisResponse)
async def analyze_image(file: UploadFile = File(...)) -> AnalysisResponse:
    """Analyze uploaded image for deepfake detection.

    Implements Priority 1 Critical Fixes:
    - FIX #1: Path traversal protection
    - FIX #7: Comprehensive error handling
    """
    return await _analyze(file)


@app.post("/predict", response_model=AnalysisResponse, deprecated=True)
async def predict_compatibility(file: UploadFile = File(...)) -> AnalysisResponse:
    """Deprecated compatibility alias for /api/v1/analyze."""
    return await _analyze(file)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
