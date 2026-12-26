import asyncio
import io
import logging
import os
import re
import sys
import time
import uuid
import warnings
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Optional

# Ensure repository root is on sys.path so 'backend' package resolves cleanly from any working directory
_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from PIL import Image, UnidentifiedImageError
import cv2

from .config import settings
from .auth import AuthenticatedPrincipal, get_optional_principal
from .forensics import analyze_image_bytes
from .model_inference import InferenceResult, RGBBaselineInference
from .model_registry import (
    FFTBaselineInference,
    FusionBaselineInference,
    ModelRegistry,
    TaskModelRegistry,
)
from .schemas import (
    AnalysisResponse,
    ErrorResponse,
    HealthResponse,
    ModelAvailabilityResponse,
    ModelResultResponse,
    TaskDetectionResponse,
)
from .storage.image_info import (
    ALLOWED_CONTENT_TYPES,
    ImageValidationError,
    inspect_image,
)
from .logging_utils import install_secret_redaction
from .persistence_service import (
    CheckpointLoadError,
    ModelVersionNotRegisteredError,
    load_model_versions,
    persist_analysis,
    persist_retained_upload,
)
from .routes.analyses import router as analyses_router
from .routes.auth import router as auth_router

# Install the secret-redaction log filter on the root logger at startup so no
# presigned URL, AWS signature/credential/token, or DB user:password leaks
# into logs. Idempotent; safe to call more than once.
install_secret_redaction()

logger = logging.getLogger(__name__)


def _validate_image(data: bytes, content_type: str) -> tuple[int, int, str]:
    # Single source of truth for image validation: the shared storage layer.
    try:
        return inspect_image(data, content_type, settings)
    except ImageValidationError as exc:
        logger.info("Rejected image upload: %s", exc.detail)
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

# Sanitize filename: remove path components and keep only safe filename characters
_FILENAME_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9._-]")


def _sanitize_filename(filename: str) -> str:
    """Remove path traversal characters and keep only safe filename characters."""
    # First, take only the basename (removes any directory components)
    basename = os.path.basename(filename)
    # Remove any remaining unsafe characters
    safe = _FILENAME_SANITIZE_RE.sub("_", basename)
    # Ensure we don't end up with an empty filename
    if not safe or safe in (".", ".."):
        return "uploaded_image"
    return safe

# ---------------------------------------------------------------------------
# Lifespan: load owner-registered model versions (Task 16)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan.

    On startup, when ``persistence_enabled`` is True, loads every configured
    checkpoint's already-registered ID from ``model_versions`` using the
    read-only app role. Missing registrations or unsafe checkpoints abort
    startup.

    On shutdown the database engine is disposed.
    """
    app.state.model_version_map: dict[str, str] = {}

    if getattr(settings, "persistence_enabled", False):
        from .db.session import dispose_engine

        try:
            # ai_model_registry and deepfake_model_registry are module-level
            # names defined later in this file; Python resolves them at
            # call time, so the forward reference is safe.
            app.state.model_version_map = await load_model_versions(
                [ai_model_registry, deepfake_model_registry]
            )
            logger.info("Owner-registered model versions loaded successfully")
        except (CheckpointLoadError, ModelVersionNotRegisteredError) as exc:
            logger.critical("Application startup aborted: %s", exc)
            raise

    yield

    if getattr(settings, "persistence_enabled", False):
        from .db.session import dispose_engine

        await dispose_engine()
        logger.info("Async database engine disposed")

    from .redis_client import close_redis_client

    close_redis_client()
    logger.info("Shared Redis client closed")


app = FastAPI(
    title="SpectraGuard: Frequency-Aware Image Deepfake Detection API",
    version="1.0.0",
    description="Frequency-aware image deepfake detection API with diagnostic spatial, Fourier, and wavelet analysis.",
    lifespan=lifespan,
)
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

from .rate_limiter import RateLimiter
from .result_cache import ResultCache

# Rate limiting and cache instances (Task 18)
rate_limiter = RateLimiter()
result_cache = ResultCache()

# Phase 9: Load verified model checkpoint if configured
inference_model = (
    RGBBaselineInference(
        settings.deepfake_rgb_model_checkpoint_path,
        settings.model_version,
    )
    if settings.deepfake_rgb_model_checkpoint_path
    else RGBBaselineInference("", "")
)
ai_model_registry = ModelRegistry(
    {
        "rgb": RGBBaselineInference(settings.ai_rgb_model_checkpoint_path, ""),
        "fft": FFTBaselineInference("fft", "FFT ResNet-18", settings.ai_fft_model_checkpoint_path, ""),
        "fusion": FusionBaselineInference(
            "fusion", "RGB + FFT Fusion", settings.ai_fusion_model_checkpoint_path, ""
        ),
    },
    expected_tasks={"ai_generated_vs_real"},
)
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
    expected_tasks={"face_manipulation"},
)

# Phase 12: Task registry maps each task to its checkpoint, contract, label map and threshold
task_model_registry = TaskModelRegistry(
    checkpoint_paths={
        "ai_generated_vs_real": settings.ai_rgb_model_checkpoint_path,
        "face_manipulation": settings.deepfake_rgb_model_checkpoint_path,
    },
    default_checkpoint_path=None,
    fallback_default_task="face_manipulation",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_frontend_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Accept", "Authorization", "Content-Type"],
    # Security: warn about dangerous origins
    # "null" origin comes from file:// URLs - avoid in production
)


# Include history routes (Task 17)
app.include_router(analyses_router)
app.include_router(auth_router)


@app.middleware("http")
async def security_headers(request: Request, call_next):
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
    return response


@app.exception_handler(HTTPException)
async def http_exception_handler(_: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(detail=str(exc.detail)).model_dump(),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled request failure for %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(detail="The server could not complete the request.").model_dump(),
    )


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    dependencies: dict[str, str] = {}

    if settings.persistence_enabled:
        from .db.session import check_db_health

        try:
            database_health = await asyncio.wait_for(check_db_health(), timeout=5.0)
            dependencies["postgresql"] = (
                "connected" if database_health["healthy"] else "unavailable"
            )
        except asyncio.TimeoutError:
            logger.warning("PostgreSQL health check timed out")
            dependencies["postgresql"] = "unavailable"
    else:
        dependencies["postgresql"] = "disabled"

    from .redis_client import redis_client

    if settings.redis_url:
        if redis_client is None:
            dependencies["redis"] = "unavailable"
        else:
            try:
                await asyncio.wait_for(
                    asyncio.to_thread(redis_client.ping),
                    timeout=1.0,
                )
                dependencies["redis"] = "connected"
            except Exception as exc:
                logger.warning("Redis health check failed (%s)", type(exc).__name__)
                dependencies["redis"] = "unavailable"
    else:
        dependencies["redis"] = "disabled"

    if settings.s3_enabled:
        try:
            from .storage import build_store

            storage_healthy = await asyncio.wait_for(
                build_store(settings).ping(),
                timeout=5.0,
            )
            dependencies["object_storage"] = (
                "connected" if storage_healthy else "unavailable"
            )
        except Exception as exc:
            logger.warning("Object storage health check failed (%s)", type(exc).__name__)
            dependencies["object_storage"] = "unavailable"
    else:
        dependencies["object_storage"] = "disabled"

    if settings.r2_enabled:
        try:
            from .r2 import R2ArtifactStore

            await asyncio.wait_for(
                asyncio.to_thread(R2ArtifactStore(settings).verify_connection),
                timeout=5.0,
            )
            dependencies["dataset_storage"] = "connected"
        except Exception as exc:
            logger.warning("Dataset storage health check failed (%s)", type(exc).__name__)
            dependencies["dataset_storage"] = "unavailable"
    else:
        dependencies["dataset_storage"] = "disabled"

    degraded = any(value == "unavailable" for value in dependencies.values())
    return HealthResponse(
        status="degraded" if degraded else "ok",
        service="spectraguard-image-deepfake-detector",
        mode="image-forensics",
        version="1.0.0",
        inference_available=inference_model.available,
        dependencies=dependencies,
    )


def _model_response(
    key: str,
    model: object,
    result: object | None,
    *,
    applicable: bool = True,
) -> ModelResultResponse:
    status = "loaded" if result is not None else ("not_applicable" if not applicable else "unavailable")
    reason = (
        result.reason
        if result
        else ("No face was detected; the face manipulation model was not run." if not applicable else model.status_message)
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


def _task_detection(
    task: str,
    label_semantics: str,
    registry: ModelRegistry,
    results: dict[str, object],
    *,
    applicable: bool = True,
) -> TaskDetectionResponse:
    responses = [
        _model_response(key, model, results.get(key), applicable=applicable)
        for key, model in registry.models.items()
    ]
    # Count the positive-class verdict per task: the AI task's models emit
    # ``likely_ai_generated`` (RGB, FFT and fusion all agree), the face task's
    # emit ``likely_manipulated``. Including the task-specific label keeps the
    # agreement count correct instead of silently dropping it.
    positive_label = "likely_ai_generated" if "ai_generated" in task else "likely_manipulated"
    predictions = [
        result.prediction
        for result in results.values()
        if result.prediction in {"likely_real", positive_label}
    ]
    if not predictions:
        verdict = "NOT APPLICABLE" if not applicable else ("MODEL UNAVAILABLE" if not results else "INCONCLUSIVE")
    else:
        fake_count = predictions.count(positive_label)
        real_count = predictions.count("likely_real")
        if fake_count == real_count:
            verdict = "INCONCLUSIVE"
        elif fake_count > real_count:
            verdict = "LIKELY AI-GENERATED" if task == "ai_generated_vs_real" else "LIKELY MANIPULATED"
        else:
            verdict = "LIKELY REAL" if task == "ai_generated_vs_real" else "LIKELY AUTHENTIC"
    agreement = None
    if len(predictions) >= 2:
        agreement = "agree" if len(set(predictions)) == 1 else "disagree"
    available = bool(results)
    if not available:
        warning = "No trained checkpoint is configured for this detection task."
    elif any(not response.calibrated for response in responses if response.available):
        warning = "Scores are uncalibrated model outputs, not validated probabilities."
    else:
        warning = None
    return TaskDetectionResponse(
        task=task,
        label_semantics=label_semantics,
        verdict=verdict,
        available=available,
        model_agreement=agreement,
        models=responses,
        warning=warning,
    )


def _restore_cached_model_results(
    payload: object,
) -> Optional[dict[str, InferenceResult]]:
    if not isinstance(payload, dict):
        return None

    restored = {}
    for key, result in payload.items():
        if not isinstance(key, str) or not isinstance(result, dict):
            return None
        try:
            restored[key] = InferenceResult(**result)
        except (TypeError, ValueError):
            return None
    return restored


async def _analyze(
    file: UploadFile,
    request: Request,
    owner_id: Optional[str] = None,
) -> AnalysisResponse:
    # Task 18: Rate limiting check via Redis (with local fallback)
    client_ip = (
        request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
        or (request.client.host if request.client else "127.0.0.1")
    )
    # Offload the blocking sync Redis round-trip to a worker thread so the
    # event loop is not stalled for every concurrent request (STOR-003).
    allowed, retry_after = await asyncio.to_thread(rate_limiter.allow, client_ip)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )

    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")
    content = await file.read(settings.max_upload_bytes + 1)
    input_width, input_height, _ = _validate_image(content, file.content_type or "")
    input_content_type = (file.content_type or "").strip().lower()
    try:
        diagnostic = analyze_image_bytes(content, _sanitize_filename(file.filename))
    except (OSError, ValueError, UnidentifiedImageError, cv2.error) as exc:
        logger.info("Image analysis failed: %s", type(exc).__name__)
        raise HTTPException(status_code=400, detail="Unable to analyze image.") from exc

    # Phase 12: Resolve the task via the task registry.
    requested_task = request.query_params.get("task") if request else None
    try:
        resolved_task = task_model_registry.resolve_task(requested_task)
        task_model_registry.validate_checkpoint_task(resolved_task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # Phase 9 & Task 18: Result cache lookup or real inference
    prediction = score = real_probability = fake_probability = model_version = score_type = None
    checkpoint_task = label_semantics = domain_warning = None
    processing_time_ms = None
    in_domain = warning = None

    content_sha256 = diagnostic["metadata"]["sha256"]
    face_detected = bool(diagnostic["metadata"]["face_detected"])
    primary_model_key = f"rgb:{inference_model.checkpoint_path.stem}" if (inference_model and inference_model.checkpoint_path) else "rgb:default"
    model_version_map = getattr(request.app.state, "model_version_map", {})
    model_version_id = model_version_map.get(primary_model_key, primary_model_key)

    cached_inference = await asyncio.to_thread(
        result_cache.get, model_version_id, content_sha256
    )
    if cached_inference is not None:
        ai_model_results = _restore_cached_model_results(
            cached_inference.get("ai_model_results")
            if isinstance(cached_inference, dict)
            else None
        )
        deepfake_model_results = _restore_cached_model_results(
            cached_inference.get("deepfake_model_results")
            if isinstance(cached_inference, dict)
            else None
        )
        if (
            ai_model_results is None
            or deepfake_model_results is None
            or "score_type" not in cached_inference
            or not isinstance(cached_inference.get("message"), str)
        ):
            logger.info("Ignoring incomplete cached inference details")
            cached_inference = None

    if cached_inference is not None:
        prediction = cached_inference.get("prediction")
        score = cached_inference.get("score")
        real_probability = cached_inference.get("real_probability")
        fake_probability = cached_inference.get("fake_probability")
        score_type = cached_inference.get("score_type")
        model_version = cached_inference.get("model_version")
        checkpoint_task = cached_inference.get("checkpoint_task")
        label_semantics = cached_inference.get("label_semantics")
        domain_warning = cached_inference.get("domain_warning")
        in_domain = cached_inference.get("in_domain")
        warning = cached_inference.get("warning")
        processing_time_ms = cached_inference.get("processing_time_ms", 0.0)
        status = "inference_complete"
        inference_available = True
        ai_availability = ai_model_registry.availability()
        deepfake_availability = deepfake_model_registry.availability()
        message = cached_inference["message"]
    else:
        ai_model_results = ai_model_registry.predict_all(content)
        deepfake_input = diagnostic["face_crop_bytes"] if face_detected else None
        deepfake_model_results = (
            deepfake_model_registry.predict_all(deepfake_input)
            if deepfake_input is not None
            else {}
        )
        inference_available = inference_model.available
        ai_availability = ai_model_registry.availability()
        deepfake_availability = deepfake_model_registry.availability()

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
            in_domain = result.in_domain
            warning = result.warning
            processing_time_ms = result.processing_time_ms
            status = "inference_complete"
            domain_warning = result.reason
            if result.prediction == "inconclusive":
                message = domain_warning or "The model could not make a confident in-domain classification."
            else:
                message = "Separate AI-generated and deepfake detection tasks completed."

            # Cache the successful inference result (offloaded so the blocking
            # Redis SETEX never stalls the event loop — STOR-003).
            await asyncio.to_thread(
                result_cache.set,
                model_version_id,
                content_sha256,
                {
                    "prediction": prediction,
                    "score": score,
                    "real_probability": real_probability,
                    "fake_probability": fake_probability,
                    "model_version": model_version,
                    "checkpoint_task": checkpoint_task,
                    "label_semantics": label_semantics,
                    "domain_warning": domain_warning,
                    "in_domain": in_domain,
                    "warning": warning,
                    "processing_time_ms": processing_time_ms,
                    "score_type": score_type,
                    "message": message,
                    "ai_model_results": {
                        key: asdict(model_result)
                        for key, model_result in ai_model_results.items()
                    },
                    "deepfake_model_results": {
                        key: asdict(model_result)
                        for key, model_result in deepfake_model_results.items()
                    },
                },
            )
        else:
            # When the model is unavailable, model_version must be None (not an unloaded checkpoint path).
            checkpoint_task = inference_model.task or None
            label_semantics = inference_model.label_semantics or None
            model_version = inference_model.model_version if inference_available else None
            score_type = None
            domain_warning = (
                "No face was detected; the face manipulation checkpoint was not applicable."
                if inference_available
                else None
            )
            status = "inference_complete" if inference_available else "diagnostic_complete"
            message = (
                "Diagnostic FFT, DWT, ELA, and face-crop outputs are available. "
                f"No applicable face model result is available ({inference_model.status_message}). "
                "These diagnostics are not a classification."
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
    model_responses = [
        _model_response(
            key,
            model,
            deepfake_model_results.get(key),
            applicable=face_detected,
        )
        for key, model in deepfake_model_registry.models.items()
    ]
    model_agreement = deepfake_detection.model_agreement
    if not inference_available:
        verdict_state = "DIAGNOSTIC ONLY"
    elif prediction is None:
        verdict_state = "NOT APPLICABLE"
    elif prediction == "inconclusive":
        verdict_state = "INCONCLUSIVE"
    elif prediction == "likely_manipulated":
        verdict_state = "LIKELY MANIPULATED"
    else:
        verdict_state = "LIKELY REAL"

    # Phase 16: only expose an analysis ID after its database row commits.
    persistence_enabled = getattr(settings, "persistence_enabled", False)
    analysis_id = str(uuid.uuid4()) if persistence_enabled else None

    response = AnalysisResponse(
        id=analysis_id,
        persisted=False,
        status=status,
        inference_available=inference_available,
        task=resolved_task,
        prediction=prediction,
        score=score,
        real_probability=real_probability,
        fake_probability=fake_probability,
        score_type=score_type,
        model_version=model_version,
        checkpoint_task=checkpoint_task,
        label_semantics=label_semantics,
        domain_warning=domain_warning,
        in_domain=in_domain,
        warning=warning,
        processing_time_ms=processing_time_ms,
        message=message,
        metadata=diagnostic["metadata"],
        visualizations=diagnostic["visualizations"],
        spectral_profile=diagnostic["spectral_profile"],
        findings=diagnostic["findings"],
        verdict_state=verdict_state,
        model_agreement=model_agreement,
        models=model_responses,
        model_availability=[
            ModelAvailabilityResponse(
                key=item.key,
                name=item.name,
                available=item.available,
                message=item.message,
                task=item.task,
                checkpoint_version=item.checkpoint_version,
            )
            for item in [*ai_availability, *deepfake_availability]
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

    # Commit the history row and artifact metadata before returning. Attempt
    # image retention afterward so an object-store outage cannot undo the row.
    if persistence_enabled and analysis_id:
        model_version_map = getattr(request.app.state, "model_version_map", {})
        response.persisted = await persist_analysis(
            analysis_id=analysis_id,
            response=response,
            model_version_map=model_version_map,
            owner_id=owner_id,
            content_type=input_content_type,
            width=input_width,
            height=input_height,
            content_bytes=content,
            settings=settings,
        )
        if response.persisted:
            await persist_retained_upload(
                analysis_id,
                response.metadata.filename,
                content,
                input_content_type,
                settings,
                owner_id=owner_id,
                width=input_width,
                height=input_height,
            )
        else:
            response.id = None

    return response


@app.post("/api/v1/analyze", response_model=AnalysisResponse)
@limiter.limit("10/minute")  # 10 uploads per minute per IP
async def analyze_image(
    request: Request,
    file: UploadFile = File(...),
    principal: Optional[AuthenticatedPrincipal] = Depends(get_optional_principal),
) -> AnalysisResponse:
    return await _analyze(
        file,
        request,
        owner_id=principal.subject if principal is not None else None,
    )


@app.post(
    "/predict",
    response_model=AnalysisResponse,
    deprecated=True,
)
@limiter.limit("10/minute")
async def predict_compatibility(
    request: Request,
    file: UploadFile = File(...),
    principal: Optional[AuthenticatedPrincipal] = Depends(get_optional_principal),
) -> AnalysisResponse:
    """Deprecated compatibility alias for /api/v1/analyze."""

    return await _analyze(
        file,
        request,
        owner_id=principal.subject if principal is not None else None,
    )


@app.get("/{frontend_path:path}", include_in_schema=False)
async def serve_frontend(frontend_path: str):
    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    index_file = frontend_dist / "index.html"
    if not index_file.is_file():
        raise HTTPException(status_code=404, detail="Not Found")

    if frontend_path in {"api", "docs", "redoc", "openapi.json"} or frontend_path.startswith(
        ("api/", "docs/", "redoc/")
    ):
        raise HTTPException(status_code=404, detail="Not Found")

    requested_file = (frontend_dist / frontend_path).resolve()
    try:
        requested_file.relative_to(frontend_dist.resolve())
    except ValueError:
        raise HTTPException(status_code=404, detail="Not Found") from None

    if requested_file.is_file():
        return FileResponse(requested_file)
    return FileResponse(index_file)
