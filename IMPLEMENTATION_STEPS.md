# Hybrid Database Architecture - Complete Implementation Steps

## Overview
This guide walks you through implementing a production-grade hybrid architecture combining PostgreSQL, Redis, and S3/MinIO for your deepfake detector project.

**Total Implementation Time: ~3 hours**

---

## PHASE 1: Setup & Dependencies (15 minutes)

### Step 1.1: Install Required Packages

```bash
# Navigate to project root
cd E:\Projects\Deepfake\ detector

# Install all dependencies
pip install -r requirements.txt

# Verify installations
python -c "import sqlalchemy, redis, boto3; print('✓ All packages installed')"
```

**Expected Output:**
```
✓ All packages installed
```

---

### Step 1.2: Start Infrastructure Services

You have two options:

#### Option A: Docker Compose (Recommended)

```bash
# Start all services in background
docker-compose up -d

# Verify services are healthy
docker-compose ps

# Check database connection
docker exec deepfake_postgres psql -U deepfake_user -d deepfake_detector -c "SELECT 1"

# Check Redis
docker exec deepfake_redis redis-cli ping

# Check MinIO
curl -I http://localhost:9000
```

**Expected Output:**
```
CONTAINER ID   IMAGE                    STATUS              PORTS
abc123...      postgres:16-alpine       Up 1 minute         0.0.0.0:5432->5432/tcp
def456...      redis:7-alpine           Up 1 minute         0.0.0.0:6379->6379/tcp
ghi789...      minio/minio:latest       Up 1 minute         0.0.0.0:9000->9000/tcp, 0.0.0.0:9001->9001/tcp
```

**Access Points:**
- PostgreSQL: `localhost:5432`
- Redis: `localhost:6379`
- MinIO API: `http://localhost:9000`
- MinIO Console: `http://localhost:9001` (admin/minioadmin)

#### Option B: Manual Setup (Local Installation)

```bash
# PostgreSQL
# 1. Download & install from: https://www.postgresql.org/download/windows/
# 2. During setup, set:
#    - Username: deepfake_user
#    - Password: deepfake_password
#    - Port: 5432
# 3. Create database:
createdb -U deepfake_user -h localhost deepfake_detector

# Redis
# 1. Download from: https://github.com/microsoftarchive/redis/releases
# 2. Or use Windows Subsystem for Linux (WSL):
wsl sudo apt-get install redis-server
wsl redis-server --port 6379

# MinIO
# 1. Download from: https://dl.min.io/server/minio/release/windows-amd64/minio.exe
# 2. Run: minio.exe server D:\minio-data
```

---

## PHASE 2: Database Initialization (20 minutes)

### Step 2.1: Create Alembic Migration Environment

```bash
# Navigate to backend directory
cd backend

# Initialize Alembic (if not already done)
alembic init migrations

# Configure alembic.ini - set sqlalchemy.url to your DATABASE_URL
# Modify: migrations/env.py
```

**Update migrations/env.py:**
```python
# Add this import at the top
from app.database import Base

# In the get_migrations_context() function, add:
target_metadata = Base.metadata
```

### Step 2.2: Generate Initial Migration

```bash
# Auto-generate migration based on models
alembic revision --autogenerate -m "Initial schema creation: predictions, models, tasks, metrics"

# Review generated migration file (check migrations/versions/*.py)

# Apply migration
alembic upgrade head
```

**Verify Database Tables:**
```bash
# Connect to PostgreSQL
psql -U deepfake_user -d deepfake_detector -h localhost

# List tables
\dt

# Expected tables:
# - predictions
# - model_results
# - task_detections
# - model_performance_logs
# - system_metrics
# - audit_logs

# Exit
\q
```

### Step 2.3: Verify Database Connection

```bash
# Create test script
# File: backend/test_db_connection.py

from app.db_session import db_config, check_db_health

health = check_db_health()
print(health)
# Expected: {"healthy": True, "status": "connected", ...}
```

```bash
# Run test
python backend/test_db_connection.py
```

---

## PHASE 3: Redis Cache Setup (10 minutes)

### Step 3.1: Test Redis Connection

```bash
# Create test script
# File: backend/test_redis_connection.py

from app.redis_cache import redis_cache

health = redis_cache.check_health()
print(health)
# Expected: {"healthy": True, "status": "connected", ...}

stats = redis_cache.get_cache_stats()
print(stats)
```

```bash
# Run test
python backend/test_redis_connection.py
```

### Step 3.2: Verify Redis Operations

```bash
# Test cache operations
# File: backend/test_redis_ops.py

from app.redis_cache import redis_cache

# Test set/get
sha256 = "abc123def456"
test_data = {"prediction": "real", "score": 0.95}

redis_cache.cache_prediction(sha256, test_data)
cached = redis_cache.get_prediction_by_hash(sha256)
print(f"Cached data: {cached}")
# Expected: {"prediction": "real", "score": 0.95}

# Test metrics
redis_cache.increment_metric("test_metric", 5)
value = redis_cache.get_metric("test_metric")
print(f"Metric value: {value}")
# Expected: 5
```

```bash
# Run test
python backend/test_redis_ops.py
```

---

## PHASE 4: S3/MinIO Storage Setup (15 minutes)

### Step 4.1: Create MinIO Bucket (via GUI)

1. Open MinIO Console: http://localhost:9001
2. Login: `minioadmin` / `minioadmin`
3. Click **Create Bucket**
4. Create buckets:
   - `deepfake-detector` (main bucket)
   - `deepfake-detector-backups` (backup bucket)

### Step 4.2: Test S3 Connection

```bash
# Create test script
# File: backend/test_s3_connection.py

from app.storage_manager import storage_manager

health = storage_manager.check_health()
print(health)
# Expected: {"storage_type": "hybrid", "s3_enabled": true, ...}
```

```bash
# Run test
python backend/test_s3_connection.py
```

### Step 4.3: Test Upload/Download Operations

```bash
# Create test script
# File: backend/test_s3_ops.py

from app.storage_manager import storage_manager

# Test image upload
image_bytes = b"fake image data"
sha256 = "abc123def456"
result = storage_manager.upload_image(image_bytes, "test.jpg", sha256)
print(f"Upload result: {result}")
# Expected: success=True, s3_key="images/2026/11/25/abc123de/test.jpg"

# Test download
download = storage_manager.download_object(result.s3_key)
print(f"Downloaded: {len(download.data)} bytes")
```

```bash
# Run test
python backend/test_s3_ops.py
```

---

## PHASE 5: Update Main API (45 minutes)

### Step 5.1: Update config.py

✅ Already done in Phase 1 setup

### Step 5.2: Modify main.py for Persistence

Create a new file: `backend/app/main_with_persistence.py`

```python
"""Updated main.py with database persistence."""

import io
import logging
import os
import re
import sys
import time
import warnings
from pathlib import Path
from typing import Callable, Any
from collections import defaultdict

_repo_root = str(Path(__file__).resolve().parents[2])
if _repo_root not in sys.path:
    sys.path.insert(0, _repo_root)

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from sqlalchemy.orm import Session
from PIL import Image, UnidentifiedImageError
import cv2

from .config import settings
from .forensics import analyze_image_bytes
from .model_inference import RGBBaselineInference
from .model_registry import FFTBaselineInference, FusionBaselineInference, ModelRegistry
from .schemas import (
    AnalysisResponse,
    ErrorResponse,
    HealthResponse,
    ModelAvailabilityResponse,
    ModelResultResponse,
    TaskDetectionResponse,
)

# NEW IMPORTS FOR DATABASE & STORAGE
from .db_session import get_db, init_db, check_db_health
from .redis_cache import redis_cache
from .storage_manager import storage_manager
from .service import PredictionService
from .analytics import AnalyticsService

logger = logging.getLogger(__name__)

ALLOWED_CONTENT_TYPES = {
    "image/jpeg": {"JPEG"},
    "image/png": {"PNG"},
    "image/webp": {"WEBP"},
    "image/bmp": {"BMP"},
}

_FILENAME_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9._-]")


def _sanitize_filename(filename: str) -> str:
    """Remove path traversal characters and keep only safe filename characters."""
    basename = os.path.basename(filename)
    safe = _FILENAME_SANITIZE_RE.sub("_", basename)
    if not safe or safe in (".", ".."):
        return "uploaded_image"
    return safe


app = FastAPI(
    title="SpectraGuard: Frequency-Aware Image Deepfake Detection API",
    version="1.0.0",
    description="Frequency-aware image deepfake detection API with hybrid persistence layer.",
)

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Initialize database on startup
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
    expected_tasks={"cifake"},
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
    expected_tasks={"faceforensicspp", "forgerynet"},
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_frontend_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Accept", "Content-Type"],
)


@app.on_event("startup")
async def startup_event():
    """Initialize database on application startup."""
    try:
        init_db()
        logger.info("Database initialized successfully")
    except Exception as exc:
        logger.error(f"Database initialization failed: {exc}")
        raise


@app.on_event("shutdown")
async def shutdown_event():
    """Clean up connections on shutdown."""
    redis_cache.close()
    logger.info("Application shutdown complete")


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
def health(db: Session = Depends(get_db)) -> HealthResponse:
    """Health check including database and cache status."""
    db_health = check_db_health()
    cache_health = redis_cache.check_health()
    storage_health = storage_manager.check_health()
    
    return HealthResponse(
        status="ok" if all([db_health.get("healthy"), cache_health.get("healthy"), storage_health.get("s3_healthy", True)]) else "degraded",
        service="spectraguard-image-deepfake-detector",
        mode="image-forensics-with-persistence",
        version="1.0.0",
        inference_available=inference_model.available,
    )


@app.get("/api/v1/health/database")
def health_database(db: Session = Depends(get_db)):
    """Check database health."""
    return check_db_health()


@app.get("/api/v1/health/cache")
def health_cache():
    """Check cache health."""
    return redis_cache.check_health()


@app.get("/api/v1/health/storage")
def health_storage():
    """Check storage health."""
    return storage_manager.check_health()


def _validate_image(data: bytes, content_type: str) -> tuple[int, int, str]:
    """Validate uploaded image."""
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(data) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds the configured size limit.")
    if not content_type or not isinstance(content_type, str) or len(content_type) > 128:
        raise HTTPException(status_code=415, detail="Invalid content type header.")
    
    content_type = content_type.strip().lower()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported content type. Use JPEG, PNG, WEBP, or BMP.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            warnings.simplefilter("error", Image.DecompressionBombError)
            with Image.open(io.BytesIO(data)) as image:
                image.verify()
            with Image.open(io.BytesIO(data)) as image:
                image_format = image.format
                width, height = image.size
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        logger.info("Rejected invalid image upload: %s", type(exc).__name__)
        raise HTTPException(status_code=400, detail="Invalid or corrupt image.") from exc

    if image_format not in ALLOWED_CONTENT_TYPES[content_type]:
        raise HTTPException(status_code=415, detail="Image content does not match the declared content type.")
    if width > settings.max_image_width or height > settings.max_image_height:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the configured limit.")
    if width * height > settings.max_image_pixels:
        raise HTTPException(status_code=413, detail="Image pixel count exceeds the configured limit.")
    
    return width, height, image_format


def _model_response(key: str, model: object, result: object | None, *, applicable: bool = True) -> ModelResultResponse:
    """Generate model response."""
    status = "loaded" if result is not None else ("not_applicable" if not applicable else "unavailable")
    reason = (
        result.reason if result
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


def _task_detection(task: str, label_semantics: str, registry: ModelRegistry, results: dict[str, object], *, applicable: bool = True) -> TaskDetectionResponse:
    """Generate task detection response."""
    responses = [
        _model_response(key, model, results.get(key), applicable=applicable)
        for key, model in registry.models.items()
    ]
    predictions = [
        result.prediction
        for result in results.values()
        if result.prediction in {"likely_real", "likely_manipulated"}
    ]
    if not predictions:
        verdict = "NOT APPLICABLE" if not applicable else ("MODEL UNAVAILABLE" if not results else "INCONCLUSIVE")
    else:
        fake_count = predictions.count("likely_manipulated")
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


async def _analyze(file: UploadFile, db: Session) -> AnalysisResponse:
    """Core analysis logic with persistence."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected.")
    
    content = await file.read(settings.max_upload_bytes + 1)
    _validate_image(content, file.content_type or "")
    
    try:
        diagnostic = analyze_image_bytes(content, _sanitize_filename(file.filename))
    except (OSError, ValueError, UnidentifiedImageError, cv2.error) as exc:
        logger.info("Image analysis failed: %s", type(exc).__name__)
        raise HTTPException(status_code=400, detail="Unable to analyze image.") from exc

    # Analysis logic (from original main.py)
    prediction = score = real_probability = fake_probability = model_version = score_type = None
    checkpoint_task = label_semantics = domain_warning = None
    processing_time_ms = None
    
    ai_model_results = ai_model_registry.predict_all(content)
    face_detected = bool(diagnostic["metadata"]["face_detected"])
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
        processing_time_ms = result.processing_time_ms
        status = "inference_complete"
        domain_warning = result.reason
        if result.prediction == "inconclusive":
            message = domain_warning or "The model could not make a confident in-domain classification."
        else:
            message = "Separate AI-generated and deepfake detection tasks completed."
    else:
        checkpoint_task = inference_model.task or None
        label_semantics = inference_model.label_semantics or None
        model_version = inference_model.model_version or None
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

    analysis_response = AnalysisResponse(
        status=status,
        inference_available=inference_available,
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

    # NEW: Save to database with persistence
    try:
        client_ip = request.client.host if hasattr(_analyze, 'request') else None
        user_agent = request.headers.get("user-agent") if hasattr(_analyze, 'request') else None
        
        PredictionService.save_prediction(
            db,
            analysis_response.model_dump(),
            content,
            client_ip=client_ip,
            user_agent=user_agent,
        )
        logger.info(f"Prediction saved to database: {diagnostic['metadata']['sha256'][:16]}...")
    except Exception as exc:
        logger.error(f"Failed to persist prediction: {exc}")
        # Don't fail the API response if persistence fails

    return analysis_response


@app.post("/api/v1/analyze", response_model=AnalysisResponse)
@limiter.limit("10/minute")
async def analyze_image(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)) -> AnalysisResponse:
    """Analyze image for deepfakes with full persistence."""
    # Attach request to _analyze for client context
    _analyze.request = request
    return await _analyze(file, db)


@app.post("/predict", response_model=AnalysisResponse, deprecated=True)
@limiter.limit("10/minute")
async def predict_compatibility(request: Request, file: UploadFile = File(...), db: Session = Depends(get_db)) -> AnalysisResponse:
    """Deprecated compatibility alias for /api/v1/analyze."""
    _analyze.request = request
    return await _analyze(file, db)


# NEW ENDPOINTS FOR ANALYTICS

@app.get("/api/v1/analytics/dashboard")
def get_analytics_dashboard(db: Session = Depends(get_db), days: int = 7):
    """Get comprehensive dashboard statistics."""
    return AnalyticsService.get_dashboard_stats(db, days=days)


@app.get("/api/v1/analytics/models")
def get_model_comparison(db: Session = Depends(get_db), task: str | None = None):
    """Compare model performance."""
    return AnalyticsService.get_model_comparison(db, task=task)


@app.get("/api/v1/analytics/trends")
def get_verdict_trends(db: Session = Depends(get_db), hours: int = 24):
    """Get verdict trends over time."""
    return AnalyticsService.get_verdict_trends(db, interval_hours=hours)
```

### Step 5.3: Replace Original main.py

```bash
# Backup original
cp backend/app/main.py backend/app/main.py.backup

# Replace with updated version
cp backend/app/main_with_persistence.py backend/app/main.py
```

---

## PHASE 6: Testing & Validation (45 minutes)

### Step 6.1: Run Unit Tests

```bash
# Create test file: backend/test_full_integration.py

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from app.database import Base
from app.db_session import db_config
from app.redis_cache import redis_cache
from app.storage_manager import storage_manager
from app.repository import PredictionRepository

@pytest.fixture
def test_db():
    """Create test database."""
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    SessionLocal = sessionmaker(bind=engine)
    return SessionLocal()

def test_database_connection():
    """Test database connection."""
    health = db_config.check_db_health()
    assert health["healthy"] == True

def test_redis_connection():
    """Test Redis connection."""
    health = redis_cache.check_health()
    assert health["healthy"] == True

def test_s3_connection():
    """Test S3 connection."""
    health = storage_manager.check_health()
    assert health.get("s3_healthy", True) == True

def test_prediction_creation(test_db):
    """Test creating prediction record."""
    from app.database_schemas import PredictionRecordCreate, ModelResultCreate, TaskDetectionCreate
    
    pred_data = PredictionRecordCreate(
        filename="test.jpg",
        sha256_hash="abc123",
        file_size_kb=100,
        width=256,
        height=256,
        face_detected=True,
        verdict_state="LIKELY REAL",
        inference_available=True,
        status="inference_complete"
    )
    
    model_results = [
        ModelResultCreate(
            model_key="rgb",
            model_name="RGB Model",
            prediction="likely_real",
            score=0.95,
            real_probability=0.95,
            fake_probability=0.05,
            available=True,
        )
    ]
    
    task_detections = [
        TaskDetectionCreate(
            task="deepfake_manipulation_vs_authentic",
            label_semantics="Manipulated versus authentic",
            verdict="LIKELY AUTHENTIC",
            available=True,
        )
    ]
    
    prediction = PredictionRepository.create_prediction(
        test_db, pred_data, model_results, task_detections
    )
    
    assert prediction.id is not None
    assert prediction.sha256_hash == "abc123"
    assert prediction.verdict_state == "LIKELY REAL"

# Run tests
# pytest backend/test_full_integration.py -v
```

```bash
# Run tests
pytest backend/test_full_integration.py -v
```

### Step 6.2: Manual API Testing

```bash
# Start the API
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

**In a new terminal, test endpoints:**

```bash
# Test health checks
curl http://localhost:8000/health
curl http://localhost:8000/api/v1/health/database
curl http://localhost:8000/api/v1/health/cache
curl http://localhost:8000/api/v1/health/storage

# Expected output for all: {"healthy": true, ...}

# Test analytics
curl http://localhost:8000/api/v1/analytics/dashboard
curl http://localhost:8000/api/v1/analytics/models
curl http://localhost:8000/api/v1/analytics/trends
```

### Step 6.3: Upload Test Image

```bash
# Using curl
curl -X POST http://localhost:8000/api/v1/analyze \
  -F "file=@path/to/test/image.jpg"

# Using Python
import requests

with open("test_image.jpg", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/analyze",
        files={"file": f}
    )
    print(response.json())
```

**Expected Response:**
```json
{
  "status": "inference_complete",
  "inference_available": true,
  "prediction": "likely_real",
  "verdict_state": "LIKELY REAL",
  "metadata": {...},
  "models": [{...}],
  ...
}
```

### Step 6.4: Verify Data Persistence

```bash
# Check database
psql -U deepfake_user -d deepfake_detector -h localhost

# Query predictions
SELECT id, filename, verdict_state, created_at FROM predictions ORDER BY created_at DESC LIMIT 10;

# Check model results
SELECT * FROM model_results ORDER BY created_at DESC LIMIT 5;

# Check Redis cache
redis-cli

> KEYS deepfake:prediction:*
> GET deepfake:prediction:<hash>

# Check S3
# Open MinIO console: http://localhost:9001
# Browse deepfake-detector bucket
```

---

## PHASE 7: Deployment Preparation (30 minutes)

### Step 7.1: Create Production Docker Image

Create: `Dockerfile`

```dockerfile
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY . .

# Run migrations
RUN alembic upgrade head

# Start API
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Step 7.2: Create Production Docker Compose

Create: `docker-compose.prod.yml`

```yaml
version: '3.8'

services:
  api:
    build: .
    container_name: deepfake_api_prod
    environment:
      DATABASE_URL: postgresql://deepfake_user:${DB_PASSWORD}@postgres:5432/deepfake_detector
      REDIS_URL: redis://redis:6379/0
      S3_ENDPOINT_URL: https://s3.amazonaws.com
      S3_REGION: us-east-1
      FILE_STORAGE_TYPE: s3
    ports:
      - "8000:8000"
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
    networks:
      - prod_network

  postgres:
    image: postgres:16-alpine
    container_name: deepfake_postgres_prod
    environment:
      POSTGRES_USER: deepfake_user
      POSTGRES_PASSWORD: ${DB_PASSWORD}
      POSTGRES_DB: deepfake_detector
    volumes:
      - postgres_data_prod:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U deepfake_user"]
      interval: 10s
      timeout: 5s
      retries: 5
    networks:
      - prod_network

  redis:
    image: redis:7-alpine
    container_name: deepfake_redis_prod
    volumes:
      - redis_data_prod:/data
    command: redis-server --appendonly yes --requirepass ${REDIS_PASSWORD}
    healthcheck:
      test: ["CMD", "redis-cli", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5
    networks:
      - prod_network

networks:
  prod_network:
    driver: bridge

volumes:
  postgres_data_prod:
  redis_data_prod:
```

### Step 7.3: Environment Variables for Production

Create: `.env.production`

```env
DATABASE_URL=postgresql://deepfake_user:SECURE_PASSWORD@postgres-host:5432/deepfake_detector
REDIS_URL=redis://:REDIS_PASSWORD@redis-host:6379/0
S3_ENABLED=true
S3_ENDPOINT_URL=https://your-s3-service
S3_ACCESS_KEY_ID=YOUR_ACCESS_KEY
S3_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
S3_BUCKET_NAME=deepfake-detector-prod
S3_REGION=us-east-1
FILE_STORAGE_TYPE=s3
```

---

## PHASE 8: Monitoring & Maintenance (20 minutes)

### Step 8.1: Setup Monitoring Script

Create: `backend/monitor_system.py`

```python
"""System health monitoring."""

import logging
from app.db_session import check_db_health
from app.redis_cache import redis_cache
from app.storage_manager import storage_manager
from app.repository import PredictionRepository

logger = logging.getLogger(__name__)

def check_all_systems():
    """Check all system components."""
    health_report = {
        "database": check_db_health(),
        "cache": redis_cache.check_health(),
        "storage": storage_manager.check_health(),
        "cache_stats": redis_cache.get_cache_stats(),
    }
    
    logger.info(f"System Health Report: {health_report}")
    return health_report

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    check_all_systems()
```

```bash
# Run monitoring
python backend/monitor_system.py
```

### Step 8.2: Database Backups

```bash
# Daily PostgreSQL backup
pg_dump -U deepfake_user -h localhost deepfake_detector > backup_$(date +%Y%m%d).sql

# Upload to S3 (MinIO)
aws s3 cp backup_$(date +%Y%m%d).sql s3://deepfake-detector-backups/ --endpoint-url http://localhost:9000
```

### Step 8.3: Performance Monitoring

```bash
# Monitor database connections
psql -U deepfake_user -d deepfake_detector -h localhost -c "SELECT datname, count(*) FROM pg_stat_activity GROUP BY datname;"

# Monitor Redis memory
redis-cli INFO memory

# Check S3 usage
aws s3 ls s3://deepfake-detector/ --recursive --human-readable --summarize
```

---

## Success Checklist

✅ Dependencies installed  
✅ PostgreSQL database initialized  
✅ Redis cache operational  
✅ MinIO S3 storage ready  
✅ Database migrations applied  
✅ API endpoints tested  
✅ Predictions persisted to database  
✅ Images stored in S3/local  
✅ Cache operations working  
✅ Analytics endpoints functional  
✅ Health checks passing  
✅ Monitoring setup complete  

---

## Troubleshooting

### Database Connection Issues

```bash
# Check PostgreSQL is running
pg_isready -h localhost -p 5432 -U deepfake_user

# Check password
psql -U deepfake_user -h localhost -d deepfake_detector
```

### Redis Connection Issues

```bash
# Check Redis is running
redis-cli ping

# Check configuration
redis-cli CONFIG GET "*"
```

### S3/MinIO Issues

```bash
# Check MinIO health
curl http://localhost:9000/minio/health/live

# Check bucket exists
aws s3 ls --endpoint-url http://localhost:9000

# Create bucket if missing
aws s3 mb s3://deepfake-detector --endpoint-url http://localhost:9000
```

### Database Migration Issues

```bash
# Check migration status
alembic current

# Rollback if needed
alembic downgrade -1

# Re-apply
alembic upgrade head
```

---

## Next Steps

1. Deploy to staging environment
2. Load test with concurrent predictions
3. Monitor database query performance
4. Implement automated backups
5. Setup alerting for health checks
6. Configure log aggregation
7. Plan data retention policies
8. Document runbooks for operations team

