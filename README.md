# Frequency-Aware Deepfake Image Detection and Forensics

A research-focused project investigating whether **RGB/spatial features** and
**FFT frequency-domain features** can be combined to classify a single image as
likely real or likely manipulated. The API ships two independent detection
tasks, each backed by a three-branch model family (RGB baseline, FFT baseline,
and RGB+FFT fusion):

- **`ai_generated_vs_real`** — AI-generated (AI-to-human) versus real images,
  run on the full uploaded image.
- **`face_manipulation`** — face-manipulated versus authentic frames, run on
  an auto-detected face crop.

> **Current scope: image detection only.** The website accepts individual
> images. Video upload, frame extraction at inference time, temporal models,
> and video-level predictions are out of scope. Video-origin datasets may be
> used only to prepare still images offline, subject to their access terms;
> samples from the same source video stay in the same data split.

This is an experimental educational project. **A model prediction is not proof
that an image is authentic or manipulated.** Scores are uncalibrated model
probabilities unless the checkpoint metadata says otherwise.

---

## Table of contents

1. [Project overview](#project-overview)
2. [Current status](#current-status)
3. [Model checkpoints](#model-checkpoints)
4. [How detection works](#how-detection-works)
5. [Technology stack](#technology-stack)
6. [Repository structure](#repository-structure)
7. [Installation and setup](#installation-and-setup)
8. [Configuration (.env)](#configuration-env)
9. [API reference](#api-reference)
10. [Authentication](#authentication)
11. [Frontend](#frontend)
12. [Training, retraining, and evaluation](#training-retraining-and-evaluation)
13. [Testing](#testing)
14. [Datasets and data-leakage strategy](#datasets-and-data-leakage-strategy)
15. [Limitations and responsible use](#limitations-and-responsible-use)
16. [Troubleshooting](#troubleshooting)
17. [Documentation map](#documentation-map)

---

## Project overview

### Problem statement

Manipulated and AI-generated images can look realistic. This project studies
whether frequency-domain information provides useful evidence alongside
conventional RGB image features. Each detection task compares an RGB-only
baseline, an FFT-only baseline, and a combined RGB + FFT fusion model trained
independently on the same splits and metric definitions.

This is a hypothesis to test, not an assumption: compression, resizing,
sharpening, and camera processing can also affect frequency patterns.

### Out of scope

- Video upload and video analysis
- Inference-time frame extraction
- Suspicious-frame timelines or temporal GRU/Transformer models
- Video-level predictions and video-forensics reports

## Current status

| Area | Status |
|---|---|
| FastAPI backend (upload, validation, diagnostics, inference) | Implemented and tested |
| Model checkpoints (6 configured: 3 per task) | Trained locally under `experiments/` (git-ignored); wire up via `.env` |
| Real RGB/FFT/fusion inference in the API | Implemented; loads independently configured checkpoints, never fabricates results |
| Hybrid storage (PostgreSQL + Redis + S3/MinIO) | Implemented, with Docker Compose dev stacks |
| Google sign-in + owner-scoped analysis history | Implemented in backend and frontend |
| React + Vite frontend (demo + live API modes) | Implemented |
| Kaggle 2026 datasets (AI-generated, deepfake-2026) | Trained with 6 production checkpoints + 3 smoke variants |
| FaceForensics++ retraining | Dataset prepared (1,140 frames), retraining documented in `RETRAINING_GUIDE.md` |

**Status rule:** file presence alone does not prove a feature works. Metric
numbers in this README are regenerated from the committed experiment reports
under `experiments/` and are labeled with their split sizes; nothing here is
claimed for a checkpoint that has not actually been trained.

## Model checkpoints

Six model checkpoints are wired into the API, three per detection task. Each
checkpoint is an independent ResNet-18 based model (the fusion model uses two
ResNet-18 branches). Checkpoints are **not committed to Git** (`experiments/`
and `*.pt` are git-ignored); point the environment variables below at files on
your machine, train your own, or obtain them from the dataset authors.

| Env variable | Task | Model | Default path (relative to repo root) |
|---|---|---|---|
| `AI_RGB_MODEL_CHECKPOINT_PATH` | `ai_generated_vs_real` | RGB ResNet-18 | `experiments/kaggle-2026/ai-generated-kaggle/rgb-full/ai_vs_human-rgb-resnet18-best.pt` |
| `AI_FFT_MODEL_CHECKPOINT_PATH` | `ai_generated_vs_real` | FFT ResNet-18 | `experiments/kaggle-2026/ai-generated-kaggle/fft-full/ai_vs_human-fft-resnet18-best.pt` |
| `AI_FUSION_MODEL_CHECKPOINT_PATH` | `ai_generated_vs_real` | RGB+FFT fusion | `experiments/kaggle-2026/ai-generated-kaggle/fusion-full/ai_vs_human-fusion-resnet18-best.pt` |
| `DEEPFAKE_RGB_MODEL_CHECKPOINT_PATH` | `face_manipulation` | RGB ResNet-18 | `experiments/kaggle-2026/deepfake-2026/rgb/deepfake_2026-rgb-resnet18-best.pt` |
| `DEEPFAKE_FFT_MODEL_CHECKPOINT_PATH` | `face_manipulation` | FFT ResNet-18 | `experiments/kaggle-2026/deepfake-2026/fft/deepfake_2026-fft-resnet18-best.pt` |
| `DEEPFAKE_FUSION_MODEL_CHECKPOINT_PATH` | `face_manipulation` | RGB+FFT fusion | `experiments/kaggle-2026/deepfake-2026/fusion/deepfake_2026-fusion-resnet18-best.pt` |

Two more variables complete the setup:

- `MODEL_CHECKPOINT_PATH` / `MODEL_VERSION` — the default RGB checkpoint and its
  reported version string (e.g. `deepfake-2026-rgb-resnet18-v1-local-gpu`).
- `DEFAULT_DETECTION_TASK` — task used when the client does not request one
  (`face_manipulation` or `ai_generated_vs_real`).

Each checkpoint carries task metadata. The backend validates that a
checkpoint's declared task matches its registry before it is used, so a
mis-wired checkpoint fails safely instead of returning verdicts for the wrong
task.

### Experiment results (from committed reports)

Test-set metrics from `experiments/kaggle-2026/*/  *-report.json`. Small
test sets are explicitly flagged: sets under 200 images are **not
statistically meaningful** (the non-`-full` AI-generated variants use a 50
image smoke test set).

| Checkpoint (report) | Test accuracy | Test ROC-AUC | Test set size |
|---|---|---|---|
| `ai-generated-kaggle/rgb-full` | 0.992 | 0.9997 | 1000 |
| `ai-generated-kaggle/fft-full` | 0.841 | 0.9229 | 1000 |
| `ai-generated-kaggle/fusion-full` | 0.982 | 0.9992 | 1000 |
| `deepfake-2026/rgb` | 0.996 | 0.9998 | 1103 |
| `deepfake-2026/fft` | 0.989 | 0.9979 | 1103 |
| `deepfake-2026/fusion` | 0.993 | 0.9995 | 1103 |

Smoke variants (`rgb`, `fft`, `fusion` under `ai-generated-kaggle`) use 180
train / 26 val / 50 test images and are for pipeline verification only, not
for accuracy claims.

## How detection works

```mermaid
flowchart TD
    A[User uploads one image] --> B[Frontend validation and preview]
    B --> C[POST /api/v1/analyze]
    C --> D[Server-side image validation]
    D --> E[Forensic diagnostics: face crop, FFT spectrum, DWT, ELA, spectral profile]
    E --> F[AI-generated task: RGB + FFT + fusion models on the full image]
    E --> G[Face-manipulation task: RGB + FFT + fusion models on the face crop]
    F --> H[Per-task verdict and model-agreement]
    G --> H
    H --> I[AnalysisResponse with predictions, scores, and diagnostic visualizations]
    I --> J[Results page, optional persistence to PostgreSQL + S3]
```

- **Diagonistics are always produced** (face crop, 2D FFT log-magnitude
  spectrum, Haar DWT subband energies, ELA heatmap, radial spectral-energy
  decay). Diagnostics never become a classification verdict on their own.
- **Inference is branch-aware.** Each of the six checkpoints runs
  independently; a missing or unloaded checkpoint is reported as
  unavailable, and a face-manipulation task is skipped (reported as not
  applicable) when no face is detected. The per-task verdict aggregates the
  available branches and a `model_agreement` field reports how many branches
  agree.
- **Scores are uncalibrated probabilities** with a configured uncertainty band
  (default 0.35–0.65 → `inconclusive`) and an in-domain warning when input
  resolution differs from the training contract.
- **No fabricated results.** Until a checkpoint loads, the API reports
  inference as unavailable rather than returning a fake real/fake label.

## Technology stack

| Technology | Purpose |
|---|---|
| Python 3.11, PyTorch, TorchVision | Model training, inference, ResNet-18 backbones |
| FastAPI / Uvicorn | Image API, auth, history, local ASGI server |
| SQLAlchemy 2.0 (async), Alembic, `asyncpg`/PostgreSQL | Prediction records, analytics, audit log; versioned migrations |
| Redis | Result caching and atomic rate limiting |
| S3 / MinIO (boto3) | Object storage for originals and forensic artifacts; presigned URLs |
| Pillow, OpenCV, NumPy, SciPy, PyWavelets | Decoding, face detection, FFT/DWT/spectral features |
| React 19 / Vite / Tailwind CSS, React Router, Axios, Recharts | Forensic dashboard frontend (demo + live API modes) |
| pytest, Vitest + React Testing Library | Backend and frontend tests |

Install only the dependencies you need for the part you are running. Install
PyTorch with the official selector: https://pytorch.org/get-started/locally/

## Repository structure

```text
.
├── backend/               # FastAPI application
│   ├── app/               # main.py, settings, model registry, routes, storage, auth
│   ├── training/          # rgb/fft/fusion baselines, evaluate, checkpoint io
│   ├── migrations/        # Alembic migrations
│   └── README.md
├── frontend/              # React + Vite + Tailwind forensic dashboard
├── data/                  # raw + prepared datasets (git-ignored)
├── experiments/           # trained checkpoints and reports (git-ignored)
│   └── kaggle-2026/       # ai-generated-kaggle + deepfake-2026 model families
├── external_datasets/     # held-out external test sets (git-ignored)
├── evaluation_results/    # external-evaluation outputs (git-ignored)
├── scripts/               # maintenance utilities (register_model_versions, migrate_checkpoint, smoke_test, ...)
├── deploy/sql/            # database role grants
├── docs/                  # cloud configuration, storage guides, audits
├── reports/               # audit/validation reports
├── tests/                 # root-level backend test suite
├── docker-compose.yml     # legacy local stack: PostgreSQL 5432, Redis 6379, MinIO 9000/9001
├── docker-compose.dev.yml # dev-only stack: PostgreSQL 5433, MinIO 9100/9101
├── requirements.txt
└── .env.example           # configuration template (placeholders only)
```

Keep datasets, uploaded images, environment files, and model checkpoints out
of Git. `experiments/`, `data/raw|metadata|processed`, `external_datasets/`,
and `evaluation_results/` are all git-ignored.

## Installation and setup

Commands are Windows PowerShell examples; verify them against your platform.

### 1. Prerequisites

- Python 3.11, Node.js >= 18 / npm >= 9
- Docker (for the local PostgreSQL/MinIO/Redis stacks)

### 2. Python environment

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Add the PyTorch build for your machine (CUDA or CPU) from
https://pytorch.org/get-started/locally/.

### 3. Local services

Pick one stack, not both (they bind different host ports so they can
coexist, but you only need one set of managed services):

```powershell
# Dev-only stack: PostgreSQL on 5433, MinIO on 9100 (API) / 9101 (console)
docker compose -f docker-compose.dev.yml up -d postgres minio minio-init

# Legacy stack: PostgreSQL 5432, Redis 6379, MinIO 9000/9001 (fixed dev credentials)
docker compose -f docker-compose.yml up -d
```

### 4. Database migrations and model registration

```powershell
# Apply schema migrations (owner role; use MIGRATION_DATABASE_URL if set)
cd backend; python -m alembic upgrade head; cd ..

# Register the checkpoints configured in .env so persistence can link results
# to model versions (owner role)
python scripts/register_model_versions.py
```

### 5. Configure environment

Copy the template and fill in real values:

```powershell
copy .env.example .env
```

See [Configuration (.env)](#configuration-env) for the full variable list,
including the six checkpoint paths.

### 6. Run the backend

From the repository root, with the venv activated:

```powershell
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- Health: `http://127.0.0.1:8000/health`
- OpenAPI docs: `http://127.0.0.1:8000/docs`

### 7. Run the frontend

```powershell
cd frontend
copy .env.example .env   # then set VITE_API_BASE_URL and auth variables
npm install
npm run dev              # http://localhost:5173
```

Production build: `npm run build`.

### 8. Run frontend and backend together

With the Python environment and Node.js/npm installed, run from the repository
root in a POSIX shell:

```sh
sh start-backend.sh
```

The script builds the frontend and starts FastAPI on `PORT` (default `8000`).
FastAPI serves both the app at `/` and the API on the same origin.

### Deploy on Render

Create a Blueprint deployment from `render.yaml`. It creates one Docker web
service; the Docker build compiles the frontend and packages it with FastAPI.
Before the first deploy, set `S3_BUCKET_NAME` and `S3_REGION` in the service
environment. For S3-compatible storage, also set `S3_ENDPOINT_URL`,
`S3_ACCESS_KEY_ID`, and `S3_SECRET_ACCESS_KEY`. Add model checkpoint paths to
enable inference; without them the service runs in diagnostic-only mode.
Persistence and frontend authentication are disabled in this single-service
starter configuration.

## Configuration (.env)

The complete template lives in [.env.example](.env.example) (placeholders
only). Highlights:

| Group | Variables |
|---|---|
| Environment | `APP_ENV` (`dev`/`staging`/`prod`) |
| Auth | `AUTH_JWT_SECRET`, `AUTH_JWT_ISSUER`, `AUTH_JWT_AUDIENCE`, `GOOGLE_OAUTH_CLIENT_ID`, `ALLOWED_FRONTEND_ORIGINS` |
| PostgreSQL | `DATABASE_URL`, `DATABASE_SSL_MODE`, `DATABASE_POOLED_ENDPOINT`, `MIGRATION_DATABASE_URL`, pool settings |
| Redis | `REDIS_URL`, `REDIS_CACHE_TTL`, `REDIS_MAX_CONNECTIONS` |
| S3 / MinIO | `S3_ENABLED`, `S3_ENDPOINT_URL`, `S3_BUCKET_NAME`, `S3_REGION`, `S3_ACCESS_KEY_ID`/`S3_SECRET_ACCESS_KEY`, `S3_SSE_KMS_KEY_ID`, `S3_PRESIGNED_URL_SECONDS` |
| File storage | `FILE_STORAGE_TYPE` (`s3`/`local`/`hybrid`), `LOCAL_STORAGE_PATH` |
| Retention | `METADATA_RETENTION_DAYS`, `PERSISTENCE_ENABLED`, `RETAIN_UPLOADS_DEFAULT` |
| Upload limits | `MAX_UPLOAD_BYTES`, `MAX_IMAGE_WIDTH/HEIGHT/PIXELS` |
| **Model checkpoints** | `AI_RGB/FFT/FUSION_MODEL_CHECKPOINT_PATH`, `DEEPFAKE_RGB/FFT/FUSION_MODEL_CHECKPOINT_PATH`, `MODEL_CHECKPOINT_PATH`, `MODEL_VERSION`, `DEFAULT_DETECTION_TASK` |
| R2 dataset store | `R2_ENABLED` (default `false`) + R2 variables |

Notes:

- The dev `.env` is loaded only when `APP_ENV` is `dev` or unset. In
  staging/production credentials come from process environment injection
  (secret manager), not the file.
- Never put real credentials in `.env.example` or commit `.env`.

## Databases and storage layer

The project implements a **three-tier hybrid storage architecture** for production-grade operation:

```mermaid
flowchart TD
    A[FastAPI Application] --> B[PostgreSQL (structured data)]
    A --> C[Redis (cache & rate limiting)]
    A --> D[S3/MinIO (object storage)]
    A --> E[Local Filesystem (dev fallback)]
```

### 1. PostgreSQL – structured data & analytics

**Role-based security model:**
- `deepfake_owner`: owns schema, runs migrations, registers model versions (`scripts/register_model_versions.py`)
- `deepfake_app`: application runtime role; minimal DML grants only (no DDL)

**Tables (`backend/app/db/models.py`):**
- `model_versions` – registered checkpoint metadata (ID, task, contract, calibration info)
- `analyses` – owner-scoped analysis records (predictions, scores, metadata)
- `artifacts` – forensic visualization artifacts (FFT/DWT/ELA/face crops)
- `audit_log` – append-only audit trail (row-level triggers block updates/deletes)

**Key features:**
- Async SQLAlchemy 2.0 + `asyncpg` with connection pooling
- Alembic migrations (`backend/migrations/`)
- Keyset pagination on history endpoints (`/api/v1/analyses?cursor=...`)
- Row-level security via owner-scoping (`WHERE owner_id = $1`)
- TLS mode configurable per environment (`verify-full` for cloud, `disable` for local)

### 2. Redis – real-time caching & rate limiting

**Two independent limiters:**
1. **FastAPI-level rate limiting** (SlowAPI) – 10 uploads/minute per IP
2. **Redis-backed atomic rate limiter** – distributed, fault-tolerant with in-memory fallback

**Cache usage:**
- Result caching (TTL configurable, default 3600s)
- Session management
- Metrics aggregation (in progress)

**Security:** Production environments require `rediss://` (TLS); local dev uses `redis://`.

### 3. S3/MinIO – object storage

**Provider flexibility:**
- **AWS S3 with IAM roles** – role-based access (no static keys)
- **S3-compatible providers** (Cloudflare R2, MinIO) – endpoint + static keys
- **Local MinIO stack** – Docker Compose dev configuration

**Features:**
- Server-side encryption (AES256 or SSE-KMS)
- Presigned URLs with owner-checking for artifact retrieval
- Bucket-level lifecycle policies (outside application scope)
- Separate public endpoint for signing URLs (`S3_PUBLIC_ENDPOINT_URL`)

### 4. Local filesystem – development fallback

When `FILE_STORAGE_TYPE=local` or `hybrid`:
- Uploads stored in `LOCAL_STORAGE_PATH` (default: `./data/uploads`)
- Rejected outside dev mode (`APP_ENV=dev` only)
- Useful for testing without cloud dependencies

### Implementation notes:

- **Environment-driven configuration:** `APP_ENV` determines credential loading (dev = `.env`, staging/prod = secret manager injection)
- **Pooled endpoints:** Supabase/Neon/RDS Proxy require `DATABASE_POOLED_ENDPOINT=true` with asyncpg prepared-statement flags
- **Migration workflow:** Owner role runs `alembic upgrade head`; application role cannot modify schema
- **Model registration:** Checkpoints must be registered via `register_model_versions.py` before persistence can link results to versions
- **Audit integrity:** `audit_log` has row-level triggers (`trg_audit_log_append_only`) that block updates/deletes regardless of grants

See [`docs/cloud_configuration.md`](docs/cloud_configuration.md) for complete deployment guidance and [`HYBRID_ARCHITECTURE_IMPLEMENTATION.md`](HYBRID_ARCHITECTURE_IMPLEMENTATION.md) for architecture details.

## API reference

All analysis endpoints run under the same app; analysis uploads are rate
limited (10/minute per IP).

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | API availability, mode, version, and live dependency/model status |
| `POST` | `/api/v1/analyze` | Analyze one image (multipart field `file`). Optional `?task=` query param to select the detection task |
| `POST` | `/predict` | **Deprecated** compatibility alias for `/api/v1/analyze` |
| `POST` | `/api/v1/auth/google` | Exchange a verified Google ID token for a short-lived API JWT |
| `GET` | `/api/v1/analyses` | Owner-scoped history, keyset pagination (`limit`, `cursor`, `verdict`) |
| `GET` | `/api/v1/analyses/{analysis_id}` | One saved analysis (owner only) |
| `GET` | `/api/v1/analyses/{analysis_id}/artifacts/{artifact_id}/presigned-url` | Short-lived owner-checked URL for a stored artifact |
| `DELETE` | `/api/v1/analyses/{analysis_id}` | Delete one owner-scoped record |

`POST /api/v1/analyze` response includes:

- `status` — `inference_complete` when a checkpoint ran, `diagnostic_complete`
  when it did not
- `inference_available`, `prediction`, `score`, `model_version`
- per-task blocks (`ai_detection`, `deepfake_detection`) with verdict,
  scores, and `model_agreement`
- diagnostic visualizations: FFT spectrum, DWT, ELA, face-crop, spectral
  profile
- `uncertainty` band and in-domain/domain warnings

Unavailable branches are reported as such (`null`), never fabricated.
Uploaded originals are processed in memory and are persisted only when
persistence/retention is enabled and the request asks for it.

## Authentication

- **Demo mode** (frontend `VITE_DEMO_MODE=true`) uses local prototype
  sign-in with clearly labeled demo data.
- **Live mode** uses Google sign-in: the frontend obtains a Google ID token,
  `POST /api/v1/auth/google` verifies it against `GOOGLE_OAUTH_CLIENT_ID` and
  issues a short-lived HS256 API bearer token signed with `AUTH_JWT_SECRET`.
  History endpoints are owner-scoped; a verified `admin` role grants
  cross-owner read access. There is no header-based identity and no
  development authentication bypass.

## Frontend

The React dashboard (dark forensic theme) renders the analysis workflow:

- Home, upload/analyze, results, history, and methodology pages
- Single-image upload with client validation (10 MB cap, strict
  MIME/extension/decode checks)
- Multi-branch forensic visualizations: FFT magnitude spectrum, Haar DWT
  subbands, ELA heatmap, radial spectral-energy profiles
- Demo vs. live API modes (see `frontend/.env.example`); demo data is
  always visibly labeled
- Owner-scoped server history with presigned artifact retrieval; legacy
  `localStorage` records stay read-only and are not imported

Full frontend documentation: [`frontend/README.md`](frontend/README.md).

## Training, retraining, and evaluation

Training modules live in `backend/training/`; each pipeline validates its
manifest (group-leakage, missing images, duplicates) before touching a
checkpoint.

```powershell
# RGB baseline
.\.venv\Scripts\python.exe -m backend.training.rgb_baseline `
  --task <task> --manifest-dir <manifest-dir> --output-dir <out-dir> `
  --epochs 5 --batch-size 16 --seed 42

# FFT baseline
.\.venv\Scripts\python.exe -m backend.training.fft_baseline `
  --task <task> --manifest-dir <manifest-dir> --output-dir <out-dir> `
  --epochs 5 --batch-size 16 --seed 42

# RGB + FFT fusion
.\.venv\Scripts\python.exe -m backend.training.fusion_baseline `
  --task <task> --manifest-dir <manifest-dir> --output-dir <out-dir> `
  --epochs 5 --batch-size 16 --seed 42

# Evaluate a checkpoint (point metrics + bootstrap intervals + robustness)
.\.venv\Scripts\python.exe -m backend.training.evaluate `
  --eval-only --model rgb `
  --checkpoint <path-to-*.pt> --manifest-dir <manifest-dir>
```

Run each pipeline with `--preflight-only` first to validate the dataset
without training. The FaceForensics++ retraining workflow (dataset layout,
splits, expected results, and caveats) is documented in
[`RETRAINING_GUIDE.md`](RETRAINING_GUIDE.md). Bulk local training and
GPU-benchmark helpers live in `scripts/` (`train_all_models_local_gpu.py`,
`gpu_benchmark.py`, `check_gpu_env.py`).

## Testing

```powershell
# Backend (root tests/ + backend tests)
python -m pytest -q

# Frontend
cd frontend
npm test            # Vitest + React Testing Library
npm run build       # production build
```

A passing API test does not establish model accuracy, and a passing frontend
build does not prove the backend or models work — record exact commands,
dependency versions, and dataset/split identifiers with every result.

## Datasets and data-leakage strategy

Trained datasets used in the 2026 Kaggle experiments:

- **AI-generated (AI-to-human):** real human images vs. AI-generated images.
- **Deepfake-2026:** face-manipulation frames vs. authentic frames.
- **CIFAKE** (earlier baselines) and **FaceForensics++** (limited C23 export,
  1,140 frames) — see `RETRAINING_GUIDE.md`.

Leakage-prevention rules:

- Split by source image before creating derived variants
- Keep frames from the same source video in the same split
- Isolate identities and manipulation sources where possible
- Hold test sets untouched until final evaluation; external test sets
  (`external_datasets/`) are never used for training or model selection
- Record source IDs, labels, preprocessing version, and split assignment
- Detect duplicates and near-duplicates where practical

Check each dataset's license and access terms before use; do not commit
restricted datasets.

## Limitations and responsible use

- Predictions are not proof of authenticity or manipulation
- False positives and false negatives are possible; scores are
  uncalibrated unless the checkpoint metadata says otherwise
- Compression, resizing, sharpening, and camera pipelines affect frequency
  features and can shift verdicts
- Generalization to unseen manipulation methods must be evaluated separately
- Small test sets (noted above) are not statistically meaningful
- The FaceForensics++ limited export has known limitations (C23-only,
  small size, prior sub-50% accuracy on some variants)
- Do not use this experimental system as the sole basis for high-stakes
  accusations. Uploaded images should not be retained longer than necessary,
  and backend validation is required even when frontend validation exists.

## Troubleshooting

| Symptom | Check |
|---|---|
| Frontend cannot reach the API | API base URL, backend process, CORS origins (`ALLOWED_FRONTEND_ORIGINS`) |
| Image rejected | Format, size, dimension, and pixel limits vs. `MAX_*` settings |
| Inference unavailable / `diagnostic_complete` | A checkpoint is missing or failed to load — verify the `.pt` file exists and loads; never substitute a fake result |
| Checkpoint task mismatch error | The checkpoint's declared task differs from its registry entry; fix the env var or retrain |
| CUDA unavailable | PyTorch build and driver compatibility; use CPU for small tests |
| Out of memory | Reduce batch size, avoid unnecessary image buffering |
| Tests fail on 429 | The autouse fixture in `tests/conftest.py` resets rate limiters; ensure you are running the full suite |
| Migration/registration fails | Owner role credentials, `MIGRATION_DATABASE_URL`, and TLS mode for managed databases |

The Cloudflare R2 dataset/artifact store is disconnected from user-image
handling unless `R2_ENABLED=true`. Read-only verification command:

```powershell
.\.venv\Scripts\python.exe -m backend.app.r2_verify
```

## Documentation map

| Document | Contents |
|---|---|
| [`backend/README.md`](backend/README.md) | Backend quickstart, dataset preparation, test commands |
| [`frontend/README.md`](frontend/README.md) | Frontend features, env setup, dev/build commands |
| [`RETRAINING_GUIDE.md`](RETRAINING_GUIDE.md) | FaceForensics++ retraining: dataset, splits, training commands, expected results |
| [`HYBRID_ARCHITECTURE_IMPLEMENTATION.md`](HYBRID_ARCHITECTURE_IMPLEMENTATION.md) | PostgreSQL + Redis + S3/MinIO + local storage layer |
| [`docs/cloud_configuration.md`](docs/cloud_configuration.md) | Storage-layer env vars, TLS modes, DB roles, setup order |
| [`docs/CLOUD_STORAGE_SETUP.md`](docs/CLOUD_STORAGE_SETUP.md) | Cloud storage provider walkthroughs |
| [`RETRAINING_SETUP_COMPLETE.md`](RETRAINING_SETUP_COMPLETE.md) | Retraining setup audit |
| [`STORAGE_LAYER_AUDIT.md`](STORAGE_LAYER_AUDIT.md) / [`reports/`](reports/) | Storage audits and validation reports |

---

*This repository is an educational research project. Nothing here is legal
advice, and a positive detection result is a hypothesis to investigate, not
a verdict.*
