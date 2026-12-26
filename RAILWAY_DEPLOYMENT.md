# Railway Deployment Guide

## Prerequisites

- A Railway account (free tier supports one project)
- Your GitHub repo pushed to `main`
- Cloudflare R2 or S3 credentials (for object storage)
- Google OAuth client ID (for live auth; optional for demo mode)

## Step-by-Step

### 1. Create a Railway Project

1. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo**
2. Select `Frequency-Aware-Deepfake-Detection-API`
3. Railway detects `Dockerfile` and `railway.toml` automatically

### 2. Add PostgreSQL Service

1. In your Railway project, click **New Service** → **Database** → **PostgreSQL**
2. Railway creates a managed Postgres instance
3. Set `DATABASE_URL` environment variable on the **backend service**:
   - Value: `postgresql://<user>:<pass>@<host>:<port>/deepfake_detector`
   - Or use Railway's auto-injection if you enable **Link Services**
4. Set `DATABASE_SSL_MODE=verify-full`
5. Set `DATABASE_POOLED_ENDPOINT=true` (Railway uses a pooler)

### 3. Add Redis Service (Optional but Recommended)

1. **New Service** → **Cache** → **Redis**
2. Set `REDIS_URL` on the backend service to the Redis connection string
3. Set `REDIS_CACHE_TTL=3600` and `REDIS_MAX_CONNECTIONS=10`

### 4. Configure Object Storage

Set these on the backend service in Railway:

```
S3_ENABLED=true
S3_BUCKET_NAME=<your-r2-or-s3-bucket>
S3_REGION=auto
S3_ENDPOINT_URL=https://<your-account-id>.r2.cloudflarestorage.com  # for R2
S3_ACCESS_KEY_ID=<r2-access-key>
S3_SECRET_ACCESS_KEY=<r2-secret-key>
FILE_STORAGE_TYPE=s3
S3_PRESIGNED_URL_SECONDS=300
```

### 5. Configure Auth (For Live Mode)

```
AUTH_JWT_SECRET=<generate 64 random hex chars>
AUTH_JWT_ISSUER=https://<your-frontend-domain>/
AUTH_JWT_AUDIENCE=spectraguard-api
GOOGLE_OAUTH_CLIENT_ID=<your-google-web-client-id>
ALLOWED_FRONTEND_ORIGINS=https://<your-frontend-domain>
```

For demo mode, leave these empty and set `VITE_DEMO_MODE=true`.

### 6. Model Checkpoints (Optional)

The API runs in **diagnostic-only mode** without checkpoints. To enable inference:

1. Attach a **Volume** to the backend service in Railway (Settings → Volumes → Add)
2. Mount at `/opt/models`
3. Upload your `.pt` files to the volume (Railway dashboard or `railway volumes upload`)
4. Set checkpoint paths:
   ```
   DEEPFAKE_RGB_MODEL_CHECKPOINT_PATH=/opt/models/deepfake_2026-rgb-resnet18-best.pt
   DEEPFAKE_FFT_MODEL_CHECKPOINT_PATH=/opt/models/deepfake_2026-fft-resnet18-best.pt
   DEEPFAKE_FUSION_MODEL_CHECKPOINT_PATH=/opt/models/deepfake_2026-fusion-resnet18-best.pt
   AI_RGB_MODEL_CHECKPOINT_PATH=/opt/models/ai_vs_human-rgb-resnet18-best.pt
   AI_FFT_MODEL_CHECKPOINT_PATH=/opt/models/ai_vs_human-fft-resnet18-best.pt
   AI_FUSION_MODEL_CHECKPOINT_PATH=/opt/models/ai_vs_human-fusion-resnet18-best.pt
   ```

### 7. Frontend Build-Time Env Vars

The frontend is built inside the Docker image. To configure it:

1. Add **Build Args** to `railway.toml` or set in Railway:
   - `VITE_API_BASE_URL=https://<your-service>.up.railway.app`
   - `VITE_ENABLE_AUTH=true`
   - `VITE_GOOGLE_CLIENT_ID=<client-id>`

Or for demo mode: `VITE_DEMO_MODE=true` and `VITE_ENABLE_AUTH=false`.

### 8. Run Migrations

The `start-backend.sh` entrypoint runs `alembic upgrade head` automatically if
`PERSISTENCE_ENABLED=true`. For initial schema setup:

1. Set `PERSISTENCE_ENABLED=true`
2. Set `MIGRATION_DATABASE_URL` to the same as `DATABASE_URL` (or use a
   separate owner role if you have one)
3. Deploy — migrations run on startup

## Verifying the Deployment

After deploy, check:

- `https://<your-service>.up.railway.app/health` — should show all dependencies
- `https://<your-service>.up.railway.app/docs` — Swagger UI
- Upload an image at `https://<your-service>.up.railway.app/` — React dashboard

## Troubleshooting

| Symptom | Check |
|---------|-------|
| Build fails | Verify `PyWavelets` (not `pywt`) in `requirements.txt` |
| `/health` shows `postgresql: unavailable` | `DATABASE_URL` not set or wrong credentials |
| `/health` shows `redis: unavailable` | `REDIS_URL` not set |
| `/health` shows `object_storage: unavailable` | S3/R2 credentials missing |
| Inference unavailable | Model checkpoint paths not set or files not on volume |
| CORS errors | `ALLOWED_FRONTEND_ORIGINS` doesn't include your frontend domain |
| 502 on frontend | `VITE_API_BASE_URL` points to wrong backend URL |

## Cost Estimate (Railway)

- **Backend service** (standard, 0.5 CPU / 512 MB): ~$5–10/month
- **PostgreSQL** (256 MB): ~$5/month
- **Redis** (256 MB): ~$5/month
- **Volume** (5 GB): ~$2.50/month
- **Total**: ~$17.50–22.50/month (before free tier)

Free tier includes $5 in compute credits/month — enough for a demo deployment
with reduced resources.
