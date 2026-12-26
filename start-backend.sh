#!/usr/bin/env sh
# Entrypoint for the Deepfake Detector backend on Render.
#
# Runs Alembic migrations (if persistence enabled), then starts Uvicorn.
# All configuration comes from environment variables injected by Render.

set -e

ROOT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
FRONTEND_DIR="$ROOT_DIR/frontend"

if command -v npm >/dev/null 2>&1; then
  echo "[entrypoint] Building frontend..."
  cd "$FRONTEND_DIR"
  if [ ! -d node_modules ]; then
    npm ci
  fi
  npm run build
elif [ ! -f "$FRONTEND_DIR/dist/index.html" ]; then
  echo "[entrypoint] npm is unavailable and no built frontend was found."
  exit 1
fi

echo "[entrypoint] APP_ENV=${APP_ENV:-dev}"
echo "[entrypoint] PORT=${PORT:-8000}"

# Apply database migrations when persistence is enabled.
if [ "${PERSISTENCE_ENABLED:-false}" = "true" ]; then
  echo "[entrypoint] Running Alembic migrations..."
  cd "$ROOT_DIR/backend"
  python -m alembic upgrade head
  echo "[entrypoint] Migrations complete."
else
  echo "[entrypoint] Persistence disabled; skipping migrations."
fi

# Start the FastAPI application with Uvicorn.
# Render sets $PORT automatically; fall back to 8000.
echo "[entrypoint] Starting Uvicorn on port ${PORT:-8000}..."
cd "$ROOT_DIR"
exec python -m uvicorn backend.app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
