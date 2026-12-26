# Dockerfile — Deepfake Detector Backend (FastAPI + PyTorch)
# Build context: repository root (render.yaml sets rootDir: backend)
# This image installs Python 3.11, system deps for OpenCV/FFmpeg, and PyTorch CPU.

FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000 \
    DEBIAN_FRONTEND=noninteractive

# System dependencies:
#   gcc, g++          — compiling some Python wheels
#   libgl1, libglib2.0-0, libsm6, libxext6, libxrender1, libfontconfig1 — OpenCV/Pillow
#   ffmpeg            — video codecs used by OpenCV
#   curl              — health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        gcc \
        g++ \
        curl \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libfontconfig1 \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for better layer caching.
COPY requirements.txt .

# Install Python dependencies (PyTorch CPU build).
# torch==2.1.2 has a prebuilt wheel for manylinux; no CUDA needed here.
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# Copy backend source code.
COPY backend/ ./backend/

# Copy model checkpoints into the image at runtime via Render Disk mount
# (or supply paths via env vars pointing to an external store).
ENV MODEL_DIR=/opt/models

EXPOSE 8000

# Entrypoint script handles migrations + server startup.
COPY start-backend.sh /start-backend.sh
RUN chmod +x /start-backend.sh

# Default command (overridden by Render's env/start command if needed).
CMD ["sh", "/start-backend.sh"]
