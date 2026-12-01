"""Updated config.py with database and storage settings."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


def _load_dotenv() -> None:
    """Load simple KEY=VALUE entries without printing or overriding env vars."""

    env_path = Path(__file__).resolve().parents[2] / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv()

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_MODEL_CHECKPOINT = (
    _PROJECT_ROOT
    / "experiments"
    / "rgb-baseline"
    / "faceforensicspp-c23-r2-v1-limited-clean"
    / "faceforensicspp-rgb-resnet18-best.pt"
)
_DEFAULT_CIFAKE_RGB_CHECKPOINT = (
    _PROJECT_ROOT / "experiments" / "rgb-baseline" / "cifake-image-v2"
    / "cifake-rgb-resnet18-best.pt"
)
_DEFAULT_CIFAKE_FFT_CHECKPOINT = (
    _PROJECT_ROOT / "experiments" / "fft-baseline" / "cifake-image-v2"
    / "cifake-fft-resnet18-best.pt"
)
_DEFAULT_CIFAKE_FUSION_CHECKPOINT = (
    _PROJECT_ROOT / "experiments" / "fusion-baseline" / "cifake-image-v2"
    / "cifake-fusion-resnet18-best.pt"
)
_DEFAULT_DEEPFAKE_RGB_CHECKPOINT = _DEFAULT_MODEL_CHECKPOINT


def _bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _validate_origin(origin: str) -> str:
    """Validate that an origin is a properly formatted URL with a scheme and host."""
    origin = origin.strip()
    if not origin:
        return origin
    parsed = urlparse(origin)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid CORS origin: {origin!r} (must have scheme and host)")
    return origin


def _origins() -> list[str]:
    configured = os.getenv("ALLOWED_FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    return [_validate_origin(origin) for origin in configured.split(",") if origin.strip()]


@dataclass(frozen=True)
class Settings:
    # API limits
    max_upload_bytes: int = int(os.getenv("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
    max_image_width: int = int(os.getenv("MAX_IMAGE_WIDTH", "8192"))
    max_image_height: int = int(os.getenv("MAX_IMAGE_HEIGHT", "8192"))
    max_image_pixels: int = int(os.getenv("MAX_IMAGE_PIXELS", str(40_000_000)))
    allowed_frontend_origins: list[str] | None = None

    # R2 Storage (Cloudflare)
    r2_enabled: bool = _bool("R2_ENABLED", False)
    r2_account_id: str = os.getenv("R2_ACCOUNT_ID", "")
    r2_bucket: str = os.getenv("R2_BUCKET", "")
    r2_access_key_id: str = os.getenv("R2_ACCESS_KEY_ID", "")
    r2_secret_access_key: str = os.getenv("R2_SECRET_ACCESS_KEY", "")
    r2_endpoint_url: str = os.getenv("R2_ENDPOINT_URL", "")
    r2_faceforensicspp_prefix: str = os.getenv(
        "R2_FACEFORENSICSPP_PREFIX", "faceforensics++"
    )
    r2_cifake_prefix: str = os.getenv("R2_CIFAKE_PREFIX", "CIfake")

    # Model checkpoints
    model_checkpoint_path: str = os.getenv("MODEL_CHECKPOINT_PATH", str(_DEFAULT_MODEL_CHECKPOINT))
    model_version: str = os.getenv("MODEL_VERSION", "")
    ai_rgb_model_checkpoint_path: str = os.getenv(
        "RGB_MODEL_CHECKPOINT_PATH", str(_DEFAULT_CIFAKE_RGB_CHECKPOINT)
    )
    ai_fft_model_checkpoint_path: str = os.getenv(
        "FFT_MODEL_CHECKPOINT_PATH", str(_DEFAULT_CIFAKE_FFT_CHECKPOINT)
    )
    ai_fusion_model_checkpoint_path: str = os.getenv(
        "FUSION_MODEL_CHECKPOINT_PATH", str(_DEFAULT_CIFAKE_FUSION_CHECKPOINT)
    )
    deepfake_rgb_model_checkpoint_path: str = os.getenv(
        "DEEPFAKE_RGB_MODEL_CHECKPOINT_PATH",
        os.getenv("MODEL_CHECKPOINT_PATH", str(_DEFAULT_DEEPFAKE_RGB_CHECKPOINT)),
    )
    deepfake_fft_model_checkpoint_path: str = os.getenv(
        "DEEPFAKE_FFT_MODEL_CHECKPOINT_PATH", ""
    )
    deepfake_fusion_model_checkpoint_path: str = os.getenv(
        "DEEPFAKE_FUSION_MODEL_CHECKPOINT_PATH", ""
    )
    default_detection_task: str = os.getenv(
        "DEFAULT_DETECTION_TASK", "face_manipulation"
    )

    # DATABASE CONFIGURATION
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://deepfake_user:deepfake_password@localhost:5432/deepfake_detector",
    )
    database_pool_size: int = int(os.getenv("DATABASE_POOL_SIZE", "20"))
    database_max_overflow: int = int(os.getenv("DATABASE_MAX_OVERFLOW", "10"))
    database_pool_pre_ping: bool = _bool("DATABASE_POOL_PRE_PING", True)
    database_echo: bool = _bool("DATABASE_ECHO", False)
    database_pool_recycle: int = int(os.getenv("DATABASE_POOL_RECYCLE", "3600"))

    # REDIS CONFIGURATION
    redis_url: str = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    redis_cache_ttl: int = int(os.getenv("REDIS_CACHE_TTL", "3600"))
    redis_max_connections: int = int(os.getenv("REDIS_MAX_CONNECTIONS", "50"))

    # S3/MINIO CONFIGURATION
    s3_enabled: bool = _bool("S3_ENABLED", True)
    s3_endpoint_url: str = os.getenv("S3_ENDPOINT_URL", "http://localhost:9000")
    s3_access_key_id: str = os.getenv("S3_ACCESS_KEY_ID", "minioadmin")
    s3_secret_access_key: str = os.getenv("S3_SECRET_ACCESS_KEY", "minioadmin")
    s3_bucket_name: str = os.getenv("S3_BUCKET_NAME", "deepfake-detector")
    s3_region: str = os.getenv("S3_REGION", "us-east-1")

    # FILE STORAGE CONFIGURATION
    file_storage_type: str = os.getenv("FILE_STORAGE_TYPE", "hybrid")  # s3, local, hybrid
    local_storage_path: str = os.getenv("LOCAL_STORAGE_PATH", "./data/uploads")
    persistence_enabled: bool = _bool("PERSISTENCE_ENABLED", False)
    retain_uploads_default: bool = _bool("RETAIN_UPLOADS_DEFAULT", False)
    metadata_retention_days: int = int(os.getenv("METADATA_RETENTION_DAYS", "30"))

    def __post_init__(self) -> None:
        if self.allowed_frontend_origins is None:
            object.__setattr__(self, "allowed_frontend_origins", _origins())

        # Validate numeric limits
        if self.max_upload_bytes <= 0:
            raise ValueError("MAX_UPLOAD_BYTES must be a positive integer")
        if self.max_image_width <= 0 or self.max_image_height <= 0:
            raise ValueError("MAX_IMAGE_WIDTH and MAX_IMAGE_HEIGHT must be positive integers")
        if self.max_image_pixels <= 0:
            raise ValueError("MAX_IMAGE_PIXELS must be a positive integer")

        # Validate R2 configuration consistency
        if self.r2_enabled:
            if not self.r2_account_id or not self.r2_bucket:
                raise ValueError("R2_ENABLED=true requires R2_ACCOUNT_ID and R2_BUCKET")
            if not self.r2_access_key_id or not self.r2_secret_access_key:
                raise ValueError("R2_ENABLED=true requires R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY")
            if not self.r2_endpoint_url:
                raise ValueError("R2_ENABLED=true requires R2_ENDPOINT_URL")

        # Validate database URL
        if not self.database_url:
            raise ValueError("DATABASE_URL is required")

        # Validate storage configuration
        if self.file_storage_type not in ("s3", "local", "hybrid"):
            raise ValueError("FILE_STORAGE_TYPE must be 's3', 'local', or 'hybrid'")


settings = Settings()
