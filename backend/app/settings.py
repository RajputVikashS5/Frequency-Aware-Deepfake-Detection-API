"""Canonical application settings.

This module is the single source of configuration. ``backend.app.config`` is
only a compatibility shim for legacy imports and does not load environment
files independently.

Security rule (guide section 1.4): when ``APP_ENV`` is anything other than
``dev``, default/placeholder credentials are refused at construction time, so
a misconfigured staging/production process fails fast instead of silently
talking to a shared default database.

Settings models read process environment variables only. The settings
builders load the repository ``.env`` only for dev/unset ``APP_ENV``; in
staging/production credentials come only from process environment injection.

Fields marked ``SecretStr`` are never included in ``str()``, ``repr()``, or
``safe_summary()`` output; read them via ``.get_secret_value()`` when a real
connection is needed.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .db_validators import (
    _DEFAULT_DB_CREDENTIALS,
    _DEFAULT_MINIO_CREDENTIALS,
    _PLACEHOLDER_MARKERS,
    _is_placeholder,
    validate_database_url_scheme,
    _validate_default_db_credentials,
    _validate_ssl_mode,
    _validate_ssl_ca_file,
    _validate_redis_url_outside_dev,
    _validate_s3_keys_pairing,
    _validate_s3_enabled_region_bucket,
    _validate_local_storage_outside_dev,
    _validate_r2_placeholder_outside_dev,
    load_env_if_dev,
)

_DEFAULT_DATABASE_URL = (
    f"postgresql://{_DEFAULT_DB_CREDENTIALS}@localhost:5432/deepfake_detector"
)


def _plain_secret(value: SecretStr | str) -> str:
    return value.get_secret_value() if isinstance(value, SecretStr) else value


class DatabaseSettings(BaseSettings):
    """Database-only settings used by Alembic env.py — only app_env,
    database_url, migration_database_url, database_ssl_mode,
    database_ssl_ca_file and database_pooled_endpoint.

    This is the ONLY settings class env.py is permitted to import.
    Importing it must never require storage or Redis settings.
    """

    model_config = SettingsConfigDict(
        extra="ignore",
        str_strip_whitespace=True,
        env_file=None,
    )

    # --- Environment -------------------------------------------------------
    app_env: str = "dev"

    # --- PostgreSQL --------------------------------------------------------
    # database_url and migration_database_url are SecretStr so they never
    # appear in str()/repr()/safe_summary().
    database_url: SecretStr = SecretStr(_DEFAULT_DATABASE_URL)
    migration_database_url: SecretStr = SecretStr("")

    # SSL / TLS configuration
    database_ssl_mode: str = ""
    database_ssl_ca_file: Optional[str] = None  # path to CA cert in PEM format

    # Pooler mode
    database_pooled_endpoint: bool = False

    @field_validator("database_url")
    @classmethod
    def _validate_database_url_scheme(cls, value: SecretStr) -> SecretStr:
        return validate_database_url_scheme(value)

    # --- Model-level validator -------------------------------------------

    @model_validator(mode="after")
    def _validate_credentials(self) -> "DatabaseSettings":
        problems: list[str] = []
        env = self.app_env.strip().lower()
        db_url = self.database_url.get_secret_value()

        # ---- 1. Default DB credentials rejected outside dev ----
        problems += _validate_default_db_credentials(env, db_url)

        # ---- 2. SSL mode rules outside dev ----
        problems += _validate_ssl_mode(env, self.database_ssl_mode, db_url)

        # ---- 3. database_ssl_ca_file must exist if given ----
        problems += _validate_ssl_ca_file(self.database_ssl_ca_file)

        # DatabaseSettings holds ONLY database fields. Redis, S3 and R2
        # settings are not present here, so there is nothing to validate for
        # them. This keeps migrations (env.py) free of storage requirements.

        if problems:
            raise ValueError(
                f"Invalid DatabaseSettings for APP_ENV='{env}':\n  - "
                + "\n  - ".join(problems)
            )
        return self

    # --- Computed helpers --------------------------------------------------

    @property
    def effective_ssl_mode(self) -> str:
        """Return the effective TLS mode ('verify-full' or dev-only 'disable')."""
        mode = self.database_ssl_mode.strip().lower()
        if not mode:
            return "disable" if self.app_env.strip().lower() == "dev" else "verify-full"
        return mode

    @property
    def storage_backend(self) -> str:
        """Return the effective storage backend ('s3', 'local', or 'hybrid')."""
        # Database-only: not applicable. Return the string for API compatibility.
        return "unknown"

    def safe_summary(self) -> dict[str, object]:
        """Return a dict of non-secret facts only.

        Contains: app_env, database_host_port, effective_tls_mode.
        Never includes a password, key or full URL.
        """
        db_host, db_port = self.database_host_port()
        return {
            "app_env": self.app_env,
            "database_host": db_host,
            "database_port": db_port,
            "effective_tls_mode": self.effective_ssl_mode,
        }

    def __str__(self) -> str:
        """Return a string representation that never contains secrets."""
        parts: list[str] = []
        parts.append(f"APP_ENV={self.app_env}")
        parts.append(f"database_ssl_mode={self.effective_ssl_mode}")
        return "{ " + ", ".join(parts) + " }"

    def __repr__(self) -> str:
        return f"<DatabaseSettings {str(self)}>"

    def database_host_port(self) -> tuple[str, str]:
        """Return (host, port) parsed from database_url; empty strings if unset."""
        url = self.database_url.get_secret_value()
        if not url:
            return "", ""
        parsed = urlparse(url)
        try:
            port = str(parsed.port or "")
        except ValueError:
            port = ""
        return parsed.hostname or "", port


class Settings(BaseSettings):
    """Full application settings, loaded from the process environment.

    It includes all fields (storage, Redis, S3, R2, etc.) and the full
    validation suite. DatabaseSettings is a subset used by env.py.
    """

    model_config = SettingsConfigDict(
        extra="ignore",
        str_strip_whitespace=True,
        env_file=None,
        protected_namespaces=(),
    )

    # --- Environment -------------------------------------------------------
    app_env: str = "dev"

    # --- API limits --------------------------------------------------------
    max_upload_bytes: int = 10 * 1024 * 1024
    max_image_width: int = 8192
    max_image_height: int = 8192
    max_image_pixels: int = 40_000_000
    allowed_frontend_origins_csv: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        validation_alias="ALLOWED_FRONTEND_ORIGINS",
    )

    # --- PostgreSQL --------------------------------------------------------
    database_url: SecretStr = SecretStr(_DEFAULT_DATABASE_URL)
    migration_database_url: SecretStr = SecretStr("")

    # SSL / TLS configuration
    database_ssl_mode: str = ""
    database_ssl_ca_file: Optional[str] = None  # path to CA cert in PEM format

    # Pooler mode
    database_pooled_endpoint: bool = False

    database_pool_size: int = 5
    database_max_overflow: int = 5
    database_pool_pre_ping: bool = True
    database_pool_recycle: int = 1800
    database_echo: bool = False

    # --- API authentication -------------------------------------------------
    auth_jwt_secret: SecretStr = SecretStr("")
    auth_jwt_issuer: str = ""
    auth_jwt_audience: str = ""
    google_oauth_client_id: str = ""

    # --- Redis -------------------------------------------------------------
    redis_url: SecretStr = SecretStr("")
    redis_cache_ttl: int = 3600
    redis_max_connections: int = 10

    # --- S3 / object storage ------------------------------------------------
    s3_enabled: bool = False
    s3_endpoint_url: str = ""
    s3_access_key_id: SecretStr = SecretStr("")
    s3_secret_access_key: SecretStr = SecretStr("")
    s3_bucket_name: str = ""
    s3_region: str = ""
    s3_sse_kms_key_id: Optional[str] = None
    # Server-side encryption for put when no KMS key is configured.
    s3_server_side_encryption: bool = False
    # Separate endpoint used only to sign public presigned URLs. When set,
    # presigned URLs are signed against this endpoint so clients can fetch
    # them directly; leave empty to sign against the primary endpoint.
    s3_public_endpoint_url: str = ""
    # Presigned URL lifetime (seconds). Default 300; anything over 900 is
    # rejected by S3Store.presigned_url with ValueError.
    s3_presigned_url_seconds: int = 300

    # --- R2 / Cloudflare -----------------------------------------------------
    r2_enabled: bool = False
    r2_account_id: str = ""
    r2_bucket: str = ""
    r2_access_key_id: SecretStr = SecretStr("")
    r2_secret_access_key: SecretStr = SecretStr("")
    r2_endpoint_url: str = ""
    r2_faceforensicspp_prefix: str = "faceforensics++"
    r2_cifake_prefix: str = "CIfake"

    # --- Model checkpoints -------------------------------------------------
    model_checkpoint_path: str = ""
    model_version: str = ""
    ai_rgb_model_checkpoint_path: str = ""
    ai_fft_model_checkpoint_path: str = ""
    ai_fusion_model_checkpoint_path: str = ""
    deepfake_rgb_model_checkpoint_path: str = ""
    deepfake_fft_model_checkpoint_path: str = ""
    deepfake_fusion_model_checkpoint_path: str = ""
    default_detection_task: str = "face_manipulation"

    # --- File storage ------------------------------------------------------
    file_storage_type: str = "hybrid"  # s3 | local | hybrid
    local_storage_path: str = "./data/uploads"

    # --- Retention ---------------------------------------------------------
    metadata_retention_days: int = 30

    # --- Persistence -------------------------------------------------------
    persistence_enabled: bool = False
    retain_uploads_default: bool = False

    # --- Field validators --------------------------------------------------

    @field_validator("database_url")
    @classmethod
    def _validate_database_url_scheme(cls, v: SecretStr) -> SecretStr:
        return validate_database_url_scheme(v)

    @field_validator("file_storage_type")
    @classmethod
    def _validate_file_storage_type(cls, value: str) -> str:
        if value not in ("s3", "local", "hybrid"):
            raise ValueError("FILE_STORAGE_TYPE must be 's3', 'local', or 'hybrid'")
        return value

    @property
    def allowed_frontend_origins(self) -> list[str]:
        origins = []
        for value in self.allowed_frontend_origins_csv.split(","):
            origin = value.strip()
            if not origin:
                continue
            parsed = urlparse(origin)
            if not parsed.scheme or not parsed.netloc:
                raise ValueError(
                    f"Invalid CORS origin: {origin!r} (must have scheme and host)"
                )
            origins.append(origin)
        return origins

    # --- Model-level validator -------------------------------------------

    @model_validator(mode="after")
    def _validate_credentials(self) -> "Settings":
        problems: list[str] = []
        env = self.app_env.strip().lower()
        db_url = self.database_url.get_secret_value()
        _ = self.allowed_frontend_origins

        # ---- 1. Default DB credentials rejected outside dev ----
        problems += _validate_default_db_credentials(env, db_url)

        # ---- 2. SSL mode rules outside dev ----
        problems += _validate_ssl_mode(env, self.database_ssl_mode, db_url)

        # ---- 3. database_ssl_ca_file must exist if given ----
        problems += _validate_ssl_ca_file(self.database_ssl_ca_file)

        # ---- 4. Outside dev: redis_url must start with rediss:// ----
        redis_url = self.redis_url.get_secret_value()
        problems += _validate_redis_url_outside_dev(env, redis_url)

        # ---- 5. S3 key pairing: both set or both unset ----
        s3_access = self.s3_access_key_id.get_secret_value()
        s3_secret = self.s3_secret_access_key.get_secret_value()
        problems += _validate_s3_keys_pairing(s3_access, s3_secret)
        if env != "dev" and (
            s3_access == _DEFAULT_MINIO_CREDENTIALS
            or s3_secret == _DEFAULT_MINIO_CREDENTIALS
        ):
            problems.append(
                "S3 credentials use the default 'minioadmin' value; "
                "supply real credentials when APP_ENV is not 'dev'"
            )

        # ---- 6. S3 enabled => non-empty region and bucket ----
        problems += _validate_s3_enabled_region_bucket(
            self.s3_enabled, self.s3_region, self.s3_bucket_name
        )
        if env != "dev" and self.s3_endpoint_url and not self.s3_endpoint_url.startswith("https://"):
            problems.append("S3_ENDPOINT_URL must use https:// outside dev")
        if env != "dev" and self.s3_enabled:
            for name, value in (
                ("S3_BUCKET_NAME", self.s3_bucket_name),
                ("S3_REGION", self.s3_region),
                ("S3_ENDPOINT_URL", self.s3_endpoint_url),
            ):
                if value and _is_placeholder(value):
                    problems.append(
                        f"{name} appears to be a placeholder; supply a real value "
                        "when APP_ENV is not 'dev'"
                    )
        if (
            env != "dev"
            and "r2.cloudflarestorage.com" in self.s3_endpoint_url
            and (
                not self.s3_keys_static()
                or _is_placeholder(self.s3_access_key_id.get_secret_value())
                or _is_placeholder(self.s3_secret_access_key.get_secret_value())
            )
        ):
            problems.append(
                "Cloudflare R2 application storage requires both "
                "S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY"
            )

        # ---- 7. Outside dev: local-only storage rejected ----
        problems += _validate_local_storage_outside_dev(env, self.file_storage_type)
        if (
            env != "dev"
            and self.file_storage_type in {"s3", "hybrid"}
            and not self.s3_enabled
        ):
            problems.append(
                "S3_ENABLED=true is required when FILE_STORAGE_TYPE is "
                "'s3' or 'hybrid' outside dev"
            )

        # ---- 8. R2 placeholder credentials outside dev ----
        r2_access = self.r2_access_key_id.get_secret_value()
        r2_secret = self.r2_secret_access_key.get_secret_value()
        if self.r2_enabled:
            missing_r2_settings = [
                name
                for name, value in (
                    ("R2_ACCOUNT_ID", self.r2_account_id),
                    ("R2_BUCKET", self.r2_bucket),
                    ("R2_ACCESS_KEY_ID", r2_access),
                    ("R2_SECRET_ACCESS_KEY", r2_secret),
                    ("R2_ENDPOINT_URL", self.r2_endpoint_url),
                )
                if not value
            ]
            if missing_r2_settings:
                problems.append(
                    "R2 is enabled but required R2 credentials are missing: "
                    + ", ".join(missing_r2_settings)
                )
            for name, value in (
                ("R2_ACCOUNT_ID", self.r2_account_id),
                ("R2_BUCKET", self.r2_bucket),
                ("R2_ENDPOINT_URL", self.r2_endpoint_url),
            ):
                if env != "dev" and value and _is_placeholder(value):
                    problems.append(
                        f"{name} appears to be a placeholder; supply a real value "
                        "when APP_ENV is not 'dev'"
                    )
            if (
                self.r2_endpoint_url
                and not self.r2_endpoint_url.startswith("https://")
            ):
                problems.append("R2_ENDPOINT_URL must use https://")
        problems += _validate_r2_placeholder_outside_dev(env, r2_access, r2_secret)

        # ---- 9. Default R2 credentials outside dev ----
        if env != "dev" and r2_access == _DEFAULT_MINIO_CREDENTIALS:
            problems.append(
                "R2_ACCESS_KEY_ID uses default credentials; supply a real "
                "value when APP_ENV is not 'dev'"
            )

        if problems:
            raise ValueError(
                f"Invalid settings for APP_ENV='{env}':\n  - "
                + "\n  - ".join(problems)
            )
        return self

    # --- Computed helpers --------------------------------------------------

    @property
    def effective_ssl_mode(self) -> str:
        """Return the effective TLS mode ('verify-full' or dev-only 'disable')."""
        mode = self.database_ssl_mode.strip().lower()
        if not mode:
            return "disable" if self.app_env.strip().lower() == "dev" else "verify-full"
        return mode

    @property
    def storage_backend(self) -> str:
        """Return the effective storage backend ('s3', 'local', or 'hybrid')."""
        return self.file_storage_type

    @property
    def redis_host(self) -> str:
        """Return just the host part of redis_url; empty string if unset."""
        url = self.redis_url.get_secret_value()
        if not url:
            return ""
        after_scheme = url.split("://", 1)[-1] if "://" in url else url
        at_idx = after_scheme.rfind("@")
        if at_idx >= 0:
            host_port = after_scheme[at_idx + 1:]
        else:
            host_port = after_scheme
        hp_idx = host_port.find(":")
        if hp_idx >= 0:
            return host_port[:hp_idx]
        return host_port

    def database_host_port(self) -> tuple[str, str]:
        """Return (host, port) parsed from database_url; empty strings if unset."""
        url = self.database_url.get_secret_value()
        if not url:
            return "", ""
        parsed = urlparse(url)
        try:
            port = str(parsed.port or "")
        except ValueError:
            port = ""
        return parsed.hostname or "", port

    def s3_keys_static(self) -> bool:
        """Return True when S3 credentials are static keys, not default chain."""
        return bool(
            self.s3_access_key_id.get_secret_value()
            and self.s3_secret_access_key.get_secret_value()
        )

    def s3_default_chain(self) -> bool:
        """Return True when S3 uses boto3's default credential chain (IAM role)."""
        return self.s3_enabled and not self.s3_keys_static()

    # --- Safe output methods ----------------------------------------------

    def safe_summary(self) -> dict[str, object]:
        """Return a dict of non-secret facts only.

        Contains: app_env, storage_backend, bucket, region, whether a custom
        endpoint is set, database host and port, effective TLS mode, whether
        S3 credentials are static keys or the default chain, redis host.
        Never includes a password, key or full URL.
        """
        db_host, db_port = self.database_host_port()
        return {
            "app_env": self.app_env,
            "storage_backend": self.file_storage_type,
            "bucket": self.s3_bucket_name,
            "region": self.s3_region,
            "custom_s3_endpoint": bool(self.s3_endpoint_url),
            "database_host": db_host,
            "database_port": db_port,
            "effective_tls_mode": self.effective_ssl_mode,
            "s3_credentials_type": (
                "static_keys" if self.s3_keys_static() else ("default_chain" if self.s3_default_chain() else "disabled")
            ),
            "redis_host": self.redis_host,
            "s3_sse_kms_key_id": self.s3_sse_kms_key_id,
            "metadata_retention_days": self.metadata_retention_days,
            "default_detection_task": self.default_detection_task,
        }

    def __str__(self) -> str:
        """Return a string representation that never contains secrets."""
        parts: list[str] = []
        parts.append(f"APP_ENV={self.app_env}")
        parts.append(f"storage_backend={self.file_storage_type}")
        parts.append(f"database_ssl_mode={self.effective_ssl_mode}")
        parts.append(f"database_pooled_endpoint={self.database_pooled_endpoint}")
        parts.append(f"s3_bucket={self.s3_bucket_name}")
        parts.append(f"s3_region={self.s3_region}")
        parts.append(f"s3_sse_kms_key_id={self.s3_sse_kms_key_id}")
        parts.append(f"metadata_retention_days={self.metadata_retention_days}")
        parts.append(f"default_detection_task={self.default_detection_task}")
        parts.append(f"redis_host={self.redis_host}")
        return "{ " + ", ".join(parts) + " }"

    def __repr__(self) -> str:
        return f"<Settings {str(self)}>"


# ---------------------------------------------------------------------------
# Module-level instances
# ---------------------------------------------------------------------------

_env_override = load_env_if_dev()


def _get_env(name: str, default: str = "") -> str:
    """Return env value, falling back to dev-only .env override."""
    if name in os.environ:
        return os.environ[name]
    app_env = os.getenv("APP_ENV", "").strip().lower()
    if app_env not in ("", "dev"):
        return default
    return _env_override.get(name, default)


def _parse_bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def build_settings() -> Settings:
    """Build Settings from environment + dev .env override."""
    app_env = _get_env("APP_ENV", "dev").strip().lower()

    database_url = _get_env("DATABASE_URL", "")
    if app_env == "dev" and not database_url:
        database_url = _env_override.get(
            "DATABASE_URL",
            _DEFAULT_DATABASE_URL,
        )

    return Settings(
        app_env=app_env,
        max_upload_bytes=int(_get_env("MAX_UPLOAD_BYTES", str(10 * 1024 * 1024))),
        max_image_width=int(_get_env("MAX_IMAGE_WIDTH", "8192")),
        max_image_height=int(_get_env("MAX_IMAGE_HEIGHT", "8192")),
        max_image_pixels=int(_get_env("MAX_IMAGE_PIXELS", str(40_000_000))),
        allowed_frontend_origins_csv=_get_env(
            "ALLOWED_FRONTEND_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ),
        database_url=database_url,
        migration_database_url=_get_env("MIGRATION_DATABASE_URL", ""),
        database_ssl_mode=_get_env("DATABASE_SSL_MODE", ""),
        database_ssl_ca_file=_get_env("DATABASE_SSL_CA_FILE", "") or None,
        database_pool_size=int(_get_env("DATABASE_POOL_SIZE", "5")),
        database_max_overflow=int(_get_env("DATABASE_MAX_OVERFLOW", "5")),
        database_pool_pre_ping=_parse_bool(_get_env("DATABASE_POOL_PRE_PING", "true")),
        database_echo=_parse_bool(_get_env("DATABASE_ECHO", "false")),
        database_pool_recycle=int(_get_env("DATABASE_POOL_RECYCLE", "1800")),
        database_pooled_endpoint=_parse_bool(_get_env("DATABASE_POOLED_ENDPOINT", "false")),
        auth_jwt_secret=_get_env("AUTH_JWT_SECRET", ""),
        auth_jwt_issuer=_get_env("AUTH_JWT_ISSUER", ""),
        auth_jwt_audience=_get_env("AUTH_JWT_AUDIENCE", ""),
        google_oauth_client_id=_get_env("GOOGLE_OAUTH_CLIENT_ID", ""),
        redis_url=_get_env("REDIS_URL", ""),
        redis_cache_ttl=int(_get_env("REDIS_CACHE_TTL", "3600")),
        redis_max_connections=int(_get_env("REDIS_MAX_CONNECTIONS", "10")),
        s3_enabled=_parse_bool(_get_env("S3_ENABLED", "false")),
        s3_endpoint_url=_get_env("S3_ENDPOINT_URL", ""),
        s3_access_key_id=_get_env("S3_ACCESS_KEY_ID", ""),
        s3_secret_access_key=_get_env("S3_SECRET_ACCESS_KEY", ""),
        s3_bucket_name=_get_env("S3_BUCKET_NAME", ""),
        s3_region=_get_env("S3_REGION", ""),
        s3_sse_kms_key_id=_get_env("S3_SSE_KMS_KEY_ID", "") or None,
        s3_server_side_encryption=_parse_bool(_get_env("S3_SERVER_SIDE_ENCRYPTION", "false")),
        s3_public_endpoint_url=_get_env("S3_PUBLIC_ENDPOINT_URL", ""),
        s3_presigned_url_seconds=int(_get_env("S3_PRESIGNED_URL_SECONDS", "300")),
        r2_enabled=_parse_bool(_get_env("R2_ENABLED", "false")),
        r2_account_id=_get_env("R2_ACCOUNT_ID", ""),
        r2_bucket=_get_env("R2_BUCKET", ""),
        r2_access_key_id=_get_env("R2_ACCESS_KEY_ID", ""),
        r2_secret_access_key=_get_env("R2_SECRET_ACCESS_KEY", ""),
        r2_endpoint_url=_get_env("R2_ENDPOINT_URL", ""),
        r2_faceforensicspp_prefix=_get_env("R2_FACEFORENSICSPP_PREFIX", "faceforensics++"),
        r2_cifake_prefix=_get_env("R2_CIFAKE_PREFIX", "CIfake"),
        model_checkpoint_path=_get_env("MODEL_CHECKPOINT_PATH", ""),
        model_version=_get_env("MODEL_VERSION", ""),
        ai_rgb_model_checkpoint_path=_get_env("AI_RGB_MODEL_CHECKPOINT_PATH", ""),
        ai_fft_model_checkpoint_path=_get_env("AI_FFT_MODEL_CHECKPOINT_PATH", ""),
        ai_fusion_model_checkpoint_path=_get_env("AI_FUSION_MODEL_CHECKPOINT_PATH", ""),
        deepfake_rgb_model_checkpoint_path=_get_env("DEEPFAKE_RGB_MODEL_CHECKPOINT_PATH", ""),
        deepfake_fft_model_checkpoint_path=_get_env("DEEPFAKE_FFT_MODEL_CHECKPOINT_PATH", ""),
        deepfake_fusion_model_checkpoint_path=_get_env("DEEPFAKE_FUSION_MODEL_CHECKPOINT_PATH", ""),
        default_detection_task=_get_env("DEFAULT_DETECTION_TASK", "face_manipulation"),
        file_storage_type=_get_env("FILE_STORAGE_TYPE", "hybrid"),
        local_storage_path=_get_env("LOCAL_STORAGE_PATH", "./data/uploads"),
        metadata_retention_days=int(_get_env("METADATA_RETENTION_DAYS", "30")),
        persistence_enabled=_parse_bool(_get_env("PERSISTENCE_ENABLED", "false")),
        retain_uploads_default=_parse_bool(_get_env("RETAIN_UPLOADS_DEFAULT", "false")),
    )


def build_database_settings() -> DatabaseSettings:
    """Build migration settings from injected env and dev-only dotenv values."""
    app_env = _get_env("APP_ENV", "dev").strip().lower()
    return DatabaseSettings(
        app_env=app_env,
        database_url=_get_env("DATABASE_URL", _DEFAULT_DATABASE_URL),
        migration_database_url=_get_env("MIGRATION_DATABASE_URL", ""),
        database_ssl_mode=_get_env("DATABASE_SSL_MODE", ""),
        database_ssl_ca_file=_get_env("DATABASE_SSL_CA_FILE", "") or None,
        database_pooled_endpoint=_parse_bool(
            _get_env("DATABASE_POOLED_ENDPOINT", "false")
        ),
    )


settings = build_settings()


def get_settings() -> Settings:
    """Return the process-wide settings instance (FastAPI dependency)."""
    return settings