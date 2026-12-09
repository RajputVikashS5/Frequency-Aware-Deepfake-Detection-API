"""Shared validation functions for Settings and DatabaseSettings.

Contains the actual check logic so both classes can reuse it without
duplication. Import from here; do not import backend.app.settings
from this module (circular).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from pydantic import SecretStr


# ---------------------------------------------------------------------------
# Well-known values (shared)
# ---------------------------------------------------------------------------

_DEFAULT_DB_CREDENTIALS = "deepfake_user:deepfake_password"
_DEFAULT_MINIO_CREDENTIALS = "minioadmin"
_PLACEHOLDER_MARKERS = ("your_", "example_", "changeme", "placeholder")


def _is_placeholder(value: str) -> bool:
    lowered = (value or "").lower()
    return any(marker in lowered for marker in _PLACEHOLDER_MARKERS)


def _env_file_for_app_env() -> Optional[str]:
    """Return the .env path when APP_ENV is dev/unset, else None."""
    app_env = os.getenv("APP_ENV", "").strip().lower()
    if app_env not in ("", "dev"):
        return None
    env_path = Path(__file__).resolve().parents[2] / ".env"
    if env_path.is_file():
        return str(env_path)
    return None


# ---------------------------------------------------------------------------
# Shared validator: database_url scheme
# ---------------------------------------------------------------------------

def validate_database_url_scheme(v: SecretStr) -> SecretStr:
    """The database URL must use postgresql+asyncpg scheme and not
    contain ssl/sslmode query parameters."""
    url = v.get_secret_value()
    if not url:
        return v
    if url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
    lower = url.lower()
    if "sslmode=" in lower or "?ssl=" in lower or "&ssl=" in lower:
        raise ValueError(
            "DATABASE_URL must not contain 'ssl' or 'sslmode' query "
            "parameters; TLS is configured through database_ssl_mode and "
            "database_ssl_ca_file"
        )
    return SecretStr(url)


# ---------------------------------------------------------------------------
# Shared validator helpers used by both Settings and DatabaseSettings
# ---------------------------------------------------------------------------

def _validate_default_db_credentials(env: str, db_url: str) -> list[str]:
    """Return list with error msg if default DB credentials used outside dev, else empty."""
    if env != "dev" and _DEFAULT_DB_CREDENTIALS in db_url:
        return [
            "DATABASE_URL uses default credentials "
            f"({_DEFAULT_DB_CREDENTIALS}); supply a real DATABASE_URL when "
            "APP_ENV is not 'dev'"
        ]
    return []


def _validate_ssl_mode(
    env: str,
    ssl_mode: Optional[str],
    database_url: str = "",
) -> list[str]:
    """Return list of error msgs for invalid SSL mode, else empty."""
    if not ssl_mode:
        ssl_mode = "disable" if env == "dev" else "verify-full"
    ssl_mode = ssl_mode.strip().lower()
    database_host = (urlparse(database_url).hostname or "").lower()
    local_hosts = {"localhost", "127.0.0.1", "::1", "postgres"}

    problems: list[str] = []
    if env != "dev" and ssl_mode == "disable":
        problems.append(
            "database_ssl_mode='disable' is not allowed outside dev; "
            "use 'verify-full'"
        )
    elif env == "dev" and ssl_mode == "disable" and database_host not in local_hosts:
        problems.append(
            "database_ssl_mode='disable' is only allowed for a local dev "
            "database; use 'verify-full' for remote databases"
        )
    if ssl_mode == "require":
        problems.append(
            "database_ssl_mode='require' does not verify certificates or "
            "hostnames; use 'verify-full' (or 'disable' for a local-only "
            "dev database)"
        )
    if ssl_mode not in ("verify-full", "require", "disable", ""):
        problems.append(
            "database_ssl_mode must be one of: 'verify-full', 'require', or 'disable'"
        )
    return problems


def _validate_ssl_ca_file(ca_file: Optional[str]) -> list[str]:
    """Return list with error msg if ca_file doesn't exist, else empty."""
    if ca_file:
        ca_path = Path(ca_file)
        if not ca_path.is_file():
            return [
                f"database_ssl_ca_file={ca_file} does not exist or is not a "
                "readable file"
            ]
    return []


def _validate_redis_url_outside_dev(env: str, redis_url: Optional[str]) -> list[str]:
    """Return list with error msg if redis_url outside dev doesn't start with rediss://."""
    if env != "dev" and redis_url and not redis_url.startswith("rediss://"):
        return [
            "REDIS_URL outside dev must start with 'rediss://' (managed Redis); "
            "use 'redis://' only in dev"
        ]
    return []


def _validate_s3_keys_pairing(s3_access: Optional[str], s3_secret: Optional[str]) -> list[str]:
    """Return list with error msg if S3 keys are half-set."""
    access_set = bool(s3_access and not _is_placeholder(s3_access))
    secret_set = bool(s3_secret and not _is_placeholder(s3_secret))
    if access_set != secret_set:
        return [
            "S3_ACCESS_KEY_ID and S3_SECRET_ACCESS_KEY must both be set "
            "or both be unset; unset means boto3's default credential "
            "chain (IAM role)"
        ]
    return []


def _validate_s3_enabled_region_bucket(s3_enabled: bool, s3_region: Optional[str], s3_bucket_name: Optional[str]) -> list[str]:
    """Return list of error msgs if S3 enabled but region/bucket missing."""
    problems: list[str] = []
    if s3_enabled and not s3_region:
        problems.append("S3_ENABLED=true requires S3_REGION to be set")
    if s3_enabled and not s3_bucket_name:
        problems.append("S3_ENABLED=true requires S3_BUCKET_NAME to be set")
    return problems


def _validate_local_storage_outside_dev(env: str, file_storage_type: str) -> list[str]:
    """Return list with error msg if local storage outside dev."""
    if env != "dev" and file_storage_type == "local":
        return ["FILE_STORAGE_TYPE='local' is not allowed outside dev; use 's3' or 'hybrid' for managed storage"]
    return []


def _validate_r2_placeholder_outside_dev(env: str, r2_access: Optional[str], r2_secret: Optional[str]) -> list[str]:
    """Return list of error msgs if R2 appears to use placeholder credentials outside dev."""
    problems: list[str] = []
    if env != "dev":
        if r2_access and _is_placeholder(r2_access):
            problems.append("R2_ACCESS_KEY_ID appears to be a placeholder; supply a real value when APP_ENV is not 'dev'")
        if r2_secret and _is_placeholder(r2_secret):
            problems.append("R2_SECRET_ACCESS_KEY appears to be a placeholder; supply a real value when APP_ENV is not 'dev'")
        if r2_access == _DEFAULT_MINIO_CREDENTIALS:
            problems.append("R2_ACCESS_KEY_ID uses default credentials; supply a real value when APP_ENV is not 'dev'")
    return problems


# ---------------------------------------------------------------------------
# env-file loading (shared)
# ---------------------------------------------------------------------------

def load_env_if_dev(env_file: Optional[str | Path] = None) -> dict[str, str]:
    """Load .env file only when APP_ENV is dev or unset.

    Returns a dict of env entries; never reads .env in staging/prod.
    """
    app_env = os.getenv("APP_ENV", "").strip().lower()
    if app_env not in ("", "dev"):
        return {}
    env_path = (
        Path(env_file)
        if env_file is not None
        else Path(__file__).resolve().parents[2] / ".env"
    )
    if not env_path.is_file():
        return {}
    env_vars: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("'\"")
        if key and key not in os.environ:
            env_vars[key] = value
    return env_vars