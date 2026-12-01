"""Settings validation tests (no database required).

These tests exercise ``backend/app/settings.py``. They need no running
PostgreSQL or MinIO - only ``pydantic`` and ``pydantic-settings``
installed.
"""

import os
from unittest.mock import patch

import pytest

# Skip the module (not error) until the user installs the new packages.
pytest.importorskip("pydantic_settings", reason="pydantic-settings not installed yet")

from pydantic import SecretStr, ValidationError  # noqa: E402

from backend.app.settings import Settings, get_settings  # noqa: E402
from backend.app.db_validators import validate_database_url_scheme  # noqa: E402

DEV = "dev"
STAGING = "staging"

# The exact default DB URL used by the dev compose stack.
DEFAULT_DB_URL = "postgresql://deepfake_user:deepfake_password@localhost:5432/deepfake_detector"
DEFAULT_S3_URL = "http://localhost:9000"
DEFAULT_S3_KEY = "minioadmin"


def _build(env: dict[str, str]) -> Settings:
    """Build Settings with a fully controlled environment."""
    with patch.dict(os.environ, env, clear=True):
        return Settings(_env_file=None)


# ---------------------------------------------------------------------------
# Happy path: dev allows defaults
# ---------------------------------------------------------------------------

def test_settings_defaults_in_dev():
    s = _build({"APP_ENV": DEV, "DATABASE_URL": DEFAULT_DB_URL})
    assert s.app_env == DEV
    assert s.s3_enabled is False
    assert s.r2_enabled is False


@pytest.mark.parametrize(
    ("app_env", "database_url"),
    (
        (DEV, DEFAULT_DB_URL),
        ("prod", "postgresql://service_user:service_pass@db.internal:5432/app"),
    ),
)
def test_settings_builds_with_secret_database_url_in_dev_and_prod(app_env, database_url):
    settings = _build({"APP_ENV": app_env, "DATABASE_URL": database_url})

    assert settings.app_env == app_env
    assert isinstance(settings.database_url, SecretStr)
    assert settings.database_url.get_secret_value() == database_url.replace(
        "postgresql://", "postgresql+asyncpg://", 1
    )


@pytest.mark.parametrize(
    ("database_url", "expected"),
    (
        ("", ""),
        (
            "postgresql://service_user:service_pass@db.internal:5432/app",
            "postgresql+asyncpg://service_user:service_pass@db.internal:5432/app",
        ),
    ),
)
def test_database_url_validator_always_returns_secretstr(database_url, expected):
    result = validate_database_url_scheme(SecretStr(database_url))

    assert isinstance(result, SecretStr)
    assert result.get_secret_value() == expected


def test_settings_dev_allows_default_s3_credentials():
    s = _build(
        {
            "APP_ENV": DEV,
            "DATABASE_URL": DEFAULT_DB_URL,
            "S3_ENABLED": "true",
            "S3_ENDPOINT_URL": DEFAULT_S3_URL,
            "S3_ACCESS_KEY_ID": DEFAULT_S3_KEY,
            "S3_SECRET_ACCESS_KEY": DEFAULT_S3_KEY,
            "S3_BUCKET_NAME": "deepfake-detector",
            "S3_REGION": "us-east-1",
        }
    )
    # Dev is allowed to use the default minioadmin credentials.
    assert s.s3_enabled is True
    assert s.s3_access_key_id.get_secret_value() == DEFAULT_S3_KEY


# ---------------------------------------------------------------------------
# Missing S3 credentials (any env)
# ---------------------------------------------------------------------------

def test_s3_requires_region_and_bucket_when_enabled():
    with pytest.raises(ValidationError, match="S3_ENABLED=true requires S3_REGION"):
        _build(
            {
                "APP_ENV": DEV,
                "DATABASE_URL": DEFAULT_DB_URL,
                "S3_ENABLED": "true",
            }
        )


def test_s3_static_credentials_must_be_paired():
    with pytest.raises(ValidationError) as exc:
        _build(
            {
                "APP_ENV": DEV,
                "DATABASE_URL": DEFAULT_DB_URL,
                "S3_ENABLED": "true",
                "S3_ENDPOINT_URL": DEFAULT_S3_URL,
                "S3_BUCKET_NAME": "deepfake-detector",
                "S3_REGION": "us-east-1",
                "S3_ACCESS_KEY_ID": DEFAULT_S3_KEY,
            }
        )
    message = str(exc.value)
    assert "S3_ACCESS_KEY_ID" in message
    assert "S3_SECRET_ACCESS_KEY" in message


def test_missing_r2_credentials_rejected():
    with pytest.raises(ValidationError, match="R2 is enabled but required R2 credentials are missing"):
        _build(
            {
                "APP_ENV": DEV,
                "DATABASE_URL": DEFAULT_DB_URL,
                "R2_ENABLED": "true",
            }
        )


# ---------------------------------------------------------------------------
# Default credentials rejected outside dev
# ---------------------------------------------------------------------------

def test_default_db_credentials_rejected_outside_dev():
    with pytest.raises(ValidationError, match="default credentials"):
        _build(
            {
                "APP_ENV": STAGING,
                "DATABASE_URL": DEFAULT_DB_URL,  # the default user:password
            }
        )


def test_default_s3_credentials_rejected_outside_dev():
    with pytest.raises(ValidationError, match="default 'minioadmin'"):
        _build(
            {
                "APP_ENV": STAGING,
                "DATABASE_URL": "postgresql://real_user:real_pass@db-host:5432/prod",
                "S3_ENABLED": "true",
                "S3_ENDPOINT_URL": "https://s3.example.com",
                "S3_ACCESS_KEY_ID": DEFAULT_S3_KEY,  # minioadmin
                "S3_SECRET_ACCESS_KEY": DEFAULT_S3_KEY,
                "S3_BUCKET_NAME": "prod-bucket",
                "S3_REGION": "us-east-1",
            }
        )


def test_default_r2_placeholder_credentials_rejected_outside_dev():
    with pytest.raises(ValidationError, match="placeholder"):
        _build(
            {
                "APP_ENV": "prod",
                "DATABASE_URL": "postgresql://real_user:real_pass@db-host:5432/prod",
                "R2_ENABLED": "true",
                "R2_ACCOUNT_ID": "my-account",
                "R2_BUCKET": "my-bucket",
                "R2_ACCESS_KEY_ID": "your_access_key_id_here",  # placeholder
                "R2_SECRET_ACCESS_KEY": "your_secret_access_key_here",  # placeholder
                "R2_ENDPOINT_URL": "https://my-account.r2.cloudflarestorage.com",
            }
        )


# ---------------------------------------------------------------------------
# Non-dev with real credentials passes
# ---------------------------------------------------------------------------

def test_non_dev_accepts_real_credentials():
    s = _build(
        {
            "APP_ENV": "prod",
            "DATABASE_URL": "postgresql://svc_user:s3cr3t@db.internal:5432/app",
            "S3_ENABLED": "true",
            "S3_ENDPOINT_URL": "https://s3.example.com",
            "S3_ACCESS_KEY_ID": "AKIA_REAL_KEY",
            "S3_SECRET_ACCESS_KEY": "a-real-secret",
            "S3_BUCKET_NAME": "prod-bucket",
            "S3_REGION": "us-east-1",
        }
    )
    assert s.app_env == "prod"
    assert s.s3_enabled is True
    assert s.database_url.get_secret_value().endswith("/app")


# ---------------------------------------------------------------------------
# Config sanity
# ---------------------------------------------------------------------------

def test_invalid_file_storage_type_rejected():
    with pytest.raises(ValidationError, match="FILE_STORAGE_TYPE must be"):
        _build({"APP_ENV": DEV, "DATABASE_URL": DEFAULT_DB_URL, "FILE_STORAGE_TYPE": "nfs"})


def test_file_storage_type_valid_values_accepted():
    for value in ("s3", "local", "hybrid"):
        s = _build(
            {"APP_ENV": DEV, "DATABASE_URL": DEFAULT_DB_URL, "FILE_STORAGE_TYPE": value}
        )
        assert s.file_storage_type == value


def test_app_env_is_case_insensitive():
    s = _build({"APP_ENV": "DeV", "DATABASE_URL": DEFAULT_DB_URL})
    # The value is lower-cased during validation, not forced on the field.
    assert s.app_env.lower() == DEV


def test_get_settings_returns_settings_instance():
    assert isinstance(get_settings(), Settings)


def test_numeric_limits_have_sane_defaults():
    s = _build({"APP_ENV": DEV, "DATABASE_URL": DEFAULT_DB_URL})
    assert s.max_upload_bytes == 10 * 1024 * 1024
    assert s.max_image_width == 8192
    assert s.database_pool_size == 20
    assert s.database_max_overflow == 10
    assert s.database_pool_recycle == 3600
    assert s.metadata_retention_days == 30
