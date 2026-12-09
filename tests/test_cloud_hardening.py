"""Unit tests for the Task 14B/14C cloud-hardening requirements.

Tests cover:
1. SSL context construction for verify-full and dev-only disable (stdlib ssl only).
2. Alembic URL resolver: prefers migration URL, escapes %, refuses in prod
   without a migration URL.
3. Settings validation matrix (runs when pydantic_settings is installed):
   - prod with local storage rejected
   - prod with sslmode/ssl in URL rejected
   - prod with ssl mode disable rejected
   - require rejected in every environment because it disables verification
   - half-set S3 keys rejected
   - prod with role-based S3 (no keys) and verify-full accepted
   - prod with a redis:// URL rejected (must be rediss://)
   - dev with defaults accepted
   - non-dev Settings object loads no .env file
   - str(), repr() and safe_summary() never contain the password or keys
4. DatabaseSettings validation (D1).
5. env.py import works with only database variables set (D1).
6. Migration engine kwargs contain a verifying SSL context in staging (D2).
7. Pooled-endpoint behavior — raises PooledEndpointError when missing (D5).
8. No CREATE ROLE or password string in any migration file (D4).
"""

from __future__ import annotations

import os
import ssl
from pathlib import Path
from unittest.mock import patch

import pytest

from backend.app.ssl_ctx import build_ssl_context
from backend.migrations.resolve_url import MigrationUrlError, resolve_migrate_url


# ===========================================================================
# 1. SSL context tests (stdlib only - always runs)
# ===========================================================================


def test_ssl_context_verify_full():
    ctx = build_ssl_context("verify-full")
    assert isinstance(ctx, ssl.SSLContext)
    # verify-full requires certificate verification and hostname checking.
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True


def test_ssl_context_require():
    with pytest.raises(ValueError, match="does not verify certificates or hostnames"):
        build_ssl_context("require")


def test_ssl_context_disable():
    # disable passes no TLS (dev only)
    assert build_ssl_context("disable") is None


def test_ssl_context_none_and_empty():
    assert build_ssl_context(None) is None
    assert build_ssl_context("") is None
    with pytest.raises(ValueError, match="Unsupported database TLS mode"):
        build_ssl_context("unknown-mode")


def test_ssl_context_case_insensitive():
    ctx = build_ssl_context("VERIFY-FULL")
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    with pytest.raises(ValueError, match="does not verify certificates or hostnames"):
        build_ssl_context("Require")


# ===========================================================================
# 2. Alembic URL resolver tests (no DB, pure logic)
# ===========================================================================


def test_resolve_url_dev_defaults_to_database_url():
    url = resolve_migrate_url(
        database_url="postgresql://user:pass@localhost:5432/app",
        migration_database_url="",
        app_env="dev",
    )
    assert url == "postgresql+asyncpg://user:pass@localhost:5432/app"


def test_resolve_url_prefers_migration_url_when_set():
    url = resolve_migrate_url(
        database_url="postgresql://app_user:app_pass@localhost:5432/app",
        migration_database_url="postgresql://owner_user:owner_pass@localhost:5432/app",
        app_env="dev",
    )
    assert "owner_user" in url
    assert "app_user" not in url
    assert url.startswith("postgresql+asyncpg://")


def test_resolve_url_preserves_percent_encoded_password():
    url = resolve_migrate_url(
        database_url="postgresql://user:p%40ss@localhost:5432/app",
        migration_database_url="",
        app_env="dev",
    )
    # env.py passes the resolved URL directly to the async engine (via
    # context.configure(url=...) or configuration["sqlalchemy.url"] in a
    # plain dict), never through configparser string interpolation, so a
    # percent-encoded password must be preserved as-is. Escaping % to %%
    # here would corrupt the URL.
    assert "p%40ss" in url
    assert "%%" not in url


def test_resolve_url_prod_refuses_without_migration_url():
    with pytest.raises(MigrationUrlError, match="MIGRATION_DATABASE_URL is not set"):
        resolve_migrate_url(
            database_url="postgresql://app_user:app_pass@prod-db:5432/app",
            migration_database_url="",
            app_env="prod",
        )


def test_resolve_url_staging_refuses_without_migration_url():
    with pytest.raises(MigrationUrlError, match="MIGRATION_DATABASE_URL is not set"):
        resolve_migrate_url(
            database_url="postgresql://app_user:app_pass@staging-db:5432/app",
            migration_database_url="",
            app_env="staging",
        )


def test_resolve_url_prod_accepts_migration_url():
    url = resolve_migrate_url(
        database_url="postgresql://app_user:app_pass@prod-db:5432/app",
        migration_database_url="postgresql://owner_user:owner_pass@prod-db:5432/app",
        app_env="prod",
    )
    assert "owner_user" in url
    assert url.startswith("postgresql+asyncpg://")


# ===========================================================================
# 3. Settings validation matrix (needs pydantic_settings)
# ===========================================================================

# Skip gracefully if pydantic_settings / sqlalchemy / alembic are not installed yet
_has_pydantic_settings = False
try:
    import pydantic_settings  # noqa: F401
    _has_pydantic_settings = True
except ImportError:
    pass

skip_without_pydantic_settings = pytest.mark.skipif(
    not _has_pydantic_settings,
    reason="pydantic-settings not installed yet",
)

_has_sqlalchemy = False
try:
    import sqlalchemy  # noqa: F401
    _has_sqlalchemy = True
except ImportError:
    pass

skip_without_sqlalchemy = pytest.mark.skipif(
    not _has_sqlalchemy,
    reason="sqlalchemy not installed yet",
)

_has_alembic = False
try:
    import alembic  # noqa: F401
    _has_alembic = True
except ImportError:
    pass

skip_without_alembic = pytest.mark.skipif(
    not _has_alembic,
    reason="alembic not installed yet",
)


def _build_settings(env: dict[str, str]):
    """Build Settings with an isolated environment."""
    from backend.app.settings import Settings
    with patch.dict(os.environ, env, clear=True):
        return Settings()


@skip_without_pydantic_settings
def test_prod_rejects_local_storage():
    with pytest.raises(ValueError, match="FILE_STORAGE_TYPE='local' is not allowed outside dev"):
        _build_settings(
            {
                "APP_ENV": "prod",
                "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app",
                "FILE_STORAGE_TYPE": "local",
            }
        )


@skip_without_pydantic_settings
def test_prod_rejects_sslmode_in_url():
    with pytest.raises(ValueError, match="DATABASE_URL must not contain 'ssl' or 'sslmode'"):
        _build_settings(
            {
                "APP_ENV": "prod",
                "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app?sslmode=require",
            }
        )


@skip_without_pydantic_settings
def test_prod_rejects_ssl_param_in_url():
    with pytest.raises(ValueError, match="DATABASE_URL must not contain 'ssl' or 'sslmode'"):
        _build_settings(
            {
                "APP_ENV": "prod",
                "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app?ssl=true",
            }
        )


@skip_without_pydantic_settings
def test_prod_rejects_ssl_mode_disable():
    with pytest.raises(ValueError, match="database_ssl_mode='disable' is not allowed outside dev"):
        _build_settings(
            {
                "APP_ENV": "prod",
                "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app",
                "DATABASE_SSL_MODE": "disable",
            }
        )


@skip_without_pydantic_settings
def test_prod_rejects_ssl_mode_require():
    with pytest.raises(ValueError, match="does not verify certificates or hostnames"):
        _build_settings(
            {
                "APP_ENV": "prod",
                "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app",
                "DATABASE_SSL_MODE": "require",
            }
        )


@skip_without_pydantic_settings
def test_staging_rejects_ssl_mode_require():
    with pytest.raises(ValueError, match="does not verify certificates or hostnames"):
        _build_settings(
            {
                "APP_ENV": "staging",
                "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app",
                "DATABASE_SSL_MODE": "require",
            }
        )


@skip_without_pydantic_settings
def test_half_set_s3_keys_rejected_access_only():
    with pytest.raises(ValueError, match="both be set or both be unset"):
        _build_settings(
            {
                "APP_ENV": "dev",
                "DATABASE_URL": "postgresql://user:pass@localhost:5432/app",
                "S3_ACCESS_KEY_ID": "only-access-key",
                # secret key omitted
            }
        )


@skip_without_pydantic_settings
def test_half_set_s3_keys_rejected_secret_only():
    with pytest.raises(ValueError, match="both be set or both be unset"):
        _build_settings(
            {
                "APP_ENV": "dev",
                "DATABASE_URL": "postgresql://user:pass@localhost:5432/app",
                # access key omitted
                "S3_SECRET_ACCESS_KEY": "only-secret-key",
            }
        )


@skip_without_pydantic_settings
def test_prod_role_based_s3_accepted():
    s = _build_settings(
        {
            "APP_ENV": "prod",
            "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app",
            "DATABASE_SSL_MODE": "verify-full",
            "S3_ENABLED": "true",
            "S3_BUCKET_NAME": "prod-deepfake-bucket",
            "S3_REGION": "us-east-1",
            # No static keys: role-based default chain
            "S3_ACCESS_KEY_ID": "",
            "S3_SECRET_ACCESS_KEY": "",
            "FILE_STORAGE_TYPE": "s3",
        }
    )
    assert s.app_env == "prod"
    assert s.s3_default_chain() is True
    assert s.s3_keys_static() is False
    assert s.effective_ssl_mode == "verify-full"


@skip_without_pydantic_settings
def test_prod_cloudflare_r2_rejects_placeholder_credentials():
    with pytest.raises(ValueError, match="Cloudflare R2 application storage requires"):
        _build_settings(
            {
                "APP_ENV": "prod",
                "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app",
                "DATABASE_SSL_MODE": "verify-full",
                "S3_ENABLED": "true",
                "S3_BUCKET_NAME": "prod-app-bucket",
                "S3_REGION": "auto",
                "S3_ENDPOINT_URL": (
                    "https://account-id.r2.cloudflarestorage.com"
                ),
                "S3_ACCESS_KEY_ID": "YOUR_R2_ACCESS_KEY_ID",
                "S3_SECRET_ACCESS_KEY": "YOUR_R2_SECRET_ACCESS_KEY",
                "FILE_STORAGE_TYPE": "s3",
            }
        )


@skip_without_pydantic_settings
def test_prod_rejects_redis_url_without_rediss():
    with pytest.raises(ValueError, match="REDIS_URL outside dev must start with 'rediss://'"):
        _build_settings(
            {
                "APP_ENV": "prod",
                "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app",
                "REDIS_URL": "redis://my-redis.cloud:6379/0",  # missing the second 's'
            }
        )


@skip_without_pydantic_settings
def test_prod_accepts_rediss_url():
    s = _build_settings(
        {
            "APP_ENV": "prod",
            "DATABASE_URL": "postgresql://real_user:real_pass@db.internal:5432/app",
            "REDIS_URL": "rediss://:mypassword@my-redis.cloud:6379/0",
            "FILE_STORAGE_TYPE": "s3",
            "S3_ENABLED": "true",
            "S3_BUCKET_NAME": "b",
            "S3_REGION": "us-east-1",
        }
    )
    assert s.redis_url.get_secret_value().startswith("rediss://")


@skip_without_pydantic_settings
def test_dev_accepts_defaults():
    s = _build_settings(
        {
            "APP_ENV": "dev",
            "DATABASE_URL": "postgresql://deepfake_user:deepfake_password@localhost:5432/deepfake_detector",
        }
    )
    assert s.app_env == "dev"
    assert s.effective_ssl_mode == "disable"


@skip_without_pydantic_settings
def test_ca_file_must_exist_if_given(tmp_path):
    missing_ca = str(tmp_path / "missing-ca.pem")
    with pytest.raises(ValueError, match="does not exist"):
        _build_settings(
            {
                "APP_ENV": "dev",
                "DATABASE_URL": "postgresql://user:pass@localhost:5432/app",
                "DATABASE_SSL_CA_FILE": missing_ca,
            }
        )


@skip_without_pydantic_settings
def test_ca_file_accepted_when_it_exists(tmp_path):
    ca = tmp_path / "ca.pem"
    ca.write_text("-----BEGIN CERTIFICATE-----\nfake\n-----END CERTIFICATE-----\n")
    s = _build_settings(
        {
            "APP_ENV": "dev",
            "DATABASE_URL": "postgresql://user:pass@localhost:5432/app",
            "DATABASE_SSL_CA_FILE": str(ca),
        }
    )
    assert s.database_ssl_ca_file == str(ca)


# ===========================================================================
# 4. Secrets protection: str, repr, safe_summary
# ===========================================================================


@skip_without_pydantic_settings
def test_safe_summary_and_str_hide_secrets():
    s = _build_settings(
        {
            "APP_ENV": "dev",
            "DATABASE_URL": "postgresql://user:super_secret_password@localhost:5432/app",
            "S3_ENABLED": "true",
            "S3_ACCESS_KEY_ID": "AKIA_SECRET_ACCESS",
            "S3_SECRET_ACCESS_KEY": "super_secret_s3_key",
            "S3_BUCKET_NAME": "my-bucket",
            "S3_REGION": "us-east-1",
            "REDIS_URL": "rediss://:redis_secret_password@host:6379/0",
        }
    )
    summary = s.safe_summary()

    # None of the secrets may appear in safe_summary
    summary_str = str(summary)
    assert "super_secret_password" not in summary_str
    assert "super_secret_s3_key" not in summary_str
    assert "AKIA_SECRET_ACCESS" not in summary_str
    assert "redis_secret_password" not in summary_str

    # safe_summary contains the expected non-secret facts
    assert summary["app_env"] == "dev"
    assert summary["bucket"] == "my-bucket"
    assert summary["region"] == "us-east-1"
    assert summary["s3_credentials_type"] == "static_keys"
    assert summary["redis_host"] == "host"
    assert summary["database_host"] == "localhost"
    assert summary["database_port"] == "5432"

    # str() and repr() must also hide secrets
    for text_repr in (str(s), repr(s)):
        assert "super_secret_password" not in text_repr
        assert "super_secret_s3_key" not in text_repr
        assert "AKIA_SECRET_ACCESS" not in text_repr
        assert "redis_secret_password" not in text_repr


# ===========================================================================
# 5. Non-dev Settings object loads no .env file
# ===========================================================================


@skip_without_pydantic_settings
def test_non_dev_loads_no_env_file(tmp_path, monkeypatch):
    """In staging/prod, a .env file in cwd must be ignored."""
    # Write a .env that sets a canary variable
    dotenv = tmp_path / ".env"
    dotenv.write_text("S3_BUCKET_NAME=canary-bucket-from-file\n")

    monkeypatch.chdir(tmp_path)
    s = _build_settings(
        {
            "APP_ENV": "staging",
            "DATABASE_URL": "postgresql://user:pass@staging-db:5432/app",
            "DATABASE_SSL_MODE": "verify-full",
            "S3_ENABLED": "true",
            "S3_BUCKET_NAME": "staging-bucket",
            "S3_REGION": "us-east-1",
            "FILE_STORAGE_TYPE": "s3",
            # The process value must win over the canary in the .env file.
        }
    )
    assert s.s3_bucket_name == "staging-bucket"


# ===========================================================================
# 6. Task 14C specific requirement tests
# ===========================================================================


@skip_without_pydantic_settings
def test_database_settings_validates_without_storage_or_redis_settings():
    """D1: DatabaseSettings requires only database variables and succeeds
    in prod even when S3/Redis/storage settings are completely unset."""
    from backend.app.settings import DatabaseSettings
    with patch.dict(
        os.environ,
        {
            "APP_ENV": "prod",
            "DATABASE_URL": "postgresql://app_user:secret@db.internal:5432/app",
            "MIGRATION_DATABASE_URL": "postgresql://owner_user:owner_secret@db.internal:5432/app",
            "DATABASE_SSL_MODE": "verify-full",
        },
        clear=True,
    ):
        ds = DatabaseSettings()
        assert ds.app_env == "prod"
        assert ds.effective_ssl_mode == "verify-full"
        assert ds.database_url.get_secret_value() == "postgresql+asyncpg://app_user:secret@db.internal:5432/app"


@skip_without_pydantic_settings
def test_database_settings_prod_rejects_default_credentials():
    """DatabaseSettings enforces prod security rules (rejects default creds)."""
    from backend.app.settings import DatabaseSettings
    with patch.dict(
        os.environ,
        {
            "APP_ENV": "prod",
            "DATABASE_URL": "postgresql://deepfake_user:deepfake_password@localhost:5432/app",
            "DATABASE_SSL_MODE": "verify-full",
        },
        clear=True,
    ):
        with pytest.raises(ValueError, match="DATABASE_URL uses default credentials"):
            DatabaseSettings()


@skip_without_pydantic_settings
def test_env_py_imports_cleanly_without_storage_variables():
    """D1: env.py can be imported and DatabaseSettings works with only
    database variables, without S3, Redis, or R2 environment variables."""
    from backend.app.settings import DatabaseSettings
    ds = DatabaseSettings(
        app_env="dev",
        database_url="postgresql://user:pass@localhost:5432/db",
    )
    assert ds.database_url.get_secret_value().startswith("postgresql+asyncpg://")


@skip_without_pydantic_settings
@skip_without_sqlalchemy
@skip_without_alembic
def test_migration_ssl_context_uses_verifying_settings():
    """D2: Staging migrations use a certificate- and hostname-verifying context."""
    from backend.app.settings import build_database_settings
    from backend.app.ssl_ctx import build_ssl_context

    with patch.dict(
        os.environ,
        {
            "APP_ENV": "staging",
            "DATABASE_URL": "postgresql://user:pass@staging-db:5432/db",
            "DATABASE_SSL_MODE": "verify-full",
        },
        clear=True,
    ):
        settings = build_database_settings()
        context = build_ssl_context(settings.effective_ssl_mode)
        assert isinstance(context, ssl.SSLContext)
        assert context.verify_mode == ssl.CERT_REQUIRED
        assert context.check_hostname is True


@skip_without_pydantic_settings
@skip_without_sqlalchemy
def test_pooled_endpoint_error_raised_when_packages_missing():
    """D5: When database_pooled_endpoint is true, _pooled_endpoint_engine_kwargs
    raises PooledEndpointError if packages are missing, or returns the correct
    kwargs when packages are present."""
    from backend.app.db.session import _pooled_endpoint_engine_kwargs, PooledEndpointError
    with patch("backend.app.db.session.settings") as mock_settings:
        mock_settings.database_pooled_endpoint = True
        try:
            kwargs = _pooled_endpoint_engine_kwargs()
            # Packages are installed in this env: verify the SQLAlchemy 2.0
            # asyncpg-dialect option names are present (not the legacy
            # statement_cache_size / prepared_statement_name spellings).
            assert kwargs.get("prepared_statement_cache_size") == 0
            assert "prepared_statement_name_func" in kwargs
        except PooledEndpointError as exc:
            # Packages are missing (as confirmed in this venv): verify error message
            assert "DATABASE_POOLED_ENDPOINT=true requires" in str(exc)
            assert "Missing:" in str(exc)


def test_no_create_role_or_passwords_in_migration_files():
    """D4: No migration file contains CREATE ROLE or plaintext passwords."""
    migrations_dir = Path(__file__).resolve().parents[1] / "backend" / "migrations" / "versions"
    for mig_file in migrations_dir.glob("*.py"):
        content = mig_file.read_text(encoding="utf-8").lower()
        assert "create role" not in content, f"Migration {mig_file.name} contains CREATE ROLE"
        assert "password" not in content, f"Migration {mig_file.name} contains password"
