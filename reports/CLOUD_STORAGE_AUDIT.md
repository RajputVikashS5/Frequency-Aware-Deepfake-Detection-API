# Cloud Storage Architecture Audit (Pre-implementation)

**Audit date:** 2026-12-05  
**Scope:** Current repository state before cloud-storage implementation changes.

This report records the initial findings required by the cloud migration
specification. No application source files or the real `.env` were modified
before this report was created. Values from `.env` are intentionally omitted.

## Worktree preservation

The repository already had extensive unstaged changes across application,
settings, tests, documentation, and frontend files, plus untracked files. These
changes are treated as user work and must be preserved. `.env` is ignored by
Git. Report artifacts and `.env.cloud.example` require explicit ignore
exceptions because the existing ignore rules exclude `reports/` and `.env.*`.

## Current architecture

- Configuration is centralized in `backend/app/settings.py`; `config.py` is a
  compatibility view that unwraps `SecretStr` for legacy imports.
- PostgreSQL uses async SQLAlchemy/asyncpg and an Alembic environment. The
  current engine has pre-ping, bounded timeouts, and a 20-connection pool plus
  overflow by default. TLS context construction exists, but development
  defaults to no TLS and `require` disables certificate verification.
- Alembic currently has one additive foundation revision (`0001`) for
  `model_versions`, `analyses`, `artifacts`, and `audit_log`. Role grants are
  maintained separately in `deploy/sql/grants.sql`. No migration was run.
- Redis has a shared URL-backed client used by the rate limiter and result
  cache, but `backend/app/redis_cache.py` also constructs a separate
  connection pool. Redis error/log paths need review to guarantee credentials
  are not exposed and fallback status is observable.
- Application object storage has an S3-compatible `ObjectStore` factory and an
  older `StorageManager` implementation. The factory treats `hybrid` as
  S3-authoritative; the older manager still has a local fallback.
- `R2ArtifactStore` exists for dataset and explicitly supplied training/model
  artifacts. It supports versioned dataset keys, multipart transfer,
  metadata/checksum verification, collision protection, and validated local
  checkpoint caching. The inference registry itself consumes local checkpoint
  paths; a verified remote-to-local resolution path is not yet established.
- Authentication uses signature-verified HS256 JWTs and requires `exp`, `iss`,
  `aud`, and `sub`. It reads JWT values directly from process environment
  rather than the canonical settings loader.
- `/health` currently reports API/model availability only. It does not report
  PostgreSQL, Redis, application-object-store, dataset-store, or checkpoint
  health. Startup loads registered model versions only when persistence is
  enabled; shutdown disposes PostgreSQL but does not close Redis clients.
- Persistence and owner-scoped history/retention operations exist. A retained
  upload is recorded in PostgreSQL before its object upload completes, so an
  upload failure can leave an artifact row pointing at a missing object.

## Configuration and live-check findings

The real `.env` was inspected without printing values:

- `APP_ENV` is unset, which selects the development-only `.env` loader.
- The database URL is a Neon URL with an `sslmode` query parameter. This
  conflicts with the explicit target of Supabase and is rejected by the
  application URL validator, which requires TLS settings to be supplied
  separately.
- A direct PostgreSQL probe using the configured URL failed during DNS
  resolution; authentication and SQL execution were therefore not reached.
- Redis is configured with a `rediss://` URL, but a direct `PING` failed with a
  connection error. TLS authentication and Redis operations are unverified.
- The application S3 configuration points to a local HTTP MinIO endpoint,
  contrary to the required cloud-backed application store.
- Dataset R2 settings are present and the endpoint has the expected Cloudflare
  R2 URL shape. Bucket access and dataset prefixes have not been verified.
- Authentication settings are present in `.env`, but the current auth module
  reads only `os.environ`; the custom settings loader does not inject
  `.env` values into `os.environ`.
- The dotenv utility warned that line 1 could not be parsed. The project’s
  custom loader skips lines without `=`, so the warning needs resolution
  without exposing the line contents.

The prior connectivity probe was read-only: PostgreSQL `SELECT 1` and Redis
`PING` did not succeed. No R2 test object, database migration, or destructive
cloud operation was performed.

## Initial issue list

| Priority | Finding | Required handling |
|---|---|---|
| Blocker | No Supabase connection details are configured; current database URL is Neon and does not resolve in this environment. | Do not invent credentials or run migrations. Preserve existing value until verified Supabase details are supplied. |
| High | Application object storage is configured for local MinIO. | Move the committed template to Cloudflare R2 and report missing application-bucket credentials rather than fabricate them. |
| High | Cloud TLS policy is not strict in development; `require` does not verify certificates. | Use `verify-full` for cloud database connections and preserve hostname/certificate checks. |
| High | JWT values in `.env` are not consumed by auth because auth reads only process variables. | Use the canonical settings object while retaining HS256 signature, issuer, audience, expiration, and subject checks. |
| High | Retained-upload metadata can be committed before the object exists. | Make upload/metadata failure handling consistent and idempotent. |
| Medium | Redis is backed by more than one client/pool and failures can silently fall back. | Reuse the canonical client, redact diagnostics, and expose degraded/unavailable status independently. |
| Medium | Health response does not represent storage dependencies. | Add a non-secret dependency health report with disabled/degraded/unavailable states. |
| Medium | Model checkpoints are locally consumed; remote artifact availability is not integrated into inference startup. | Add only a verified, opt-in R2 download/cache path; do not overwrite or download large artifacts without approval. |
| Medium | Current `.env.example` describes local/MinIO and generic AWS S3 defaults rather than the requested cloud configuration. | Align templates and add a safe `.env.cloud.example`. |
| Medium | Application and dataset storage use separate configuration namespaces and clients. | Preserve dataset organization and avoid mixing user-upload retention with dataset/model prefixes. |
| Review required | Managed PostgreSQL role and schema visibility/RLS compatibility cannot be established from local files alone. | Do not execute migrations or role changes; document required Supabase-side review. |

## Audit boundary

The worktree changes listed above are outside this report’s implementation
scope unless directly required by the cloud-storage specification. Cloud schema
changes require explicit approval. R2 validation remains read-only until
approval is provided for creating an isolated integration-test object.
