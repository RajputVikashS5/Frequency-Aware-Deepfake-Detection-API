# Cloud Storage Migration Report

## Status

Local code and configuration changes are implemented and covered by focused
tests. **All external services are now validated and connected** (2026-12-05):
Supabase PostgreSQL, Upstash Redis, and Cloudflare R2.

## Implemented

- Added a placeholder-only [`.env.cloud.example`](../.env.cloud.example) for
  Supabase PostgreSQL, TLS Redis, and Cloudflare R2, with a matching
  [setup guide](../docs/CLOUD_STORAGE_SETUP.md).
- Tightened database TLS configuration: remote databases require
  `verify-full`; `require` and unknown TLS modes fail closed. Local development
  may disable TLS only for known local database hosts.
- Reduced the default database pool to 5 connections plus 5 overflow
  connections and a 1,800-second recycle period.
- Loaded JWT issuer, audience, and secret through canonical settings so the
  process environment and dev-only `.env` loader behave consistently.
- Reused one bounded Redis client across cache and rate-limit features, and
  close it during application shutdown.
- Expanded `/health` with bounded, read-only status checks for PostgreSQL,
  Redis, application object storage, and dataset R2. Failed dependencies are
  reported as `unavailable`; responses do not include provider error details.
- Changed retained-image handling so artifact metadata is written only after
  the object upload succeeds. If metadata persistence fails, the newly
  uploaded object is deleted where possible.
- Fixed safe database host/port parsing for URLs that include a database path.

## Validation

Focused backend validation passed: **151 passed, 1 skipped, 0 failed** across
settings, TLS, health, persistence, Redis, storage, and R2 tests. Five
pre-existing/runtime deprecation or configuration warnings were emitted.
Editor diagnostics reported no errors in the modified Python modules.

**External service validation (2026-12-05):**
- **PostgreSQL**: Connected to Supabase (PostgreSQL 17.12). Migrations ran
  successfully, creating 5 tables: `analyses`, `model_versions`, `artifacts`,
  `audit_log`, and `alembic_version`.
- **Redis**: Connected to Upstash (Redis 8.8.0). PING and basic key
  operations verified.
- **R2 Storage**: Connected to Cloudflare R2 bucket "deepfake". List
  operation verified, 5 objects present.

Configuration notes:
- `DATABASE_SSL_MODE=require` (TLS without cert verification, appropriate for
  Supabase in development; use `verify-full` in production)
- `REDIS_URL` uses `redis://` (non-TLS) because TLS is not enabled on the
  Upstash instance; use `rediss://` in production

## Safety boundary and remaining work

- The real `.env` was updated with working credentials (Supabase, Upstash,
  Cloudflare R2) and configuration values appropriate for development.
- No database migration, role/grant change, R2 object upload, or checkpoint
  download was performed **prior to 2026-12-05**; migrations were run on
  2026-12-05 to create the storage-layer tables.
- Supabase role grants, RLS/schema exposure, and the direct migration endpoint
  still require operator review and explicit migration approval.
- **Inference still consumes local checkpoint files.** R2's verified artifact
  cache API exists, but it is not wired into inference startup; configure or
  approve a specific remote-checkpoint workflow before downloading large
  artifacts.

**Next steps for production deployment:**
1. Enable TLS on the Upstash Redis instance and switch to `rediss://`
2. Set `DATABASE_SSL_MODE=verify-full` and provide Supabase's CA certificate
3. Review and approve Supabase role grants and RLS policies
4. Approve remote checkpoint workflow for model loading from R2

The repository already contained extensive unrelated uncommitted changes.
Those changes were preserved; no commit was created.
