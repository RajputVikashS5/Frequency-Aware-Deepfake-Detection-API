# Cloud Configuration Reference

This document covers every storage-layer environment variable, where its
value comes from, the TLS modes and what each does and does not protect
against, the two database roles and the SQL to create them, secret-manager
injection at container start, the dev/test/prod separation rule, and the
order of setup.

## Where values come from

| Variable | dev | test | staging / prod |
|----------|-----|------|----------------|
| `APP_ENV` | `dev` (or unset) | `dev` (run in a temp cwd) | `staging` or `prod` |
| `DATABASE_URL` | `.env` file or default dev URL | process env | secret manager → process env |
| `MIGRATION_DATABASE_URL` | `.env` or empty (reuse `DATABASE_URL`) | process env | secret manager (owner-role URL) |
| `DATABASE_SSL_MODE` | `.env` (default `disable`) | process env | `verify-full` from secret manager / platform config |
| `DATABASE_SSL_CA_FILE` | `.env` (path to CA cert) | process env | mounted CA bundle path |
| `DATABASE_POOLED_ENDPOINT` | `.env` (`false`) | process env | platform config (`true` for poolers) |
| `S3_ENDPOINT_URL` | `.env` (`localhost:9100` for MinIO) | process env | Cloudflare R2 HTTPS endpoint |
| `S3_ACCESS_KEY_ID` | `.env` (MinIO root user) | process env | R2 bucket-scoped access key |
| `S3_SECRET_ACCESS_KEY` | `.env` (MinIO root password) | process env | R2 bucket-scoped secret key |
| `S3_BUCKET_NAME` | `.env` (placeholder) | process env | secret manager / platform config |
| `S3_REGION` | `.env` | process env | secret manager / platform config |
| `S3_SSE_KMS_KEY_ID` | `.env` (empty) | process env | secret manager |
| `REDIS_URL` | `.env` (empty for local-only dev) | process env | secret manager (`rediss://`) |
| `FILE_STORAGE_TYPE` | `.env` (`local`) | process env | `s3` or `hybrid` (`local` rejected) |

**Rule:** In staging and production the `.env` file is NOT loaded. All
values arrive from the process environment via the platform's secret
manager. `.env` is a dev-only convenience.

## TLS modes

`DATABASE_SSL_MODE` controls the `ssl.SSLContext` built in
`backend/app/db/session.py` and passed to `connect_args["ssl"]`.

| Mode | Certificate verification | Hostname checking | When allowed | What it protects against | What it does NOT protect against |
|------|--------------------------|-------------------|--------------|--------------------------|----------------------------------|
| `verify-full` | ON | ON | dev, staging, prod (effective default outside dev) | Eavesdropping AND man-in-the-middle (MITM) impersonation of the database | None significant; strongest option |
| `require` | OFF | OFF | **rejected in every environment** | Eavesdropping (traffic is encrypted) | MITM impersonation: an attacker with a self-signed cert can still impersonate the server |
| `disable` | OFF | OFF | **dev only** (rejected outside dev) | Nothing | Both eavesdropping and MITM; local dev only |

Effective mode when `DATABASE_SSL_MODE` is unset: `disable` for a local dev
database, `verify-full` otherwise. Remote databases require verification even
when `APP_ENV=dev`.

`DATABASE_SSL_CA_FILE` is an optional path to a CA certificate in PEM format
used by `verify-full` to build the trust store. If given, it must exist; the
validator rejects a missing file. The default trust store is used otherwise.

The database URL **must not** contain `ssl` or `sslmode` query parameters.
TLS is configured exclusively through `DATABASE_SSL_MODE` and
`DATABASE_SSL_CA_FILE`. The field validator raises if a URL embeds those
parameters.

## Two database roles

Roles are NOT created by migrations (D4). Roles and their permissions are
defined in `deploy/sql/grants.sql`, which is run by the owner role or a
database superuser AFTER migrations have created the tables.

The two roles used across the entire codebase are **`deepfake_owner`** and
**`deepfake_app`**:

| Role | Login | Privileges | Purpose |
|------|-------|-----------|---------|
| `deepfake_owner` | LOGIN (dev) / NOLOGIN (prod, mapped via secret) | `CREATEDB`; `CREATE` on schema `public`; owns all managed tables | Runs Alembic migrations (schema changes) |
| `deepfake_app` | LOGIN | `SELECT` on `model_versions`; `SELECT`/`INSERT`/`UPDATE`/`DELETE` on `analyses` and `artifacts`; `INSERT`/`SELECT` on `audit_log`; `USAGE` on `SCHEMA public` | The running application role |

The application role **cannot** alter the schema, drop tables, or write to
`model_versions` (only read it) — those are owner/migration-time
operations. The `audit_log` table has an append-only trigger
(`trg_audit_log_append_only`) so even the owner role cannot UPDATE or
DELETE audit rows; the trigger enforces the audit trail at the row level.

### SQL to create the roles and grants

Roles and grants live in `deploy/sql/grants.sql`:

```sql
-- 1. Create the roles (NOLOGIN by default; assign passwords in deployment)
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'deepfake_owner') THEN
        CREATE ROLE deepfake_owner NOLOGIN;
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'deepfake_app') THEN
        CREATE ROLE deepfake_app NOLOGIN;
    END IF;
END
$$;

-- 2. Schema-level usage
GRANT USAGE ON SCHEMA public TO deepfake_owner, deepfake_app;

-- 3. Owner role permissions (owns all managed tables)
ALTER TABLE model_versions OWNER TO deepfake_owner;
ALTER TABLE analyses       OWNER TO deepfake_owner;
ALTER TABLE artifacts      OWNER TO deepfake_owner;
ALTER TABLE audit_log      OWNER TO deepfake_owner;

GRANT ALL PRIVILEGES ON TABLE model_versions, analyses, artifacts, audit_log
    TO deepfake_owner;

-- 4. Application role permissions (minimal DML)
GRANT SELECT ON model_versions TO deepfake_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON analyses, artifacts TO deepfake_app;
GRANT SELECT, INSERT ON audit_log TO deepfake_app;
```

> **Note on D4:** Role creation was removed from migration `0001`. Roles
> are not schema objects and must be managed out-of-band by the DBA/owner.
> The role names are `deepfake_owner` and `deepfake_app` everywhere:
> code, docs, SQL, tests, `.env.example`.

## Secret-manager injection at container start

In staging/production the container is started with a platform
secret manager (e.g. Cloud Run secrets, ECS secrets, K8s
Secrets). At container start the manager:

1. Creates the `deepfake_owner` and `deepfake_app` roles (if not already
   present) using the migration's SQL.
2. Injects `DATABASE_URL` (app role credentials) and
   `MIGRATION_DATABASE_URL` (owner role credentials) into the process
   environment.
3. Mounts `DATABASE_SSL_CA_FILE` for `verify-full` mode.
4. Injects S3 configuration; either the IAM role (no static keys) or static
   keys for a compatible provider.

The application process calls `get_settings()` which builds the
`Settings` object and the `Settings._validate_credentials` validator
rejects default credentials, `disable` TLS, `local` storage, incomplete R2
configuration, and half-set S3 keys in staging/prod before the first
connection is opened.

## dev / test / prod separation rule

- **dev**: `.env` file loaded (APP_ENV=dev or unset). Defaults and
  placeholder credentials allowed. TLS disable is allowed only for a local
  database. Local services via
  `docker-compose.dev.yml` (PostgreSQL on host port 5433, MinIO on
  9100/9101). `DATABASE_SSL_MODE` defaults to `disable`.
- **test**: run inside a temp working directory; `.env` is NOT loaded
  because APP_ENV=dev but the temp cwd has no `.env`. All values come
  from `monkeypatch.setenv` / `os.environ` in the test.
- **staging / prod**: `.env` is NOT loaded. `APP_ENV=staging` or
  `prod`. Use managed PostgreSQL, TLS Redis, and HTTPS object storage.
  `DATABASE_SSL_MODE` must be `verify-full`; `require` is rejected because
  it disables certificate and hostname verification. `local` storage is
  rejected. See [`.env.cloud.example`](../.env.cloud.example) for the cloud
  deployment template.

## Order of setup

1. **Create the database and roles** — as database superuser/admin, create
   the database and run the `CREATE ROLE` statements from
   `deploy/sql/grants.sql` for `deepfake_owner` and `deepfake_app`. Assign
   their passwords.
2. **Inject migration secret** — set `MIGRATION_DATABASE_URL` in the
   migration runner's environment to connect as `deepfake_owner`.
3. **Run migrations** — execute `alembic upgrade head` under the owner role.
   This creates the four tables, indexes, and the append-only trigger.
4. **Apply grants** — run the remainder of `deploy/sql/grants.sql` (table
   ownership and app-role grants) under the owner role.
5. **Inject runtime configuration** — provide `DATABASE_URL` (connecting as
   `deepfake_app`), `DATABASE_SSL_MODE`, `DATABASE_SSL_CA_FILE`, S3/Redis
   settings, and the checkpoint paths to the deployment job. Keep
   `MIGRATION_DATABASE_URL` available to the registration step.
6. **Register checkpoint versions** — run
   `python scripts/register_model_versions.py`. It switches its own process
   to `MIGRATION_DATABASE_URL`, verifies `current_user` is `deepfake_owner`,
   and registers configured checkpoints. Repeat after deploying new
   checkpoints. App startup reads these rows using `deepfake_app`.
7. **Start the service** — `get_settings()` validates the full
   configuration and refuses unsafe values before opening any connection.
