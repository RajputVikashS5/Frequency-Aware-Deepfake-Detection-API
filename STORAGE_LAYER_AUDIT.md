# Storage Layer and Project Flow Audit

**Audit date:** 2026-12-01  
**Overall status:** Storage components exist, but the persistence/history path is not production-ready. The current backend has import-time failures, and several storage flows are incomplete or inconsistent.

## Scope and evidence

Reviewed the hybrid architecture guide, current FastAPI wiring, database models/session/repository, Alembic setup, persistence and history services, auth stub, Redis cache/rate limiter, local/S3 object stores, separate R2 artifact store, Compose files, environment configuration, retention job, and frontend history flow.

This report is read-only analysis. It does not repair the code. The worktree already contained many modified and untracked project files; none were reverted. The local `.env` was inspected without copying credential values into this report. It is git-ignored and untracked.

Findings are marked **Verified** when reproduced in code or tests. **Needs live validation** means the code or configuration indicates a risk, but an operational failure was not established against the remote service.

## Executive summary

There are useful building blocks: SQLAlchemy models and repositories, migrations, async local/S3 stores, image validation, Redis cache and rate limiting, analysis-history endpoints, a retention script, and a separate R2 artifact utility.

However, the application cannot currently import its database models because an index is declared with a string that SQLAlchemy interprets as a column name. Fixing that exposes additional blockers: the new settings module imports the validator from the wrong package, its database URL validator returns a plain string where later code expects `SecretStr`, the async PostgreSQL driver is missing from `requirements.txt`, and Alembic imports an SSL helper from the wrong path. The current API and database layer therefore have no successful end-to-end startup or connection evidence.

The history endpoints also fail open when the development identity header is absent: `None` means no owner filter. Real authentication is explicitly unfinished. Persistence is fire-and-forget, retained uploads have no artifact metadata, retention removes database rows without deleting corresponding objects, and the frontend still uses browser `localStorage` rather than the server history API.

## Implemented

| Area | What exists | Status |
|---|---|---|
| Database schema | SQLAlchemy models for `model_versions`, `analyses`, `artifacts`, and `audit_log`; repositories and schema objects | Present, but model metadata currently fails to import |
| Migrations | Alembic environment and migrations scoped to the four storage tables | Present, but import/driver issues prevent a successful migration run |
| Object storage | Async `ObjectStore` interface, local backend, S3-compatible backend, deterministic image/artifact keys, image validation | Implemented as components; not fully connected to analysis/history |
| R2 | Separate dataset/checkpoint artifact utility with key validation and integrity-verification code | Present; distinct from user-upload storage and not live-verified |
| Redis | Result cache and sliding-window rate limiter, with local fallbacks | Cache parity and atomic limiting are implemented; live Redis verification remains pending |
| History API | List, detail, delete routes with cursor/verdict parameters and audit-read handling | Present, but owner scoping is broken and auth is only a development stub |
| Retention | Operator-run retention script and database audit entry | Present for metadata rows only; object cleanup is missing |
| Frontend history | Local history via `localStorage` | Present, but not wired to the server-side history API |

## Critical and high-priority findings

### 1. Backend import fails on the `analyses` index: **Verified / blocker**

[`backend/app/db/models.py`](backend/app/db/models.py#L176) declares an index using `"created_at DESC"` as a string column name. SQLAlchemy raises `ConstraintColumnNotFoundError: no column named 'created_at DESC' is present`. This blocks model metadata initialization, the API import, several history/persistence tests, and Alembic startup.

**Fix:** declare a SQL expression or descending column expression for the index, then rerun the model metadata test and import the FastAPI application.

### 2. Strict settings module has two independent import/type defects: **Verified / blocker**

[`backend/app/settings.py`](backend/app/settings.py#L32) imports `..db_validators`, which resolves to `backend.db_validators`; the module is actually [`backend/app/db_validators.py`](backend/app/db_validators.py). `tests/test_settings.py` fails during collection with `ModuleNotFoundError`.

Separately, [`backend/app/db_validators.py`](backend/app/db_validators.py#L46) annotates `validate_database_url_scheme` as returning `SecretStr` but returns a plain string. The settings model validator later calls `.get_secret_value()` on the URL, so correcting only the import leaves another initialization failure.

**Fix:** use the correct relative import and preserve the `SecretStr` type through validation (including the empty-URL path). Then test both normal and production settings construction.

### 3. Async PostgreSQL runtime dependency is missing: **Verified / blocker after import fixes**

[`backend/app/db/session.py`](backend/app/db/session.py#L107) converts database URLs to `postgresql+asyncpg://` and builds an async engine. [`requirements.txt`](requirements.txt#L21) includes SQLAlchemy and `psycopg2-binary`, but not `asyncpg`. A clean installation of the declared dependencies therefore cannot satisfy the async PostgreSQL dialect.

The engine also explicitly supplies SQLAlchemy's synchronous `QueuePool` at [`backend/app/db/session.py`](backend/app/db/session.py#L138). An isolated engine-construction probe confirmed that the resulting pool is `QueuePool`, not an async-adapted pool. No successful live async connection was established; replace this with the async-compatible default/pool and verify under concurrent async database use.

### 4. Alembic imports an SSL helper from a non-existent package path: **Verified / blocker**

[`backend/migrations/env.py`](backend/migrations/env.py#L30) imports `backend.app.db.ssl_ctx`, while the helper is [`backend/app/ssl_ctx.py`](backend/app/ssl_ctx.py). Once the earlier model import failure is fixed, Alembic will still fail to import this module. The current offline migration command did not complete.

**Fix:** correct the import and exercise both offline SQL generation and an online migration against a disposable PostgreSQL instance.

### 5. History owner filtering passes a tuple to SQLAlchemy: **Fixed / regression-tested**

The original `scoped()` implementation passed `("owner_id == ", owner_id)` directly to `.where()`, which raised SQLAlchemy `ArgumentError`. It now builds the SQLAlchemy predicate `Analysis.owner_id == owner_id`. The owner ID is required, and `None` or an empty value raises `ValueError` rather than disabling the filter. Tests compile the resulting SQL and verify the owner predicate.

List, detail, and delete queries now require a verified caller's subject as the owner. A separately named admin read path is selected only after verifying the token's admin role.

### 6. History access is unscoped without the development header: **Fixed / regression-tested**

History routes now require an HS256 bearer JWT with a valid signature, expiration, configured issuer and audience, and non-empty `sub`. User identity comes only from the verified `sub`; an admin must have `"admin"` in the verified `roles` claim. `X-Owner-Id` and the former `dev-admin` identity have no authorization effect. There is no development authentication bypass, so missing credentials or JWT configuration fail closed with 401.

The request did not specify an identity provider, so this implementation uses a configured HS256 JWT contract. Set `AUTH_JWT_SECRET` (at least 32 characters), `AUTH_JWT_ISSUER`, and `AUTH_JWT_AUDIENCE` from the trusted token issuer. Admins may list/read across owners and those detail reads are audited; delete remains owner-scoped.

### 7. Model-version startup writes conflict with the application-role grants: **Fixed / least privilege retained**

Application startup now reads checkpoint-version rows only and aborts with an actionable error if a configured checkpoint has not been registered. The owner-only `scripts/register_model_versions.py` command performs registration after migrations and grants; it verifies `current_user` is `deepfake_owner` before writing. `deploy/sql/grants.sql` keeps `deepfake_app` at `SELECT` only on `model_versions`, consistent with the read-only startup path.

This keeps model-version mutations out of the runtime app role. The operational tradeoff is that deployments must run the registration command before starting the app and again when checkpoints change.

## Storage and data-flow gaps

### Analysis-row persistence is synchronous; retained uploads remain best-effort

[`backend/app/main.py`](backend/app/main.py) now awaits the Analysis-row commit before returning. The response exposes `persisted=true` and an ID only after commit; a database failure is logged and returns `persisted=false` with `id=null`. Optional image retention is attempted after the row commits, and upload failures do not misreport the database outcome.

An outbox is **deferred, not implemented**. It would provide durable retries across process restarts and make eventual upload status observable. In exchange, it requires an outbox schema, a worker with retry/lease handling, idempotent object writes, and operational monitoring. For currently optional uploads, the extra machinery is not justified; revisit it if durable upload delivery becomes a product or compliance requirement.

### Retained uploads are tracked as artifacts — implemented

The analyze path stores the validated MIME type and image dimensions on the `Analysis` row. Owner identity comes from a verified bearer principal when supplied; anonymous uploads do not trust `X-Owner-Id`. When upload retention is enabled, it creates an `uploaded_image` `Artifact` in the same database transaction, including the storage backend, deterministic object key, MIME type, dimensions, and byte length. The subsequent object upload uses the validated MIME type and completes its attempt before the response, avoiding a late-upload/deletion race. Upload failures are logged but do not roll back the committed analysis; automatic upload retries remain deferred with the outbox. Artifact retrieval is available through an authenticated, owner-scoped endpoint that returns a presigned URL with a maximum 15-minute lifetime; local storage reports that signing is unsupported.

### Retention and deletion preserve object references for retries — implemented

Analysis deletion and the retention job load Artifact rows and enumerate their keys before cleanup. They delete objects before removing database rows; object-store setup or deletion failures leave the rows intact. If an earlier object was deleted before a later deletion failed, retry is safe because the storage interface treats deletion of a missing object as a no-op. The retention job passes the configured store and uses the same cleanup workflow. The legacy derived input-image key is also attempted for older rows created before uploaded images had Artifact metadata.

S3 put/delete logs now emit a short SHA-256 key fingerprint rather than the object key. Upload and cleanup error logs avoid raw object keys as well.

### Cursor pagination handles equal timestamps — fixed

History sorts by `(created_at DESC, id DESC)`. The opaque cursor now encodes both fields and the next-page query applies the matching lexicographic predicate, so records sharing a timestamp are not skipped.

**Verification:** `tests/test_cursor_pagination.py` pages through five rows with the same timestamp using page size two and asserts that every row appears exactly once.

### Two storage implementations have different semantics

The legacy [`backend/app/storage_manager.py`](backend/app/storage_manager.py#L113) attempts local fallback for `hybrid`, and [`backend/app/service.py`](backend/app/service.py#L19) uses that manager. The newer [`backend/app/storage/factory.py`](backend/app/storage/factory.py#L8) maps `hybrid` to `S3Store` with no local fallback. These are different meanings for the same configuration. The newer persistence path uses the async store while the legacy service uses the synchronous manager.

Choose one storage implementation for each live flow, document whether `hybrid` means fallback or authoritative S3, and ensure the configuration name and tests match that behavior.

### R2 is not user-image storage

[`backend/app/r2.py`](backend/app/r2.py#L78) explicitly describes a separate artifact store, and its upload method is for explicitly supplied artifacts, not uploaded user images. Its dataset key helper and integrity verification are useful, but they do not complete the analysis upload/history lifecycle. Unit tests passed; the remote R2 endpoint was not contacted.

### Cache hits preserve detailed outputs — fixed

Cache entries now include the serialized AI and deepfake model results, score type, and response message. Cache hits restore the full inference results before building model and detection response objects; incomplete entries from the old cache format are treated as misses.

**Verification:** `tests/test_cache_parity.py` compares cached and uncached model results, detections, and response fields.

## Redis and logging findings

- **Retry time and atomicity are fixed:** `backend/app/rate_limiter.py` now uses one Lua script to prune, count, reject, and add. Retry-After is calculated from the oldest live request, sorted-set members are unique, and keys expire after the configured window plus a margin.
- **Redis verification:** fake-backed tests cover retry timing and unique same-millisecond requests. `tests/test_redis_rate_limiting.py` also contains a real-service test that sends 50 concurrent requests and asserts exactly 10 pass and 10 sorted-set entries remain. It was skipped here because no Docker/Podman/nerdctl runtime or `REDIS_TEST_URL` is available; real Redis atomicity is not yet verified in this environment.

To run the integration test against a disposable Redis container in PowerShell:

```powershell
docker run --rm -d --name deepfake-redis-test -p 6379:6379 redis:7-alpine
$env:REDIS_TEST_URL = "redis://localhost:6379/15"
.\.venv\Scripts\python.exe -m pytest tests\test_redis_rate_limiting.py -k real_redis -q
docker stop deepfake-redis-test
```
- **S3 object keys are logged:** [`backend/app/storage/s3_store.py`](backend/app/storage/s3_store.py#L143) logs the key despite the adjacent "never log key content" comment. Keys contain owner/analysis/filename components via [`backend/app/storage/base.py`](backend/app/storage/base.py#L32), which can expose user-related metadata. Log a non-sensitive identifier or a one-way digest instead.
- **Local fallback is per-process:** the rate limiter's fallback is suitable only for one process and is not shared across replicas. Redis must be available for consistent multi-instance enforcement.

## Environment and connection review

### Local `.env` (values intentionally omitted)

- The file is **git-ignored and untracked**. Credential values and full endpoints are not reproduced here.
- It contains local PostgreSQL, Redis, and S3-compatible service configuration, and R2 is configured. No remote R2 connectivity check was made.
- A safe parser check found a `python-dotenv` syntax error at line 1. Normalize the first line to a valid comment or `KEY=VALUE`; do not paste secret values into diagnostic output.
- Local TCP probes to PostgreSQL ports 5432/5433, Redis 6379, and object-storage ports 9000/9100 timed out during this audit. No local service connection was verified. This is a service-availability observation, not proof that the remote configuration is wrong.
- **Port mismatch:** the local `.env` configuration uses the legacy host ports (PostgreSQL 5432 and S3-compatible storage 9000). [`docker-compose.dev.yml`](docker-compose.dev.yml#L38) maps the newer stack to host ports 5433 and 9100 (MinIO mapping at line 56). Use the matching Compose stack or update the host-side URLs; the container-to-container PostgreSQL URL should still use service port 5432.
- **Production env-file isolation is bypassable:** [`backend/app/config.py`](backend/app/config.py#L11) loads `.env` unconditionally at module import. [`backend/app/main.py`](backend/app/main.py#L27) imports that legacy config. A controlled production-mode probe still observed the `.env` database host loaded. This undermines the stricter settings module's stated rule that production should use injected process environment only.

### `.env.example`

- [`DATABASE_SSL_MODE=verify-full`](.env.example#L43) conflicts with the documented local-development behavior (TLS disabled by default) and will not work with the local Compose PostgreSQL service unless that service is configured for TLS.
- The database URL example uses port 5432 at [`.env.example`](.env.example#L29), while its own comment says the newer local Compose host port is 5433.
- `S3_ENDPOINT_URL`, `S3_ACCESS_KEY_ID`, and `S3_SECRET_ACCESS_KEY` are repeated in two configuration blocks at lines 79-81 and 102-104. Remove duplicates so the selected configuration is unambiguous.
- The example enables S3 and selects S3 storage with placeholder bucket/host credentials; it is not runnable until replaced with a real managed endpoint/role setup or local MinIO values.
- `PERSISTENCE_ENABLED` and `RETAIN_UPLOADS_DEFAULT` are absent. The runtime defaults are false in [`backend/app/config.py`](backend/app/config.py#L150) and [`backend/app/settings.py`](backend/app/settings.py#L252), so copying the example does not enable server-side history or upload retention.

## Architecture guide status

[`HYBRID_ARCHITECTURE_IMPLEMENTATION.md`](HYBRID_ARCHITECTURE_IMPLEMENTATION.md#L194) displays the success criteria as checked, but those checkmarks are not backed by a passing end-to-end storage flow in the current repository. In particular:

- The API currently fails to import its database model metadata.
- The new `hybrid` backend does not fall back to local storage, while the legacy manager does.
- The history API is not connected to the frontend, which still saves to `localStorage`.
- Retained uploads do not get artifact records or retrievable URLs.
- Analytics endpoints and production authentication are not demonstrated by the storage API wiring.
- The response-overhead target and live PostgreSQL/Redis/S3 behavior have not been measured.

Treat the guide as an implementation plan, not a completion certificate, until each criterion has a runnable integration test or operational measurement.

## Validation performed

| Check | Result |
|---|---|
| Isolated storage, R2, and Redis-related tests | **65 passed** |
| History and persistence tests | **12 failed, 12 passed**; failures occur during invalid index/model imports and subsequent duplicate table metadata imports |
| `tests/test_settings.py` | **Collection failed** with `ModuleNotFoundError: backend.db_validators` |
| API import | **Failed** at the malformed `created_at DESC` index |
| Owner-filter probe | **Failed** with SQLAlchemy `ArgumentError` because a tuple is passed to `.where()` |
| Async pool inspection | Engine construction succeeded, but inspection confirmed a synchronous `QueuePool`; no live async database connection was verified |
| Local service ports | Probes to the listed PostgreSQL/Redis/MinIO host ports timed out |
| Remote R2 | Not tested |

Missing Python packages used for validation were installed into the project `.venv` only; no dependency manifest was changed during this audit. The installed local environment is not evidence that a clean installation from `requirements.txt` will work.

## Recommended remediation order

1. **Restore importability:** fix the SQLAlchemy index, settings import, and `SecretStr` validator behavior; verify `import backend.app.main` and the model metadata test.
2. **Make database startup reproducible:** add the async PostgreSQL driver to the declared dependencies, correct the Alembic SSL helper import, use an async-compatible pool, and run migrations against a disposable PostgreSQL service.
3. **Secure and repair history access:** replace `X-Owner-Id` with verified authentication, fail closed when no identity exists, implement SQLAlchemy owner predicates, and test cross-owner list/detail/delete behavior.
4. **Align privileges and model registration:** decide which role owns model-version upserts and make startup and grants agree.
5. **Make persistence recoverable:** Analysis rows are committed before response and failures are explicit; consider an outbox only if retained uploads need durable retries.
6. **Complete artifact lifecycle:** persist image metadata and `Artifact` rows, return authorized retrieval URLs, and make deletion/retention clean up objects with retries and consistency guarantees.
7. **Correct history pagination and cache parity:** implemented with composite cursors and cache-hit response parity coverage.
8. **Fix Redis rate limiting:** Lua atomic check/add and correct Retry-After are implemented; run the documented real-Redis concurrency test before deployment.
9. **Consolidate configuration and storage:** choose one runtime settings source and one storage abstraction; clarify `hybrid` semantics; repair `.env` parsing, Compose port alignment, and the sample configuration.
10. **Connect and verify the frontend:** migrate history reads/writes from local storage to the server API, then test upload -> persistence -> history -> artifact retrieval -> delete/retention end to end.
11. **Run an operational smoke suite:** with PostgreSQL, Redis, and the selected object store running, verify health checks, migrations, authentication, rate limiting, upload persistence, history access, deletion, and retention. Keep R2 verification separate because it is a different storage boundary.
