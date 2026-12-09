# Codebase Audit — Fix Log (2026-12-06)

Full-repo audit found ~50 candidate issues. After verifying each against the
actual code, several agent-reported "critical/high" items turned out to be
false positives (the code was already correct). This log records what was
genuinely fixed, what was already safe, and what was deferred.

All backend tests: 352 passed, 1 skipped. All frontend tests: 31 passed.

---

## GENUINELY FIXED

### 1. Redis `increment_metric` race (was CRITICAL)
`backend/app/redis_cache.py` — `INCRBY` + `EXPIRE` were two separate commands,
so a concurrent request could observe a counter with no TTL (unbounded memory
growth). Replaced with an atomic Lua script that preserves the original
"TTL armed only on the first increment" semantics.

### 2. Naive `datetime.utcnow()` (was HIGH)
- `backend/app/history_service.py:432` retention cutoff
- `backend/app/db/models.py` all `created_at`/`updated_at`/`timestamp` defaults
- `backend/app/storage_manager.py` S3 key generation + upload metadata

`utcnow()` is deprecated (Python 3.12+) and produces naive datetimes that
can raise `TypeError` against timezone-aware PostgreSQL columns. Switched to
`datetime.now(timezone.utc)` and made the ORM columns `DateTime(timezone=True)`,
matching the Alembic migration `0001_create_storage_layer.py`.

### 3. Silent S3→local fallback in pure-S3 mode (was HIGH)
`backend/app/storage_manager.py` — when `storage_type == "s3"`, an S3 init
failure silently disabled S3 and wrote to ephemeral local disk (data loss on
restart, no alert). Now: in pure-S3 mode the failure is raised so ops is
alerted; hybrid/local modes still fall back to local. Also added a `close()`
method to release the S3 client.

### 4. Login open redirect (was HIGH, security)
`frontend/src/pages/LoginPage.jsx` — `location.state?.from?.pathname` was used
to navigate without validation, allowing `//evil.com`. Now validates the path
starts with a single `/` (not `//`) and falls back to `/analyze`.

### 5. Stale in-memory cache shadowed retained artifacts (was not caught by the agent; surfaced by a failing test)
`frontend/src/services/analysisService.js` `getAnalysisById` — for a persisted
analysis it returned the in-memory `activeResults` entry, which omits the
`artifacts` array. After navigating History → View → Results, the "Open
retained image" button never appeared. Now a persisted id fetches the
authoritative server record (which has artifacts) while preserving the live
blob preview. Fixed the failing `HistoryFlow.test.jsx`.

---

## VERIFIED CORRECT (false positives — no change needed)

- **Label-encoding "inversion"** (`deepfake_2026_manifest.py`, `kaggle_datasets.py`):
  not a bug. `RAW_LABEL_MAPPING = {REAL:1, FAKE:0}` validates the source CSV
  (which uses REAL=1/FAKE=0); `NORMALIZED_LABEL_MAPPING = {REAL:0, FAKE:1}`
  maps to the training convention. Consistent and correct. Only added a
  clarifying comment to `kaggle_datasets.py`.
- **Blob URL leak** (`AnalyzePage.jsx`): already handled — `readImageForSession`
  is inside a try/catch and the object URL is revoked on both paths.
- **`service.py` dimensions `IndexError`**: already guarded by `if "x" in ...`.
- **IDOR in `delete_analysis`** (H-3): `delete_analysis` routes through the
  owner-scoped `get_analysis`, so cross-user deletion is blocked.
- **`ResultsPage` race condition** (H-13): already guarded with an `active` flag
  in the `useEffect` cleanup.
- **Google OAuth broad `ValueError`** (`routes/auth.py`): intentional —
  `ValueError` → 401 (bad token) vs `GoogleAuthError` → 503 (service issue) is
  correct and desirable.
- **Path-traversal in storage keys** (H-5): `_sanitize_segment` already maps
  empty/`..` to `_`.

---

## DEFERRED (architectural / needs a design decision, not a quick fix)

- **Two parallel DB systems** (legacy sync `database.py`/`service.py`/`repository.py`
  vs new async `db/*`). Consolidating requires migrating all legacy callers —
  a larger refactor, not a one-line fix. Documented as tech debt.
- **Dead `main_fixed.py`** (539 lines, not imported anywhere): recommended
  deletion, left in place since it's a large file and possibly intentional.
- **`config.py` `SecretStr` auto-unwrap** (M-10): defeats Pydantic's leak
  protection; migrating all legacy callers to `settings.get_secret_value()` is
  broader. Noted.
- **JWT secret length vs entropy** (M-3): the `len(secret) < 32` check is a
  reasonable minimum; entropy validation is a nuance, not a bug.
- **Health check "degraded" on missing model** (M-9): cosmetic; currently reports
  `inference_available:false` which is accurate.
- **Frontend session-token XSS note, history stale-closure, console spam,
  `formatBytes` guards, unused config field** — low priority polish items.
