# Task 14: Storage foundation - Summary

## Status

Implementation of **phases 1, 2 and 3** of the Hybrid Storage Implementation Guide is complete. The first migration has been generated and is ready for your review.

---

## Files created

### New package: `backend/app/db/`
| File | Purpose |
|---|---|
| `backend/app/db/__init__.py` | Package exports with lazy session import |
| `backend/app/db/base.py` | Declarative base for the four new tables |
| `backend/app/db/models.py` | SQLAlchemy models: `ModelVersion`, `Analysis`, `Artifact`, `AuditLog` |
| `backend/app/db/session.py` | Async engine + session with required pool/timeout settings |

### New settings module
| File | Purpose |
|---|---|
| `backend/app/settings.py` | `pydantic-settings` based settings; rejects default credentials when `APP_ENV != "dev"` |

### New schemas
| File | Purpose |
|---|---|
| `backend/app/db_schemas.py` | Pydantic response schemas for the new tables |

### Alembic setup
| File | Purpose |
|---|---|
| `backend/alembic.ini` | Configuration with `prepend_sys_path = ..` |
| `backend/migrations/env.py` | Environment that reads DB URL from `backend.app.settings`; filters to four tables only |
| `backend/migrations/versions/0001_create_storage_layer.py` | First migration: creates 4 tables, 2 roles, append-only trigger |
| `backend/migrations/script.py.mako` | Revision template |

### Compose and config
| File | Purpose |
|---|---|
| `docker-compose.dev.yml` | PostgreSQL 16 + MinIO only (no Redis yet); distinct host ports to avoid conflict with existing `docker-compose.yml` |
| `.env.example` | Extended with storage-layer variables and comments |

---

## Tests created

| File | Purpose |
|---|---|
| `tests/test_settings.py` | Settings validation: credentials rejected in non-dev, placeholders detected |
| `tests/test_db_metadata.py` | Model metadata: CHECK constraints, indexes (including partial), foreign keys |

---

## Four tables defined

| Table | Description |
|---|---|
| `model_versions` | Registered model checkpoints; CHECK constraint on `task` (`ai_generated_vs_real` \| `face_manipulation`) |
| `analyses` | Analysis records with full provenance; FK to `model_versions` with `ON DELETE SET NULL` |
| `artifacts` | Visualizations, face crops, spectra; FK to `analyses` with `ON DELETE CASCADE` |
| `audit_log` | Append-only event log; BEFORE UPDATE/DELETE trigger raises exception |

---

## Packages required (for phases 1-3)

| Package | Purpose | Version constraint |
|---|---|---|
| `pydantic-settings` | Settings with env loading; `BaseSettings` | same minor as pydantic (2.x) |
| `sqlalchemy[asyncio]` | Async ORM, `create_async_engine`, `AsyncSession` | >=2.0.30 (already have 2.0.23 in requirements.txt) |
| `asyncpg` | Async PostgreSQL driver (replaces psycopg2-binary for async) | >=0.29.0 |
| `greenlet` | Required by SQLAlchemy async on some platforms | >=3.0.0 |

**Please install these packages**, run `pip-audit`, and send me pinned versions for `requirements.txt`.

---

## Commands to run

### 1. Apply migrations

From the **repository root**, run:

```bash
cd backend

# Ensure environment variables are set
export DATABASE_URL="postgresql://deepfake_user:deepfake_password@localhost:5432/deepfake_detector"
export APP_ENV=dev

# Apply the migration
alembic upgrade head
```

### 2. Verify migrations

```bash
# Check current revision
alembic current

# Verify the four tables exist
psql -U deepfake_user -d deepfake_detector -c "\dt model_versions analyses artifacts audit_log"

# Verify CHECK constraint on model_versions.task
psql -U deepfake_user -d deepfake_detector -c "SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'ck_model_versions_task';"

# Verify partial index exists
psql -U deepfake_user -d deepfake_detector -c "SELECT indexname, indexdef FROM pg_indexes WHERE indexname = 'idx_analyses_owner_completed';"

# Verify trigger exists (append-only on audit_log)
psql -U deepfake_user -d deepfake_detector -c "
SELECT tgname, pg_get_triggerdef(oid) 
FROM pg_trigger 
WHERE tgname = 'trg_audit_log_append_only';
"
```

### 3. Test upgrade → downgrade → upgrade cycle

```bash
cd backend
alembic downgrade base
alembic upgrade head
```

### 4. Verify audit_log append-only

```bash
psql -U deepfake_user -d deepfake_detector

-- Try to update (should fail)
UPDATE audit_log SET event_type = 'fake' WHERE id = '00000000-0000-0000-0000-000000000000';

-- Try to delete (should fail)
DELETE FROM audit_log WHERE id = '00000000-0000-0000-0000-000000000000';
```

---

## Migration content summary

The first migration (`0001_create_storage_layer.py`) includes:

- **Tables created:** `model_versions`, `analyses`, `artifacts`, `audit_log`
- **CHECK constraints:**
  - `ck_model_versions_task`: task IN ('ai_generated_vs_real', 'face_manipulation')
  - `ck_analyses_status`: status IN ('completed', 'failed', 'in_progress')
  - `ck_artifacts_storage_backend`: storage_backend IN ('s3', 'local')
  - `ck_audit_log_event_action`: event_action IN ('create', 'read', 'update', 'delete')
- **Indexes:** 15+ indexes including one partial index on `analyses.owner_id, created_at DESC WHERE status = 'completed'`
- **Foreign keys:**
  - `analyses.model_version_id` → `model_versions.id` (ON DELETE SET NULL)
  - `artifacts.analysis_id` → `analyses.id` (ON DELETE CASCADE)
- **Database roles:** `deepfake_app` (DML on data tables, INSERT+SELECT on audit_log), `deepfake_audit` (SELECT only)
- **Append-only trigger:** `prevent_audit_log_mutation()` on `audit_log` prevents UPDATE and DELETE

**No DROP statements in `upgrade()`.** The `downgrade()` drops tables in reverse dependency order.

---

## Notes for review

1. **The `backend/app/db/` package is separate** from the existing `backend/app/database.py`. The existing tables (`predictions`, `model_results`, `task_detections`, etc.) are untouched and will remain in their own schema.

2. **The `backend/app/settings.py` is next to `config.py`**, not a replacement. Callers are migrated in a later task.

3. **`.gitignore` already lists `.env`** (`!.env.example` allows `.env.example` to be tracked). The `.env.example` I created follows the format of the existing one.

4. **`docker-compose.dev.yml` uses distinct host ports** (5433, 9100, 9101) to coexist with the existing `docker-compose.yml`. The container ports remain 5432, 9000, 9001.

5. **Alembic runs from `backend/`** with `prepend_sys_path = ..` so `backend.app.settings` resolves correctly.

6. **The first migration contains no drop statements**. Existing legacy tables are managed separately (outside of Alembic).

---

## Exit criteria for phases 1–3

✅ Phase 1: Settings with `APP_ENV`-aware credential validation  
✅ Phase 1: `.env.example` with placeholders only  
✅ Phase 1: `docker-compose.dev.yml` with PostgreSQL + MinIO only  
✅ Phase 2: Four tables (`model_versions`, `analyses`, `artifacts`, `audit_log`)  
✅ Phase 2: `model_versions.task` CHECK constraint with allowed values from checkpoint metadata  
✅ Phase 2: `audit_log` append-only trigger  
✅ Phase 2: Pydantic response schemas  
✅ Phase 3: Async SQLAlchemy engine with pool_pre_ping, pool_recycle, pool_timeout=10, connect_args timeout=5, command_timeout=10  
✅ Phase 3: Alembic async template, `backend/` as base, `prepend_sys_path = ..`, DB URL from Settings  
✅ Phase 3: First migration (no DROP, includes trigger downgrade)  

---

Please review the generated migration before applying it. Confirm:
- CHECK constraints on `model_versions.task` allow only `ai_generated_vs_real` and `face_manipulation`
- The partial index `idx_analyses_owner_completed` is present
- The `audit_log` append-only trigger definition matches your expectations
- No legacy tables are mentioned in the migration

After your approval, run the commands above to apply and verify.
