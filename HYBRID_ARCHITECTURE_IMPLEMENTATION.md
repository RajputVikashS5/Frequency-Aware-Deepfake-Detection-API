# Hybrid Database Architecture Implementation Guide

## Overview
Implement a production-grade hybrid storage system combining:
- **PostgreSQL**: Structured prediction records, analytics, audit logs
- **Redis**: Real-time caching, rate limiting, session management
- **S3/MinIO**: Object storage for images and forensic visualizations
- **Local File System**: Fallback for development/testing

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                   FastAPI Application                       │
└──────────────────────┬──────────────────────────────────────┘
                       │
        ┌──────────────┼──────────────┬──────────────┐
        │              │              │              │
        ▼              ▼              ▼              ▼
   ┌─────────┐  ┌──────────┐  ┌────────────┐  ┌─────────────┐
   │PostgreSQL│  │  Redis   │  │ S3/MinIO  │  │ Local Files │
   │  (ORM)   │  │(Caching) │  │ (Objects) │  │ (Fallback)  │
   └─────────┘  └──────────┘  └────────────┘  └─────────────┘
       │            │               │              │
   Predictions  Rate Limit    Visualizations   Temp Images
   Analytics    Sessions      Face Crops       Dev Data
   Audit Log    Metrics       Uploaded Images  Testing
```

## Implementation Steps

### **Phase 1: Dependencies & Configuration**

#### Step 1.1: Update requirements.txt

Add the following packages:
```
sqlalchemy==2.0.23
psycopg2-binary==2.9.9
redis==5.0.1
boto3==1.28.85
alembic==1.13.0
pydantic-settings==2.1.0
```

#### Step 1.2: Update .env Configuration

```env
# PostgreSQL Configuration
DATABASE_URL=postgresql://user:password@localhost:5432/deepfake_detector
DATABASE_POOL_SIZE=20
DATABASE_MAX_OVERFLOW=10
DATABASE_ECHO=false

# Redis Configuration
REDIS_URL=redis://localhost:6379/0
REDIS_CACHE_TTL=3600
REDIS_MAX_CONNECTIONS=50

# S3/MinIO Configuration
S3_ENABLED=true
S3_ENDPOINT_URL=http://localhost:9000
S3_ACCESS_KEY_ID=minioadmin
S3_SECRET_ACCESS_KEY=minioadmin
S3_BUCKET_NAME=deepfake-detector
S3_REGION=us-east-1

# File Storage Configuration
FILE_STORAGE_TYPE=s3  # Options: s3, local, hybrid
LOCAL_STORAGE_PATH=./data/uploads
```

---

### **Phase 2: Database Models & Schemas**

#### Step 2.1: Create database.py (SQLAlchemy Models)

Create: `backend/app/database.py`

```python
# See database.py implementation in separate section
```

#### Step 2.2: Create database_schemas.py (Pydantic Models)

Create: `backend/app/database_schemas.py`

```python
# See database_schemas.py implementation in separate section
```

---

### **Phase 3: Redis Caching Layer**

#### Step 3.1: Create redis_cache.py

Create: `backend/app/redis_cache.py`

```python
# See redis_cache.py implementation in separate section
```

---

### **Phase 4: S3/Object Storage Layer**

#### Step 4.1: Create storage_manager.py

Create: `backend/app/storage_manager.py`

```python
# See storage_manager.py implementation in separate section
```

---

### **Phase 5: Database Session & Connection Pool**

#### Step 5.1: Create db_session.py

Create: `backend/app/db_session.py`

```python
# See db_session.py implementation in separate section
```

---

### **Phase 6: Database Migrations**

#### Step 6.1: Initialize Alembic

```bash
cd backend
alembic init migrations
```

#### Step 6.2: Create Initial Migration

```bash
alembic revision --autogenerate -m "Initial schema creation"
alembic upgrade head
```

---

### **Phase 7: Integration with Existing API**

#### Step 7.1: Update main.py

Modify the `/api/v1/analyze` endpoint to store predictions.

#### Step 7.2: Create Analytics Endpoints

New endpoints for querying prediction history and metrics.

---

### **Phase 8: Monitoring & Metrics**

#### Step 8.1: Create metrics.py

Track database performance, cache hit rates, storage usage.

---

### **Phase 9: Testing & Deployment**

#### Step 9.1: Unit Tests
#### Step 9.2: Integration Tests
#### Step 9.3: Docker Setup
#### Step 9.4: Health Checks

---

## Implementation Order

1. **Install Dependencies** (5 min)
2. **Update Configuration** (10 min)
3. **Create Database Models** (20 min)
4. **Setup Redis Caching** (15 min)
5. **Setup S3 Storage** (20 min)
6. **Database Migrations** (10 min)
7. **Integrate with API** (30 min)
8. **Add Analytics Endpoints** (25 min)
9. **Testing & Validation** (30 min)

**Total Time: ~2.5 hours**

---

## Success Criteria

- [ ] **Predictions persisted to PostgreSQL with metadata** — unit coverage for the persistence payload and database-write failure is in [tests/test_persistence.py](tests/test_persistence.py); live PostgreSQL verification is in [scripts/smoke_test.py](scripts/smoke_test.py) and remains unproven until that runner passes.
- [ ] **Images cached in Redis for quick retrieval** — not implemented: Redis stores inference metadata, not image bytes. [tests/test_redis_rate_limiting.py](tests/test_redis_rate_limiting.py) asserts the cache excludes image bytes and owner data.
- [ ] **Retained uploads stored in S3 and retrieved by owner-scoped presigned URLs** — endpoint behavior has mocked coverage in [tests/test_history_endpoints.py](tests/test_history_endpoints.py); live MinIO upload/download/deletion is covered by [scripts/smoke_test.py](scripts/smoke_test.py) and remains unproven until that runner passes.
- [ ] **Retention removes expired records and their objects safely** — idempotence and retry-on-object-failure are covered in [tests/test_history_endpoints.py](tests/test_history_endpoints.py); live owner-scoped row/object cleanup is covered by [scripts/smoke_test.py](scripts/smoke_test.py) and remains unproven until that runner passes.
- [ ] **Analytics endpoints queryable** — no proving API integration test is currently identified; this criterion remains unverified.
- [ ] **Fallback to local storage if S3 is unavailable** — intentionally not implemented. `hybrid` selects S3 as authoritative storage; [tests/test_storage_layer.py](tests/test_storage_layer.py) verifies there is no silent local fallback.
- [ ] **Rate limiting via Redis** — the 50-concurrent-request integration test is in [tests/test_redis_rate_limiting.py](tests/test_redis_rate_limiting.py), and the live Redis check is in [scripts/smoke_test.py](scripts/smoke_test.py); leave unchecked until a real Redis run passes.
- [ ] **Zero API response time increase (< 100ms overhead)** — no performance test currently proves this threshold.
- [ ] **All existing endpoints working unchanged** — [tests/test_health.py](tests/test_health.py) covers selected health and analysis behavior, not full endpoint compatibility; the full criterion remains unproven.

### Running the live smoke checks

The Compose file at the repository root publishes PostgreSQL on `5432`, Redis
on `6379`, and MinIO on `9000`. From the repository root:

```powershell
docker compose up -d postgres redis minio minio-client
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
python scripts/smoke_test.py
```

Configure the API and this runner with the same local database, Redis, MinIO,
and JWT settings. The runner applies `alembic upgrade head`, checks for missing
credentials and cross-owner access, exercises 50 concurrent Redis limiter
requests, and performs disposable upload/history/artifact/delete/retention
checks. It refuses remote API/database targets by default. Retention is skipped
if expired rows already exist for its unique test owner, and the smoke run
passes that owner filter to the retention function, so it cannot sweep other
owners' records.
Signed URLs, object keys, credentials, response bodies, and connection strings
are not printed. The R2 verifier is separate; run
`python -m backend.app.r2_verify` only when R2 is enabled and configured.

---

## Monitoring Checklist

- [ ] Database connection pool health
- [ ] Redis cache hit/miss rates
- [ ] S3 upload/download latency
- [ ] Storage usage trends
- [ ] API response times with persistence
- [ ] Error rates during storage operations

