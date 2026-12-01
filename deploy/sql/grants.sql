-- =============================================================================
-- deploy/sql/grants.sql
--
-- Storage-layer database roles and permissions.
--
-- This script must be run by the owner role (or a database superuser) AFTER
-- migrations have created the tables. Roles and grants are intentionally
-- NOT created by Alembic migrations (D4).
--
-- Roles:
--   deepfake_owner: owns the schema and all objects; runs migrations.
--   deepfake_app:   the running application role; minimal DML grants only.
--                   No DDL privileges; cannot write to model_versions;
--                   INSERT-only on audit_log.
--
-- Use the role names deepfake_owner and deepfake_app everywhere (code,
-- docs, SQL, tests, .env.example).
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Create the roles (if they do not already exist).
--    Both are created NOLOGIN by default. In your deployment assign a
--    password (or map an IAM / peer identity) to the roles you need to
--    log in as:
--      ALTER ROLE deepfake_owner LOGIN PASSWORD 'your_secure_password';
--      ALTER ROLE deepfake_app   LOGIN PASSWORD 'your_secure_password';
-- -----------------------------------------------------------------------------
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

-- -----------------------------------------------------------------------------
-- 2. Schema-level usage
-- -----------------------------------------------------------------------------
GRANT USAGE ON SCHEMA public TO deepfake_owner, deepfake_app;

-- -----------------------------------------------------------------------------
-- 3. Owner role permissions (owns all managed tables)
-- -----------------------------------------------------------------------------
ALTER TABLE model_versions OWNER TO deepfake_owner;
ALTER TABLE analyses       OWNER TO deepfake_owner;
ALTER TABLE artifacts      OWNER TO deepfake_owner;
ALTER TABLE audit_log      OWNER TO deepfake_owner;

GRANT ALL PRIVILEGES ON TABLE model_versions, analyses, artifacts, audit_log
    TO deepfake_owner;

-- -----------------------------------------------------------------------------
-- 4. Application role permissions (minimal DML)
--
-- - model_versions: SELECT only. Run
--   `python scripts/register_model_versions.py` with MIGRATION_DATABASE_URL
--   set to deepfake_owner after migrations/grants and before app startup.
-- - analyses, artifacts: SELECT, INSERT, UPDATE, DELETE (analysis lifecycle).
-- - audit_log: INSERT and SELECT only. The append-only trigger
--   (trg_audit_log_append_only) blocks UPDATE and DELETE at the row level
--   regardless of grants.
-- -----------------------------------------------------------------------------
GRANT SELECT ON model_versions TO deepfake_app;
GRANT SELECT, INSERT, UPDATE, DELETE ON analyses, artifacts TO deepfake_app;
GRANT SELECT, INSERT ON audit_log TO deepfake_app;
