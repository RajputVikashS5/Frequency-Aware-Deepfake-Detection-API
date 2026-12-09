"""Storage-layer foundation: model_versions, analyses, artifacts, audit_log.

Revision ID: 0001
Revises:
Create Date: 2026-11-28

Creates the four tables managed by the storage layer package
(backend/app/db/), their CHECK constraints, indexes (including one
partial index), and the append-only trigger on audit_log.

Roles and permissions are NOT created by this migration (D4). Role
creation and grants live in deploy/sql/grants.sql, to be run by the owner
role after migrations.

NOTE: upgrade() contains no DROP statement. The pre-existing legacy
tables (predictions, model_results, task_detections,
model_performance_logs, system_metrics, audit_logs) were created outside
of Alembic and are not managed by it; they are left untouched.
"""

from __future__ import annotations

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ------------------------------------------------------------------
    # model_versions
    # ------------------------------------------------------------------
    op.create_table(
        "model_versions",
        sa.Column("id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("checkpoint_hash", sa.String(length=64), nullable=False),
        sa.Column("checkpoint_path", sa.String(length=512), nullable=False),
        sa.Column("checkpoint_filename", sa.String(length=255), nullable=False),
        sa.Column("task", sa.String(length=50), nullable=False),
        sa.Column("architecture", sa.String(length=100), nullable=True),
        sa.Column("model_input_size", sa.Integer(), nullable=True),
        sa.Column("source_resolution", sa.Integer(), nullable=True),
        sa.Column("label_map", postgresql.JSON(), nullable=True),
        sa.Column("dataset", sa.String(length=255), nullable=True),
        sa.Column("dataset_version", sa.String(length=100), nullable=True),
        sa.Column("training_epoch", sa.Integer(), nullable=True),
        sa.Column("val_accuracy", sa.Float(), nullable=True),
        sa.Column("is_available", sa.Boolean(), nullable=False),
        sa.Column("unavailable_reason", sa.Text(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "task IN ('ai_generated_vs_real', 'face_manipulation')",
            name="ck_model_versions_task",
        ),
    )
    op.create_index(
        "ix_model_versions_checkpoint_hash",
        "model_versions",
        ["checkpoint_hash"],
        unique=True,
    )
    op.create_index("ix_model_versions_created_at", "model_versions", ["created_at"])
    op.create_index("ix_model_versions_task", "model_versions", ["task"])
    op.create_index(
        "idx_model_versions_task_created",
        "model_versions",
        ["task", "created_at"],
    )

    # ------------------------------------------------------------------
    # analyses
    # ------------------------------------------------------------------
    op.create_table(
        "analyses",
        sa.Column("id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("owner_id", sa.String(length=100), nullable=True),
        sa.Column("input_filename", sa.String(length=512), nullable=False),
        sa.Column("input_sha256", sa.String(length=64), nullable=True),
        sa.Column("input_width", sa.Integer(), nullable=True),
        sa.Column("input_height", sa.Integer(), nullable=True),
        sa.Column("input_filesize_kb", sa.Float(), nullable=True),
        sa.Column("input_content_type", sa.String(length=50), nullable=True),
        sa.Column("model_version_id", postgresql.UUID(as_uuid=False), nullable=True),
        sa.Column("prediction", sa.String(length=50), nullable=True),
        sa.Column("score", sa.Float(), nullable=True),
        sa.Column("real_probability", sa.Float(), nullable=True),
        sa.Column("fake_probability", sa.Float(), nullable=True),
        sa.Column("verdict", sa.String(length=50), nullable=False),
        sa.Column("in_domain", sa.Boolean(), nullable=True),
        sa.Column("domain_warning", sa.Text(), nullable=True),
        sa.Column("processing_time_ms", sa.Float(), nullable=True),
        sa.Column("face_detected", sa.Boolean(), nullable=True),
        sa.Column("face_bounding_box", postgresql.JSON(), nullable=True),
        sa.Column("status", sa.String(length=50), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("forensic_metadata", postgresql.JSON(), nullable=True),
        sa.Column("spectral_profile", postgresql.JSON(), nullable=True),
        sa.ForeignKeyConstraint(
            ["model_version_id"],
            ["model_versions.id"],
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "status IN ('completed', 'failed', 'in_progress')",
            name="ck_analyses_status",
        ),
    )
    op.create_index("ix_analyses_created_at", "analyses", ["created_at"])
    op.create_index(
        "idx_analyses_created_verdict", "analyses", ["created_at", "verdict"]
    )
    op.create_index("idx_analyses_owner_created", "analyses", ["owner_id", "created_at"])
    op.create_index("ix_analyses_input_sha256", "analyses", ["input_sha256"])
    op.create_index("ix_analyses_model_version_id", "analyses", ["model_version_id"])
    # Partial index: owner-scoped history queries only look at completed
    # records.
    op.create_index(
        "idx_analyses_owner_completed",
        "analyses",
        ["owner_id", sa.text("created_at DESC")],
        unique=False,
        postgresql_where=sa.text("status = 'completed'"),
    )

    # ------------------------------------------------------------------
    # artifacts
    # ------------------------------------------------------------------
    op.create_table(
        "artifacts",
        sa.Column("id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("analysis_id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("artifact_type", sa.String(length=50), nullable=False),
        sa.Column("storage_backend", sa.String(length=20), nullable=False),
        sa.Column("storage_key", sa.String(length=512), nullable=False),
        sa.Column("content_type", sa.String(length=50), nullable=True),
        sa.Column("width", sa.Integer(), nullable=True),
        sa.Column("height", sa.Integer(), nullable=True),
        sa.Column("filesize_bytes", sa.Integer(), nullable=True),
        sa.Column("description", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(
            ["analysis_id"],
            ["analyses.id"],
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "storage_backend IN ('s3', 'local')",
            name="ck_artifacts_storage_backend",
        ),
    )
    op.create_index("ix_artifacts_created_at", "artifacts", ["created_at"])
    op.create_index("ix_artifacts_analysis_id", "artifacts", ["analysis_id"])
    op.create_index(
        "idx_artifacts_analysis_type",
        "artifacts",
        ["analysis_id", "artifact_type"],
    )

    # ------------------------------------------------------------------
    # audit_log (append-only)
    # ------------------------------------------------------------------
    op.create_table(
        "audit_log",
        sa.Column("id", postgresql.UUID(as_uuid=False), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("event_type", sa.String(length=100), nullable=False),
        sa.Column("event_action", sa.String(length=50), nullable=False),
        sa.Column("owner_id", sa.String(length=100), nullable=True),
        sa.Column("client_ip", sa.String(length=45), nullable=True),
        sa.Column("user_agent", sa.Text(), nullable=True),
        sa.Column("resource_type", sa.String(length=50), nullable=True),
        sa.Column("resource_id", sa.String(length=100), nullable=True),
        sa.Column("details", postgresql.JSON(), nullable=True),
        sa.Column("success", sa.Boolean(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("request_id", sa.String(length=100), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.CheckConstraint(
            "event_action IN ('create', 'read', 'update', 'delete')",
            name="ck_audit_log_event_action",
        ),
    )
    op.create_index("ix_audit_log_timestamp", "audit_log", ["timestamp"])
    op.create_index(
        "idx_audit_log_type_timestamp", "audit_log", ["event_type", "timestamp"]
    )
    op.create_index(
        "idx_audit_log_resource", "audit_log", ["resource_type", "resource_id"]
    )
    op.create_index("ix_audit_log_owner_id", "audit_log", ["owner_id"])
    op.create_index("ix_audit_log_request_id", "audit_log", ["request_id"])

    # Append-only guard: reject every UPDATE and DELETE on audit_log.
    op.execute(
        """
        CREATE FUNCTION prevent_audit_log_mutation() RETURNS trigger
        LANGUAGE plpgsql
        AS $$
        BEGIN
            RAISE EXCEPTION 'audit_log is append-only: % is not permitted', TG_OP;
            RETURN NULL;
        END;
        $$;
        """
    )
    op.execute(
        """
        CREATE TRIGGER trg_audit_log_append_only
        BEFORE UPDATE OR DELETE ON audit_log
        FOR EACH ROW
        EXECUTE FUNCTION prevent_audit_log_mutation();
        """
    )


def downgrade() -> None:
    # Drop the append-only trigger and function first (they reference
    # audit_log).
    op.execute("DROP TRIGGER IF EXISTS trg_audit_log_append_only ON audit_log;")
    op.execute("DROP FUNCTION IF EXISTS prevent_audit_log_mutation();")

    # Drop tables in reverse dependency order. DROP TABLE also drops the
    # indexes, checks, and constraints attached to each table.
    op.drop_table("audit_log")
    op.drop_table("artifacts")
    op.drop_table("analyses")
    op.drop_table("model_versions")
