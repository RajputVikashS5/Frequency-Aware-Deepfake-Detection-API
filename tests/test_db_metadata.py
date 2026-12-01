"""Metadata tests for the storage-layer tables (no database required).

These tests inspect the SQLAlchemy model metadata directly - no running
PostgreSQL is needed, only ``sqlalchemy`` installed. They verify that the
four tables, their CHECK constraints, their indexes (including the
partial index), and their foreign keys are defined as the guide requires.
"""

from __future__ import annotations

import pytest

# Skip the module (not error) until the user installs the new packages.
pytest.importorskip("sqlalchemy", reason="sqlalchemy not installed yet")

from sqlalchemy import Boolean, Float, Integer, String, Text  # noqa: E402
from sqlalchemy.dialects.postgresql import JSON, UUID  # noqa: E402

from backend.app.db.base import Base  # noqa: E402
from backend.app.db.models import Analysis, Artifact, AuditLog, ModelVersion  # noqa: E402

EXPECTED_TABLES = {"model_versions", "analyses", "artifacts", "audit_log"}

# The legacy tables that must NOT be managed by this package.
LEGACY_TABLES = {
    "predictions",
    "model_results",
    "task_detections",
    "model_performance_logs",
    "system_metrics",
    "audit_logs",
}


def test_exactly_four_tables_are_defined():
    assert set(Base.metadata.tables.keys()) == EXPECTED_TABLES


def test_no_legacy_table_leaks_into_new_metadata():
    assert Base.metadata.tables.keys().isdisjoint(LEGACY_TABLES)


# ---------------------------------------------------------------------------
# CHECK constraints
# ---------------------------------------------------------------------------

def test_check_constraints_exist_on_all_four_tables():
    for table_name in EXPECTED_TABLES:
        table = Base.metadata.tables[table_name]
        checks = [c for c in table.constraints if c.__class__.__name__ == "CheckConstraint"]
        assert checks, f"{table_name} has no CHECK constraint"


def test_model_versions_task_check_allows_only_two_values():
    table = Base.metadata.tables["model_versions"]
    check = next(
        c
        for c in table.constraints
        if c.__class__.__name__ == "CheckConstraint" and "task" in str(c.sqltext)
    )
    sql = str(check.sqltext)
    assert "ai_generated_vs_real" in sql
    assert "face_manipulation" in sql
    assert "IN" in sql.upper()


def test_analyses_status_check():
    table = Base.metadata.tables["analyses"]
    check = next(
        c
        for c in table.constraints
        if c.__class__.__name__ == "CheckConstraint" and "status" in str(c.sqltext)
    )
    for value in ("completed", "failed", "in_progress"):
        assert value in str(check.sqltext)


def test_artifacts_storage_backend_check():
    table = Base.metadata.tables["artifacts"]
    check = next(
        c
        for c in table.constraints
        if c.__class__.__name__ == "CheckConstraint" and "storage_backend" in str(c.sqltext)
    )
    assert "s3" in str(check.sqltext) and "local" in str(check.sqltext)


def test_audit_log_event_action_check():
    table = Base.metadata.tables["audit_log"]
    check = next(
        c
        for c in table.constraints
        if c.__class__.__name__ == "CheckConstraint" and "event_action" in str(c.sqltext)
    )
    for value in ("create", "read", "update", "delete"):
        assert value in str(check.sqltext)


# ---------------------------------------------------------------------------
# Indexes
# ---------------------------------------------------------------------------

def test_partial_index_exists_on_analyses():
    table = Base.metadata.tables["analyses"]
    partial = [
        idx
        for idx in table.indexes
        if idx.dialect_options.get("postgresql", {}).get("where") is not None
    ]
    assert partial, "expected a partial index on analyses"
    where_clause = partial[0].dialect_options["postgresql"]["where"]
    assert "completed" in where_clause.text


def test_owner_completed_index_orders_created_at_descending():
    index = next(
        idx
        for idx in Base.metadata.tables["analyses"].indexes
        if idx.name == "idx_analyses_owner_completed"
    )

    assert index.expressions[0].name == "owner_id"
    assert str(index.expressions[1]).endswith("created_at DESC")


def test_foreign_keys_are_indexed():
    analysis = Base.metadata.tables["analyses"]
    analysis_indexed = {c.name for idx in analysis.indexes for c in idx.columns}
    assert "model_version_id" in analysis_indexed

    artifact = Base.metadata.tables["artifacts"]
    artifact_indexed = {c.name for idx in artifact.indexes for c in idx.columns}
    assert "analysis_id" in artifact_indexed


def test_time_based_queries_are_indexed():
    for table_name, column in (
        ("model_versions", "created_at"),
        ("analyses", "created_at"),
        ("artifacts", "created_at"),
        ("audit_log", "timestamp"),
    ):
        table = Base.metadata.tables[table_name]
        indexed = {c.name for idx in table.indexes for c in idx.columns}
        assert column in indexed, f"{table_name}.{column} is not indexed"


def test_checkpoint_hash_is_unique():
    table = Base.metadata.tables["model_versions"]
    unique_indexes = [idx for idx in table.indexes if idx.unique]
    unique_columns = {c.name for idx in unique_indexes for c in idx.columns}
    assert "checkpoint_hash" in unique_columns


# ---------------------------------------------------------------------------
# Foreign keys / ondelete
# ---------------------------------------------------------------------------

def test_analyses_model_version_fk_is_set_null():
    table = Base.metadata.tables["analyses"]
    fk = next(fk for fk in table.foreign_keys if fk.parent.name == "model_version_id")
    assert fk.column.table.name == "model_versions"
    assert fk.ondelete == "SET NULL"
    # The analysis row survives if its model version is removed.
    assert fk.parent.nullable is True


def test_artifacts_analysis_fk_is_cascade():
    table = Base.metadata.tables["artifacts"]
    fk = next(fk for fk in table.foreign_keys if fk.parent.name == "analysis_id")
    assert fk.column.table.name == "analyses"
    assert fk.ondelete == "CASCADE"
    assert fk.parent.nullable is False


# ---------------------------------------------------------------------------
# Column types
# ---------------------------------------------------------------------------

def test_id_columns_are_uuid():
    for table_name in EXPECTED_TABLES:
        table = Base.metadata.tables[table_name]
        assert isinstance(table.c.id.type, UUID)
        assert table.c.id.primary_key


def test_column_types_match_guide_fields():
    mv = Base.metadata.tables["model_versions"]
    assert isinstance(mv.c.task.type, String)
    assert isinstance(mv.c.label_map.type, JSON)
    assert isinstance(mv.c.val_accuracy.type, Float)
    assert isinstance(mv.c.is_available.type, Boolean)

    a = Base.metadata.tables["analyses"]
    assert isinstance(a.c.input_sha256.type, String)
    assert isinstance(a.c.face_bounding_box.type, JSON)
    assert isinstance(a.c.spectral_profile.type, JSON)
    assert isinstance(a.c.input_width.type, Integer)

    art = Base.metadata.tables["artifacts"]
    assert isinstance(art.c.filesize_bytes.type, Integer)
    assert isinstance(art.c.description.type, Text)

    al = Base.metadata.tables["audit_log"]
    assert isinstance(al.c.details.type, JSON)
    assert isinstance(al.c.success.type, Boolean)


def test_uuid_columns_are_string_backed():
    """UUIDs are stored as strings (as_uuid=False)."""
    for table_name in EXPECTED_TABLES:
        table = Base.metadata.tables[table_name]
        assert table.c.id.type.as_uuid is False


# ---------------------------------------------------------------------------
# ORM relationships
# ---------------------------------------------------------------------------

def test_relationships_are_back_populated():
    mv_analyses = ModelVersion.analyses.property
    assert mv_analyses.mapper.class_ is Analysis
    assert mv_analyses.back_populates == "model_version"

    a_mv = Analysis.model_version.property
    assert a_mv.mapper.class_ is ModelVersion
    assert a_mv.back_populates == "analyses"

    a_artifacts = Analysis.artifacts.property
    assert a_artifacts.mapper.class_ is Artifact
    assert a_artifacts.back_populates == "analysis"
    assert "delete-orphan" in a_artifacts.cascade

    art_a = Artifact.analysis.property
    assert art_a.mapper.class_ is Analysis
    assert art_a.back_populates == "artifacts"
