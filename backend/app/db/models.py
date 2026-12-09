"""Storage-layer ORM models: model_versions, analyses, artifacts, audit_log.

These four tables are the ONLY objects Alembic manages for this database
(see the include_object filter in ``backend/migrations/env.py``). The
pre-existing legacy tables in ``backend/app/database.py`` (predictions,
model_results, task_detections, model_performance_logs, system_metrics,
audit_logs) share the same database but a separate declarative Base, and
are intentionally untouched.

``model_versions.task`` is populated from checkpoint metadata (the
``task`` field of the checkpoint / ``InputContract``); the CHECK
constraint admits only the two supported detection tasks.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

def _utcnow():
    return datetime.now(timezone.utc)

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKey,
    Float,
    Index,
    Integer,
    String,
    Text,
    desc,
    text,
)
from sqlalchemy.dialects.postgresql import JSON, UUID
from sqlalchemy.orm import relationship

from .base import Base


def _new_id() -> str:
    """A fresh UUID4 rendered as a string (UUID columns use as_uuid=False)."""
    return str(uuid.uuid4())


class ModelVersion(Base):
    """A registered model checkpoint.

    Populated at startup from the checkpoint hash and its input contract.
    """

    __tablename__ = "model_versions"

    id = Column(UUID(as_uuid=False), primary_key=True, default=_new_id)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(
        DateTime,
        nullable=True,
        default=_utcnow,
        onupdate=_utcnow,
    )

    # Checkpoint identification
    checkpoint_hash = Column(String(64), nullable=False)
    checkpoint_path = Column(String(512), nullable=False)
    checkpoint_filename = Column(String(255), nullable=False)

    # Contract / provenance fields (from checkpoint metadata)
    task = Column(String(50), nullable=False)
    architecture = Column(String(100), nullable=True)
    model_input_size = Column(Integer, nullable=True)
    source_resolution = Column(Integer, nullable=True)
    label_map = Column(JSON, nullable=True)

    # Training provenance
    dataset = Column(String(255), nullable=True)
    dataset_version = Column(String(100), nullable=True)
    training_epoch = Column(Integer, nullable=True)
    val_accuracy = Column(Float, nullable=True)

    # Availability
    is_available = Column(Boolean, nullable=False, default=True)
    unavailable_reason = Column(Text, nullable=True)

    # Relationships
    analyses = relationship("Analysis", back_populates="model_version")

    __table_args__ = (
        CheckConstraint(
            "task IN ('ai_generated_vs_real', 'face_manipulation')",
            name="ck_model_versions_task",
        ),
        Index("ix_model_versions_checkpoint_hash", "checkpoint_hash", unique=True),
        Index("ix_model_versions_created_at", "created_at"),
        Index("ix_model_versions_task", "task"),
        Index("idx_model_versions_task_created", "task", "created_at"),
    )


class Analysis(Base):
    """One /analyze request with full provenance.

    Records which model version produced the verdict, the input image
    facts, and the result. ``status`` is one of completed / failed /
    in_progress (CHECK).
    """

    __tablename__ = "analyses"

    id = Column(UUID(as_uuid=False), primary_key=True, default=_new_id)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)
    updated_at = Column(
        DateTime,
        nullable=True,
        default=_utcnow,
        onupdate=_utcnow,
    )

    # Ownership (optional, for the ownership-checked history endpoints)
    owner_id = Column(String(100), nullable=True)

    # Input provenance
    input_filename = Column(String(512), nullable=False)
    input_sha256 = Column(String(64), nullable=True)
    input_width = Column(Integer, nullable=True)
    input_height = Column(Integer, nullable=True)
    input_filesize_kb = Column(Float, nullable=True)
    input_content_type = Column(String(50), nullable=True)

    # The model version that produced this analysis (FK: ON DELETE SET NULL)
    model_version_id = Column(
        UUID(as_uuid=False),
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
    )

    # Results
    prediction = Column(String(50), nullable=True)
    score = Column(Float, nullable=True)
    real_probability = Column(Float, nullable=True)
    fake_probability = Column(Float, nullable=True)
    verdict = Column(String(50), nullable=False)
    in_domain = Column(Boolean, nullable=True)
    domain_warning = Column(Text, nullable=True)

    # Processing metadata
    processing_time_ms = Column(Float, nullable=True)
    face_detected = Column(Boolean, nullable=True)
    face_bounding_box = Column(JSON, nullable=True)

    # Status
    status = Column(String(50), nullable=False, default="completed")
    error_message = Column(Text, nullable=True)

    # Detailed outputs (compressed JSON)
    forensic_metadata = Column(JSON, nullable=True)
    spectral_profile = Column(JSON, nullable=True)

    # Relationships
    model_version = relationship("ModelVersion", back_populates="analyses")
    artifacts = relationship(
        "Artifact",
        back_populates="analysis",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('completed', 'failed', 'in_progress')",
            name="ck_analyses_status",
        ),
        Index("ix_analyses_created_at", "created_at"),
        Index("idx_analyses_created_verdict", "created_at", "verdict"),
        Index("idx_analyses_owner_created", "owner_id", "created_at"),
        Index("ix_analyses_input_sha256", "input_sha256"),
        Index("ix_analyses_model_version_id", "model_version_id"),
        # Partial index: owner-scoped history queries only look at
        # completed records.
        Index(
            "idx_analyses_owner_completed",
            "owner_id",
            desc("created_at"),
            postgresql_where=text("status = 'completed'"),
        ),
    )


class Artifact(Base):
    """A stored output belonging to one analysis.

    Visualization bundles, face crops, uploaded images, spectra, etc.
    ``storage_backend`` is 's3' or 'local' (CHECK); ``storage_key`` is the
    object key or local path.
    """

    __tablename__ = "artifacts"

    id = Column(UUID(as_uuid=False), primary_key=True, default=_new_id)
    created_at = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    analysis_id = Column(
        UUID(as_uuid=False),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
    )

    artifact_type = Column(String(50), nullable=False)
    storage_backend = Column(String(20), nullable=False)
    storage_key = Column(String(512), nullable=False)

    content_type = Column(String(50), nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    filesize_bytes = Column(Integer, nullable=True)
    description = Column(Text, nullable=True)

    # Relationships
    analysis = relationship("Analysis", back_populates="artifacts")

    __table_args__ = (
        CheckConstraint(
            "storage_backend IN ('s3', 'local')",
            name="ck_artifacts_storage_backend",
        ),
        Index("ix_artifacts_created_at", "created_at"),
        Index("ix_artifacts_analysis_id", "analysis_id"),
        Index("idx_artifacts_analysis_type", "analysis_id", "artifact_type"),
    )


class AuditLog(Base):
    """Append-only audit trail for sensitive operations.

    The first migration attaches a BEFORE UPDATE OR DELETE trigger that
    raises an exception, so rows can never be modified or deleted after
    being written.
    """

    __tablename__ = "audit_log"

    id = Column(UUID(as_uuid=False), primary_key=True, default=_new_id)
    timestamp = Column(DateTime(timezone=True), nullable=False, default=_utcnow)

    event_type = Column(String(100), nullable=False)
    event_action = Column(String(50), nullable=False)

    # Context
    owner_id = Column(String(100), nullable=True)
    client_ip = Column(String(45), nullable=True)  # IPv6 max length
    user_agent = Column(Text, nullable=True)

    # Resource identification
    resource_type = Column(String(50), nullable=True)
    resource_id = Column(String(100), nullable=True)

    # Event details
    details = Column(JSON, nullable=True)
    success = Column(Boolean, nullable=False, default=True)
    error_message = Column(Text, nullable=True)

    # Request tracking
    request_id = Column(String(100), nullable=True)

    __table_args__ = (
        CheckConstraint(
            "event_action IN ('create', 'read', 'update', 'delete')",
            name="ck_audit_log_event_action",
        ),
        Index("ix_audit_log_timestamp", "timestamp"),
        Index("idx_audit_log_type_timestamp", "event_type", "timestamp"),
        Index("idx_audit_log_resource", "resource_type", "resource_id"),
        Index("ix_audit_log_owner_id", "owner_id"),
        Index("ix_audit_log_request_id", "request_id"),
    )
