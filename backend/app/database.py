"""SQLAlchemy database models for prediction storage and analytics."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    Integer,
    String,
    Text,
    Index,
    ForeignKey,
)
from sqlalchemy.dialects.postgresql import JSON, UUID
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship

Base = declarative_base()


def generate_uuid() -> str:
    """Generate a UUID string for primary keys."""
    return str(uuid.uuid4())


class PredictionRecord(Base):
    """Main prediction table storing all inference results and metadata."""

    __tablename__ = "predictions"

    # Primary identification
    id = Column(UUID(as_uuid=False), primary_key=True, default=generate_uuid)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Image metadata
    filename = Column(String(512), nullable=False)
    sha256_hash = Column(String(64), unique=True, index=True, nullable=False)
    file_size_kb = Column(Float, nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)

    # Face detection results
    face_detected = Column(Boolean, default=False, nullable=False)
    face_bounding_box = Column(JSON, nullable=True)  # {x, y, w, h}

    # Overall verdict
    verdict_state = Column(String(50), nullable=False, index=True)  # "LIKELY REAL", "LIKELY MANIPULATED", etc.
    inference_available = Column(Boolean, default=False, nullable=False)

    # Processing metadata
    total_processing_time_ms = Column(Float, nullable=True)
    status = Column(String(50), nullable=False)  # "inference_complete", "diagnostic_complete"

    # Request context
    client_ip = Column(String(45), nullable=True)  # IPv6 max length
    user_agent = Column(Text, nullable=True)
    request_id = Column(String(100), nullable=True, index=True)

    # Storage references
    s3_image_key = Column(String(512), nullable=True)  # S3 object key for uploaded image
    s3_visualizations_key = Column(String(512), nullable=True)  # S3 key for visualization bundle

    # Detailed forensic analysis (compressed JSON)
    forensic_metadata = Column(JSON, nullable=True)  # {brightness, contrast, etc.}
    spectral_profile = Column(JSON, nullable=True)  # FFT radial profile
    extended_forensics = Column(JSON, nullable=True)  # Full extended analysis

    # Relationships
    model_results = relationship("ModelResult", back_populates="prediction", cascade="all, delete-orphan")
    task_detections = relationship("TaskDetection", back_populates="prediction", cascade="all, delete-orphan")

    # Indexes for common queries
    __table_args__ = (
        Index("idx_predictions_created_verdict", "created_at", "verdict_state"),
        Index("idx_predictions_hash_created", "sha256_hash", "created_at"),
    )


class ModelResult(Base):
    """Individual model prediction results (RGB, FFT, Fusion)."""

    __tablename__ = "model_results"

    id = Column(UUID(as_uuid=False), primary_key=True, default=generate_uuid)
    prediction_id = Column(UUID(as_uuid=False), ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Model identification
    model_key = Column(String(50), nullable=False, index=True)  # "rgb", "fft", "fusion"
    model_name = Column(String(100), nullable=False)
    model_version = Column(String(100), nullable=True)
    task = Column(String(50), nullable=True, index=True)  # "cifake", "faceforensicspp", etc.

    # Prediction results
    prediction = Column(String(50), nullable=True)  # "likely_real", "likely_manipulated", etc.
    score = Column(Float, nullable=True)
    real_probability = Column(Float, nullable=True)
    fake_probability = Column(Float, nullable=True)

    # Model metadata
    label_semantics = Column(String(100), nullable=True)
    score_type = Column(String(100), nullable=True)
    processing_time_ms = Column(Float, nullable=True)

    # Status and applicability
    available = Column(Boolean, default=False, nullable=False)
    checkpoint_status = Column(String(50), nullable=True)
    applicable_task = Column(Boolean, default=True, nullable=False)

    # Calibration information
    calibrated = Column(Boolean, default=False, nullable=False)
    calibration_method = Column(String(100), nullable=True)
    calibration_dataset = Column(String(100), nullable=True)
    calibration_status = Column(String(50), default="uncalibrated", nullable=False)

    # Diagnostic information
    reason = Column(Text, nullable=True)
    diagnostics = Column(JSON, nullable=True)

    # Relationships
    prediction = relationship("PredictionRecord", back_populates="model_results")

    # Indexes
    __table_args__ = (
        Index("idx_model_results_prediction_model", "prediction_id", "model_key"),
        Index("idx_model_results_task_created", "task", "created_at"),
    )


class TaskDetection(Base):
    """Task-level detection results (AI-generated vs real, Deepfake vs authentic)."""

    __tablename__ = "task_detections"

    id = Column(UUID(as_uuid=False), primary_key=True, default=generate_uuid)
    prediction_id = Column(UUID(as_uuid=False), ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)

    # Task identification
    task = Column(String(100), nullable=False, index=True)  # "ai_generated_vs_real", "deepfake_manipulation_vs_authentic"
    label_semantics = Column(String(200), nullable=False)

    # Detection results
    verdict = Column(String(50), nullable=False, index=True)
    available = Column(Boolean, default=False, nullable=False)
    model_agreement = Column(String(20), nullable=True)  # "agree", "disagree"

    # Warning information
    warning = Column(Text, nullable=True)

    # Model details (array of model keys that contributed)
    contributing_models = Column(JSON, nullable=True)  # ["rgb", "fft", "fusion"]

    # Relationships
    prediction = relationship("PredictionRecord", back_populates="task_detections")

    # Indexes
    __table_args__ = (
        Index("idx_task_detections_task_verdict", "task", "verdict"),
    )


class ModelPerformanceLog(Base):
    """Aggregated performance metrics for model monitoring."""

    __tablename__ = "model_performance_logs"

    id = Column(UUID(as_uuid=False), primary_key=True, default=generate_uuid)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Model identification
    model_key = Column(String(50), nullable=False, index=True)
    model_version = Column(String(100), nullable=True)
    task = Column(String(50), nullable=True, index=True)

    # Performance metrics (hourly aggregation)
    prediction_count = Column(Integer, default=0, nullable=False)
    avg_processing_time_ms = Column(Float, nullable=True)
    min_processing_time_ms = Column(Float, nullable=True)
    max_processing_time_ms = Column(Float, nullable=True)

    # Result distribution
    real_count = Column(Integer, default=0, nullable=False)
    fake_count = Column(Integer, default=0, nullable=False)
    inconclusive_count = Column(Integer, default=0, nullable=False)

    # Error tracking
    error_count = Column(Integer, default=0, nullable=False)
    error_details = Column(JSON, nullable=True)

    # Indexes
    __table_args__ = (
        Index("idx_perf_logs_timestamp_model", "timestamp", "model_key"),
    )


class SystemMetrics(Base):
    """System-wide metrics for monitoring and alerting."""

    __tablename__ = "system_metrics"

    id = Column(UUID(as_uuid=False), primary_key=True, default=generate_uuid)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Metrics type
    metric_type = Column(String(50), nullable=False, index=True)  # "cache", "storage", "api"

    # Cache metrics
    cache_hit_rate = Column(Float, nullable=True)
    cache_miss_rate = Column(Float, nullable=True)
    redis_memory_used_mb = Column(Float, nullable=True)

    # Storage metrics
    s3_upload_count = Column(Integer, nullable=True)
    s3_download_count = Column(Integer, nullable=True)
    s3_avg_upload_time_ms = Column(Float, nullable=True)
    s3_storage_used_mb = Column(Float, nullable=True)

    # API metrics
    total_requests = Column(Integer, nullable=True)
    avg_response_time_ms = Column(Float, nullable=True)
    error_rate = Column(Float, nullable=True)

    # Additional details
    details = Column(JSON, nullable=True)

    # Indexes
    __table_args__ = (
        Index("idx_metrics_type_timestamp", "metric_type", "timestamp"),
    )


class AuditLog(Base):
    """Audit trail for sensitive operations."""

    __tablename__ = "audit_logs"

    id = Column(UUID(as_uuid=False), primary_key=True, default=generate_uuid)
    timestamp = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)

    # Event details
    event_type = Column(String(100), nullable=False, index=True)  # "prediction", "cache_invalidation", etc.
    event_action = Column(String(50), nullable=False)  # "create", "read", "update", "delete"

    # User/client context
    client_ip = Column(String(45), nullable=True)
    user_agent = Column(Text, nullable=True)

    # Resource identification
    resource_type = Column(String(50), nullable=True)  # "prediction", "model", "storage"
    resource_id = Column(String(100), nullable=True, index=True)

    # Event details
    details = Column(JSON, nullable=True)
    success = Column(Boolean, default=True, nullable=False)
    error_message = Column(Text, nullable=True)

    # Indexes
    __table_args__ = (
        Index("idx_audit_logs_type_timestamp", "event_type", "timestamp"),
        Index("idx_audit_logs_resource", "resource_type", "resource_id"),
    )
