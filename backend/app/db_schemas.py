"""Pydantic response schemas for the storage layer.

These schemas are used for API responses and validation.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ModelVersionCreate(BaseModel):
    """Schema for registering a new model version."""

    checkpoint_hash: str
    checkpoint_path: str
    checkpoint_filename: str
    task: str
    architecture: Optional[str] = None
    model_input_size: Optional[int] = None
    source_resolution: Optional[int] = None
    label_map: Optional[dict[str, int]] = None
    dataset: Optional[str] = None
    dataset_version: Optional[str] = None
    training_epoch: Optional[int] = None
    val_accuracy: Optional[float] = None


class ModelVersionResponse(BaseModel):
    """Schema for model version API response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    checkpoint_hash: str
    checkpoint_path: str
    checkpoint_filename: str
    task: str
    architecture: Optional[str] = None
    model_input_size: Optional[int] = None
    source_resolution: Optional[int] = None
    dataset: Optional[str] = None
    dataset_version: Optional[str] = None
    is_available: bool
    unavailable_reason: Optional[str] = None


class AnalysisCreate(BaseModel):
    """Schema for creating a new analysis record."""

    input_filename: str
    input_sha256: Optional[str] = None
    input_width: Optional[int] = None
    input_height: Optional[int] = None
    input_filesize_kb: Optional[float] = None
    input_content_type: Optional[str] = None
    model_version_id: Optional[str] = None
    prediction: Optional[str] = None
    score: Optional[float] = None
    real_probability: Optional[float] = None
    fake_probability: Optional[float] = None
    verdict: str
    in_domain: Optional[bool] = None
    domain_warning: Optional[str] = None
    processing_time_ms: Optional[float] = None
    face_detected: Optional[bool] = None
    face_bounding_box: Optional[dict[str, int]] = None
    status: str = "completed"
    error_message: Optional[str] = None
    forensic_metadata: Optional[dict[str, Any]] = None
    spectral_profile: Optional[list[dict[str, Any]]] = None


class AnalysisResponse(BaseModel):
    """Schema for analysis API response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    owner_id: Optional[str] = None
    input_filename: str
    input_sha256: Optional[str] = None
    input_width: Optional[int] = None
    input_height: Optional[int] = None
    input_filesize_kb: Optional[float] = None
    input_content_type: Optional[str] = None
    model_version_id: Optional[str] = None
    prediction: Optional[str] = None
    score: Optional[float] = None
    real_probability: Optional[float] = None
    fake_probability: Optional[float] = None
    verdict: str
    in_domain: Optional[bool] = None
    domain_warning: Optional[str] = None
    processing_time_ms: Optional[float] = None
    face_detected: Optional[bool] = None
    status: str
    error_message: Optional[str] = None
    forensic_metadata: Optional[dict[str, Any]] = None
    spectral_profile: Optional[list[dict[str, Any]]] = None


class AnalysisDetailResponse(BaseModel):
    """Comprehensive analysis response with artifacts."""

    model_config = ConfigDict(from_attributes=True)

    analysis: AnalysisResponse
    model_version: Optional[ModelVersionResponse] = None
    artifacts: list[ArtifactResponse] = Field(default_factory=list)


class ArtifactCreate(BaseModel):
    """Schema for creating a new artifact."""

    analysis_id: str
    artifact_type: str
    storage_backend: str
    storage_key: str
    content_type: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    filesize_bytes: Optional[int] = None
    description: Optional[str] = None


class ArtifactResponse(BaseModel):
    """Schema for artifact API response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    analysis_id: str
    artifact_type: str
    storage_backend: str
    storage_key: str
    content_type: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    filesize_bytes: Optional[int] = None
    description: Optional[str] = None


class AuditLogResponse(BaseModel):
    """Schema for audit log API response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    timestamp: datetime
    event_type: str
    event_action: str
    owner_id: Optional[str] = None
    client_ip: Optional[str] = None
    user_agent: Optional[str] = None
    resource_type: Optional[str] = None
    resource_id: Optional[str] = None
    details: Optional[dict[str, Any]] = None
    success: bool
    error_message: Optional[str] = None
    request_id: Optional[str] = None


class AnalysisQueryParams(BaseModel):
    """Query parameters for fetching analyses."""

    limit: int = Field(default=50, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)
    verdict: Optional[str] = None
    task: Optional[str] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    owner_id: Optional[str] = None


class DashboardStats(BaseModel):
    """Dashboard statistics response."""

    total_analyses: int
    analyses_last_24h: int
    analyses_last_7d: int
    verdict_distribution: dict[str, int]
    model_version_count: int
    artifact_count: int