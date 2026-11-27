"""Pydantic schemas for database operations and API responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field, ConfigDict


class PredictionRecordCreate(BaseModel):
    """Schema for creating a new prediction record."""

    filename: str
    sha256_hash: str
    file_size_kb: float
    width: int
    height: int
    face_detected: bool
    face_bounding_box: Optional[dict[str, int]] = None
    verdict_state: str
    inference_available: bool
    total_processing_time_ms: Optional[float] = None
    status: str
    client_ip: Optional[str] = None
    user_agent: Optional[str] = None
    request_id: Optional[str] = None
    s3_image_key: Optional[str] = None
    s3_visualizations_key: Optional[str] = None
    forensic_metadata: Optional[dict[str, Any]] = None
    spectral_profile: Optional[list[dict[str, Any]]] = None
    extended_forensics: Optional[dict[str, Any]] = None


class ModelResultCreate(BaseModel):
    """Schema for creating a model result."""

    model_key: str
    model_name: str
    model_version: Optional[str] = None
    task: Optional[str] = None
    prediction: Optional[str] = None
    score: Optional[float] = None
    real_probability: Optional[float] = None
    fake_probability: Optional[float] = None
    label_semantics: Optional[str] = None
    score_type: Optional[str] = None
    processing_time_ms: Optional[float] = None
    available: bool = False
    checkpoint_status: Optional[str] = None
    applicable_task: bool = True
    calibrated: bool = False
    calibration_method: Optional[str] = None
    calibration_dataset: Optional[str] = None
    calibration_status: str = "uncalibrated"
    reason: Optional[str] = None
    diagnostics: Optional[dict[str, Any]] = None


class TaskDetectionCreate(BaseModel):
    """Schema for creating a task detection record."""

    task: str
    label_semantics: str
    verdict: str
    available: bool
    model_agreement: Optional[str] = None
    warning: Optional[str] = None
    contributing_models: Optional[list[str]] = None


class PredictionRecordResponse(BaseModel):
    """Schema for prediction record API response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    filename: str
    sha256_hash: str
    file_size_kb: float
    width: int
    height: int
    face_detected: bool
    verdict_state: str
    inference_available: bool
    status: str
    total_processing_time_ms: Optional[float] = None


class ModelResultResponse(BaseModel):
    """Schema for model result API response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    model_key: str
    model_name: str
    prediction: Optional[str] = None
    score: Optional[float] = None
    real_probability: Optional[float] = None
    fake_probability: Optional[float] = None
    processing_time_ms: Optional[float] = None
    calibrated: bool


class TaskDetectionResponse(BaseModel):
    """Schema for task detection API response."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    task: str
    verdict: str
    model_agreement: Optional[str] = None


class PredictionDetailResponse(BaseModel):
    """Comprehensive prediction response with all related data."""

    model_config = ConfigDict(from_attributes=True)

    prediction: PredictionRecordResponse
    model_results: list[ModelResultResponse]
    task_detections: list[TaskDetectionResponse]


class PredictionQueryParams(BaseModel):
    """Query parameters for fetching predictions."""

    limit: int = Field(default=50, ge=1, le=1000)
    offset: int = Field(default=0, ge=0)
    verdict_state: Optional[str] = None
    task: Optional[str] = None
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    face_detected: Optional[bool] = None


class AnalyticsStatsResponse(BaseModel):
    """Analytics statistics response."""

    total_predictions: int
    predictions_last_24h: int
    predictions_last_7d: int
    verdict_distribution: dict[str, int]
    model_performance: dict[str, dict[str, Any]]
    cache_hit_rate: Optional[float] = None
    avg_processing_time_ms: Optional[float] = None


class ModelPerformanceResponse(BaseModel):
    """Model performance metrics response."""

    model_key: str
    task: Optional[str] = None
    prediction_count: int
    avg_processing_time_ms: Optional[float] = None
    real_count: int
    fake_count: int
    inconclusive_count: int
    error_count: int
