"""Database repository layer for prediction CRUD operations."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Optional

from sqlalchemy import Integer, func, and_, desc
from sqlalchemy.orm import Session

from .database import (
    PredictionRecord,
    ModelResult,
    TaskDetection,
    ModelPerformanceLog,
    SystemMetrics,
    AuditLog,
)
from .database_schemas import (
    PredictionRecordCreate,
    ModelResultCreate,
    TaskDetectionCreate,
)

logger = logging.getLogger(__name__)


class PredictionRepository:
    """Repository for prediction-related database operations."""

    @staticmethod
    def create_prediction(
        db: Session,
        prediction_data: PredictionRecordCreate,
        model_results: list[ModelResultCreate],
        task_detections: list[TaskDetectionCreate],
    ) -> PredictionRecord:
        """
        Create a complete prediction record with model results and task detections.

        Args:
            db: Database session
            prediction_data: Main prediction record data
            model_results: List of model results
            task_detections: List of task detection results

        Returns:
            Created PredictionRecord instance
        """
        try:
            # Create main prediction record
            prediction = PredictionRecord(
                filename=prediction_data.filename,
                sha256_hash=prediction_data.sha256_hash,
                file_size_kb=prediction_data.file_size_kb,
                width=prediction_data.width,
                height=prediction_data.height,
                face_detected=prediction_data.face_detected,
                face_bounding_box=prediction_data.face_bounding_box,
                verdict_state=prediction_data.verdict_state,
                inference_available=prediction_data.inference_available,
                total_processing_time_ms=prediction_data.total_processing_time_ms,
                status=prediction_data.status,
                client_ip=prediction_data.client_ip,
                user_agent=prediction_data.user_agent,
                request_id=prediction_data.request_id,
                s3_image_key=prediction_data.s3_image_key,
                s3_visualizations_key=prediction_data.s3_visualizations_key,
                forensic_metadata=prediction_data.forensic_metadata,
                spectral_profile=prediction_data.spectral_profile,
                extended_forensics=prediction_data.extended_forensics,
            )
            db.add(prediction)
            db.flush()  # Get prediction ID

            # Create model results
            for model_data in model_results:
                model_result = ModelResult(
                    prediction_id=prediction.id,
                    model_key=model_data.model_key,
                    model_name=model_data.model_name,
                    model_version=model_data.model_version,
                    task=model_data.task,
                    prediction=model_data.prediction,
                    score=model_data.score,
                    real_probability=model_data.real_probability,
                    fake_probability=model_data.fake_probability,
                    label_semantics=model_data.label_semantics,
                    score_type=model_data.score_type,
                    processing_time_ms=model_data.processing_time_ms,
                    available=model_data.available,
                    checkpoint_status=model_data.checkpoint_status,
                    applicable_task=model_data.applicable_task,
                    calibrated=model_data.calibrated,
                    calibration_method=model_data.calibration_method,
                    calibration_dataset=model_data.calibration_dataset,
                    calibration_status=model_data.calibration_status,
                    reason=model_data.reason,
                    diagnostics=model_data.diagnostics,
                )
                db.add(model_result)

            # Create task detections
            for task_data in task_detections:
                task_detection = TaskDetection(
                    prediction_id=prediction.id,
                    task=task_data.task,
                    label_semantics=task_data.label_semantics,
                    verdict=task_data.verdict,
                    available=task_data.available,
                    model_agreement=task_data.model_agreement,
                    warning=task_data.warning,
                    contributing_models=task_data.contributing_models,
                )
                db.add(task_detection)

            db.commit()
            db.refresh(prediction)
            logger.info(f"Created prediction record: {prediction.id}")
            return prediction

        except Exception as exc:
            db.rollback()
            logger.error(f"Failed to create prediction: {exc}")
            raise

    @staticmethod
    def get_prediction_by_id(db: Session, prediction_id: str) -> Optional[PredictionRecord]:
        """Get prediction by ID with all related data."""
        return (
            db.query(PredictionRecord)
            .filter(PredictionRecord.id == prediction_id)
            .first()
        )

    @staticmethod
    def get_prediction_by_hash(db: Session, sha256_hash: str) -> Optional[PredictionRecord]:
        """Get prediction by image hash."""
        return (
            db.query(PredictionRecord)
            .filter(PredictionRecord.sha256_hash == sha256_hash)
            .first()
        )

    @staticmethod
    def get_recent_predictions(
        db: Session,
        limit: int = 50,
        offset: int = 0,
        verdict_state: Optional[str] = None,
        task: Optional[str] = None,
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        face_detected: Optional[bool] = None,
    ) -> list[PredictionRecord]:
        """Get recent predictions with optional filters."""
        query = db.query(PredictionRecord)

        # Apply filters
        if verdict_state:
            query = query.filter(PredictionRecord.verdict_state == verdict_state)

        if start_date:
            query = query.filter(PredictionRecord.created_at >= start_date)

        if end_date:
            query = query.filter(PredictionRecord.created_at <= end_date)

        if face_detected is not None:
            query = query.filter(PredictionRecord.face_detected == face_detected)

        # Order and paginate
        query = query.order_by(desc(PredictionRecord.created_at))
        query = query.limit(limit).offset(offset)

        return query.all()

    @staticmethod
    def get_verdict_distribution(
        db: Session, days: int = 7
    ) -> dict[str, int]:
        """Get verdict distribution for the last N days."""
        since = datetime.utcnow() - timedelta(days=days)

        results = (
            db.query(
                PredictionRecord.verdict_state,
                func.count(PredictionRecord.id).label("count"),
            )
            .filter(PredictionRecord.created_at >= since)
            .group_by(PredictionRecord.verdict_state)
            .all()
        )

        return {verdict: count for verdict, count in results}

    @staticmethod
    def get_model_performance(
        db: Session, days: int = 7
    ) -> dict[str, dict[str, Any]]:
        """Get aggregated model performance metrics."""
        since = datetime.utcnow() - timedelta(days=days)

        results = (
            db.query(
                ModelResult.model_key,
                ModelResult.task,
                func.count(ModelResult.id).label("total"),
                func.avg(ModelResult.processing_time_ms).label("avg_time"),
                func.sum(
                    func.cast(ModelResult.prediction == "likely_real", Integer)
                ).label("real_count"),
                func.sum(
                    func.cast(ModelResult.prediction == "likely_manipulated", Integer)
                ).label("fake_count"),
                func.sum(
                    func.cast(ModelResult.prediction == "inconclusive", Integer)
                ).label("inconclusive_count"),
            )
            .join(PredictionRecord, ModelResult.prediction_id == PredictionRecord.id)
            .filter(PredictionRecord.created_at >= since)
            .group_by(ModelResult.model_key, ModelResult.task)
            .all()
        )

        performance = {}
        for row in results:
            key = f"{row.model_key}_{row.task}" if row.task else row.model_key
            performance[key] = {
                "model_key": row.model_key,
                "task": row.task,
                "total_predictions": row.total,
                "avg_processing_time_ms": round(row.avg_time, 2) if row.avg_time else None,
                "real_count": row.real_count or 0,
                "fake_count": row.fake_count or 0,
                "inconclusive_count": row.inconclusive_count or 0,
            }

        return performance

    @staticmethod
    def get_total_predictions(db: Session) -> int:
        """Get total number of predictions."""
        return db.query(func.count(PredictionRecord.id)).scalar() or 0

    @staticmethod
    def get_predictions_last_hours(db: Session, hours: int) -> int:
        """Get number of predictions in the last N hours."""
        since = datetime.utcnow() - timedelta(hours=hours)
        return (
            db.query(func.count(PredictionRecord.id))
            .filter(PredictionRecord.created_at >= since)
            .scalar()
            or 0
        )


class AuditRepository:
    """Repository for audit log operations."""

    @staticmethod
    def log_event(
        db: Session,
        event_type: str,
        event_action: str,
        resource_type: Optional[str] = None,
        resource_id: Optional[str] = None,
        client_ip: Optional[str] = None,
        user_agent: Optional[str] = None,
        details: Optional[dict[str, Any]] = None,
        success: bool = True,
        error_message: Optional[str] = None,
    ) -> AuditLog:
        """Create an audit log entry."""
        try:
            audit_log = AuditLog(
                event_type=event_type,
                event_action=event_action,
                resource_type=resource_type,
                resource_id=resource_id,
                client_ip=client_ip,
                user_agent=user_agent,
                details=details,
                success=success,
                error_message=error_message,
            )
            db.add(audit_log)
            db.commit()
            return audit_log
        except Exception as exc:
            db.rollback()
            logger.error(f"Failed to create audit log: {exc}")
            raise
