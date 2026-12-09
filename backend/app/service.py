"""Integration utilities for database, cache, and storage operations."""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from botocore.exceptions import BotoCoreError, ClientError
from sqlalchemy.orm import Session

from .database_schemas import (
    PredictionRecordCreate,
    ModelResultCreate,
    TaskDetectionCreate,
)
from .redis_cache import redis_cache
from .repository import PredictionRepository
from .settings import settings
from .storage import artifact_key, build_store, image_key

logger = logging.getLogger(__name__)


class PredictionService:
    """High-level service for prediction lifecycle management."""

    @staticmethod
    async def save_prediction(
        db: Session,
        analysis_response: dict[str, Any],
        image_bytes: bytes,
        client_ip: Optional[str] = None,
        user_agent: Optional[str] = None,
        request_id: Optional[str] = None,
        content_type: str = "application/octet-stream",
    ) -> dict[str, Any]:
        """
        Save complete prediction with image, visualizations, and analytics.

        Args:
            db: Database session
            analysis_response: Complete analysis response from API
            image_bytes: Raw image bytes
            client_ip: Client IP address
            user_agent: Client user agent
            request_id: Unique request ID

        Returns:
            Dictionary with saved prediction ID and storage info
        """
        try:
            # Extract metadata
            metadata = analysis_response.get("metadata", {})
            sha256_hash = metadata.get("sha256")
            filename = metadata.get("filename", "unknown")

            if not sha256_hash:
                raise ValueError("Missing SHA256 hash in metadata")

            store = build_store(settings)
            image_object_key = image_key("legacy", sha256_hash, filename)
            try:
                image_s3_key = await store.put(
                    image_object_key, image_bytes, content_type
                )
            except (OSError, BotoCoreError, ClientError) as exc:
                logger.warning(
                    "Image object upload failed (%s); continuing without storage",
                    type(exc).__name__,
                )
                image_s3_key = None

            # Upload visualizations
            visualizations = analysis_response.get("visualizations", {})
            visualization_key = artifact_key(
                sha256_hash, "visualizations", "json"
            )
            try:
                viz_s3_key = await store.put(
                    visualization_key,
                    json.dumps(visualizations).encode("utf-8"),
                    "application/json",
                )
            except (OSError, BotoCoreError, ClientError) as exc:
                logger.warning(
                    "Visualization object upload failed (%s)",
                    type(exc).__name__,
                )
                viz_s3_key = None

            # Prepare prediction record
            prediction_data = PredictionRecordCreate(
                filename=filename,
                sha256_hash=sha256_hash,
                file_size_kb=metadata.get("filesize_kb", 0),
                width=metadata.get("dimensions", "0x0").split("x")[0].strip() if "x" in metadata.get("dimensions", "") else 0,
                height=metadata.get("dimensions", "0x0").split("x")[1].strip() if "x" in metadata.get("dimensions", "") else 0,
                face_detected=metadata.get("face_detected", False),
                face_bounding_box=metadata.get("bounding_box"),
                verdict_state=analysis_response.get("verdict_state", "DIAGNOSTIC ONLY"),
                inference_available=analysis_response.get("inference_available", False),
                total_processing_time_ms=analysis_response.get("processing_time_ms"),
                status=analysis_response.get("status", "diagnostic_complete"),
                client_ip=client_ip,
                user_agent=user_agent,
                request_id=request_id,
                s3_image_key=image_s3_key,
                s3_visualizations_key=viz_s3_key,
                forensic_metadata=metadata,
                spectral_profile=analysis_response.get("spectral_profile"),
                extended_forensics=analysis_response.get("extended"),
            )

            # Prepare model results
            model_results = []
            for model in analysis_response.get("models", []):
                model_results.append(
                    ModelResultCreate(
                        model_key=model.get("key"),
                        model_name=model.get("name"),
                        model_version=model.get("model_version"),
                        task=model.get("task"),
                        prediction=model.get("prediction"),
                        score=model.get("score"),
                        real_probability=model.get("real_probability"),
                        fake_probability=model.get("fake_probability"),
                        label_semantics=model.get("label_semantics"),
                        score_type=model.get("score_type"),
                        processing_time_ms=model.get("processing_time_ms"),
                        available=model.get("available", False),
                        checkpoint_status=model.get("checkpoint_status"),
                        applicable_task=model.get("applicable_task", True),
                        calibrated=model.get("calibrated", False),
                        calibration_method=model.get("calibration_method"),
                        calibration_dataset=model.get("calibration_dataset"),
                        calibration_status=model.get("calibration_status", "uncalibrated"),
                        reason=model.get("reason"),
                        diagnostics=model.get("diagnostics"),
                    )
                )

            # Prepare task detections
            task_detections = []
            for detection in analysis_response.get("detections", []):
                contributing_models = [m.get("key") for m in detection.get("models", [])]
                task_detections.append(
                    TaskDetectionCreate(
                        task=detection.get("task"),
                        label_semantics=detection.get("label_semantics"),
                        verdict=detection.get("verdict"),
                        available=detection.get("available", False),
                        model_agreement=detection.get("model_agreement"),
                        warning=detection.get("warning"),
                        contributing_models=contributing_models,
                    )
                )

            # Save to database
            prediction = PredictionRepository.create_prediction(
                db, prediction_data, model_results, task_detections
            )

            # Cache in Redis
            cache_data = {
                "id": str(prediction.id),
                "sha256_hash": sha256_hash,
                "verdict_state": prediction.verdict_state,
                "created_at": prediction.created_at.isoformat(),
                "models": [m.model_dump() for m in model_results],
            }
            redis_cache.cache_prediction(sha256_hash, cache_data)

            logger.info(f"Saved prediction: {prediction.id}")

            return {
                "prediction_id": str(prediction.id),
                "sha256_hash": sha256_hash,
                "image_key": image_s3_key,
                "visualizations_key": viz_s3_key,
                "cached": True,
                "status": "saved",
            }

        except Exception as exc:
            logger.error(f"Failed to save prediction: {exc}")
            raise

    @staticmethod
    def get_cached_or_db_prediction(db: Session, sha256_hash: str) -> Optional[dict[str, Any]]:
        """
        Get prediction from cache first, then database.

        Args:
            db: Database session
            sha256_hash: SHA256 hash of the image

        Returns:
            Prediction data or None if not found
        """
        # Try Redis cache first
        cached = redis_cache.get_prediction_by_hash(sha256_hash)
        if cached:
            logger.debug(f"Retrieved prediction from cache: {sha256_hash[:16]}...")
            return cached

        # Fallback to database
        prediction = PredictionRepository.get_prediction_by_hash(db, sha256_hash)
        if prediction:
            logger.debug(f"Retrieved prediction from database: {sha256_hash[:16]}...")
            return {
                "id": str(prediction.id),
                "sha256_hash": prediction.sha256_hash,
                "verdict_state": prediction.verdict_state,
                "created_at": prediction.created_at.isoformat(),
                "face_detected": prediction.face_detected,
            }

        return None

    @staticmethod
    def check_duplicate_analysis(db: Session, sha256_hash: str) -> Optional[dict[str, Any]]:
        """
        Check if image has been analyzed before.

        Args:
            db: Database session
            sha256_hash: SHA256 hash of the image

        Returns:
            Previous analysis result or None
        """
        result = PredictionService.get_cached_or_db_prediction(db, sha256_hash)
        if result:
            logger.info(f"Duplicate image detected: {sha256_hash[:16]}...")
        return result
