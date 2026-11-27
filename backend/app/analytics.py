"""Analytics service for generating insights from prediction data."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Optional

from sqlalchemy.orm import Session

from .repository import PredictionRepository

logger = logging.getLogger(__name__)


class AnalyticsService:
    """Service for generating analytics and metrics from prediction data."""

    @staticmethod
    def get_dashboard_stats(db: Session, days: int = 7) -> dict[str, Any]:
        """
        Get comprehensive dashboard statistics.

        Args:
            db: Database session
            days: Number of days to include in analysis

        Returns:
            Dictionary with dashboard statistics
        """
        total_predictions = PredictionRepository.get_total_predictions(db)
        predictions_24h = PredictionRepository.get_predictions_last_hours(db, 24)
        predictions_7d = PredictionRepository.get_predictions_last_hours(db, 24 * 7)

        verdict_dist = PredictionRepository.get_verdict_distribution(db, days=days)
        model_perf = PredictionRepository.get_model_performance(db, days=days)

        return {
            "total_predictions": total_predictions,
            "predictions_last_24h": predictions_24h,
            "predictions_last_7d": predictions_7d,
            "verdict_distribution": verdict_dist,
            "model_performance": model_perf,
            "generated_at": datetime.utcnow().isoformat(),
        }

    @staticmethod
    def get_model_comparison(db: Session, task: Optional[str] = None) -> dict[str, Any]:
        """
        Compare performance across models.

        Args:
            db: Database session
            task: Optional task filter (cifake, faceforensicspp, etc.)

        Returns:
            Dictionary with model comparison metrics
        """
        model_perf = PredictionRepository.get_model_performance(db, days=30)

        comparison = {}
        for key, metrics in model_perf.items():
            if task and metrics.get("task") != task:
                continue
            comparison[key] = {
                "total_predictions": metrics["total_predictions"],
                "avg_processing_time_ms": metrics["avg_processing_time_ms"],
                "real_count": metrics["real_count"],
                "fake_count": metrics["fake_count"],
                "inconclusive_count": metrics["inconclusive_count"],
                "accuracy_estimate": (
                    (metrics["real_count"] + metrics["fake_count"]) /
                    metrics["total_predictions"]
                    if metrics["total_predictions"] > 0
                    else 0
                ),
            }

        return comparison

    @staticmethod
    def get_verdict_trends(
        db: Session, interval_hours: int = 24
    ) -> dict[str, list[dict[str, Any]]]:
        """
        Get verdict trends over time.

        Args:
            db: Database session
            interval_hours: Hours to look back

        Returns:
            Dictionary with verdict trends
        """
        since = datetime.utcnow() - timedelta(hours=interval_hours)

        from .database import PredictionRecord
        from sqlalchemy import func

        results = (
            db.query(
                func.date_trunc("hour", PredictionRecord.created_at).label("hour"),
                PredictionRecord.verdict_state,
                func.count(PredictionRecord.id).label("count"),
            )
            .filter(PredictionRecord.created_at >= since)
            .group_by("hour", PredictionRecord.verdict_state)
            .order_by("hour")
            .all()
        )

        trends = {}
        for hour, verdict, count in results:
            hour_key = hour.isoformat() if hour else "unknown"
            if hour_key not in trends:
                trends[hour_key] = {}
            trends[hour_key][verdict] = count

        return {"trends": trends, "interval_hours": interval_hours}

    @staticmethod
    def export_predictions_csv(
        db: Session, days: int = 7, output_path: Optional[str] = None
    ) -> str:
        """
        Export predictions to CSV format.

        Args:
            db: Database session
            days: Number of days to export
            output_path: Optional path to save CSV

        Returns:
            CSV data as string or file path
        """
        import csv
        import io

        since = datetime.utcnow() - timedelta(days=days)

        from .database import PredictionRecord

        predictions = (
            db.query(PredictionRecord)
            .filter(PredictionRecord.created_at >= since)
            .all()
        )

        output = io.StringIO()
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "id",
                "created_at",
                "filename",
                "sha256_hash",
                "file_size_kb",
                "width",
                "height",
                "face_detected",
                "verdict_state",
                "inference_available",
                "total_processing_time_ms",
            ],
        )

        writer.writeheader()
        for pred in predictions:
            writer.writerow({
                "id": pred.id,
                "created_at": pred.created_at.isoformat(),
                "filename": pred.filename,
                "sha256_hash": pred.sha256_hash,
                "file_size_kb": pred.file_size_kb,
                "width": pred.width,
                "height": pred.height,
                "face_detected": pred.face_detected,
                "verdict_state": pred.verdict_state,
                "inference_available": pred.inference_available,
                "total_processing_time_ms": pred.total_processing_time_ms,
            })

        csv_data = output.getvalue()

        if output_path:
            with open(output_path, "w") as f:
                f.write(csv_data)
            logger.info(f"Exported predictions to {output_path}")
            return output_path

        return csv_data
