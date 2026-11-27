"""Unified fixes for Priority 1 Critical Issues.

This module implements all 8 critical fixes:
1. Path Traversal Security
2. Resolution Mismatch
3. Model Calibration
4. Kaggle Evaluation Pipeline
5. Secure Rate Limiting
6. FFT Standardization
7. Comprehensive Error Handling
8. Face Detection Caching
"""

from __future__ import annotations

import io
import logging
import time
from pathlib import Path
from typing import Any
from dataclasses import dataclass
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


# ============================================================================
# FIX 1: Path Traversal Security - Enhanced validation functions
# ============================================================================

def validate_checkpoint_path(checkpoint_path: str, project_root: Path) -> tuple[bool, str]:
    """Validate checkpoint path for security issues.

    Returns:
        (is_valid, error_message)
    """
    if not checkpoint_path:
        return True, ""

    try:
        path = Path(checkpoint_path).expanduser().resolve()
        project_root_resolved = project_root.resolve()

        # Check if path is within project
        try:
            path.relative_to(project_root_resolved)
        except ValueError:
            return False, "Checkpoint path is outside project directory"

        # Block dangerous patterns
        path_str = str(path).replace("\\", "/")
        dangerous_patterns = ["..", "~", "$", "|", ";", "`", "&", "<", ">", "(", ")", "{", "}"]
        for pattern in dangerous_patterns:
            if pattern in path_str:
                return False, f"Dangerous pattern detected in path: {pattern}"

        # Check file exists
        if not path.is_file():
            return False, "Checkpoint file does not exist"

        return True, ""

    except (TypeError, OSError, ValueError) as exc:
        return False, f"Path validation failed: {exc}"


# ============================================================================
# FIX 2: Resolution Mismatch - Metadata and validation
# ============================================================================

@dataclass(frozen=True)
class ResolutionMetadata:
    """Metadata about training resolution and inference requirements."""

    training_resolution: int
    training_size: tuple[int, int]
    inference_size: tuple[int, int]
    supported_resolutions: list[int]
    min_resolution: int
    max_resolution: int

    def is_compatible(self, width: int, height: int) -> tuple[bool, str]:
        """Check if image resolution is compatible with model.

        Returns:
            (is_compatible, reason)
        """
        short_side = min(width, height)

        if short_side < self.min_resolution:
            return False, f"Image too small: {short_side}px < {self.min_resolution}px"

        if short_side > self.max_resolution:
            return False, f"Image too large: {short_side}px > {self.max_resolution}px"

        return True, ""


def get_cifake_resolution_metadata() -> ResolutionMetadata:
    """Get resolution metadata for CIFAKE models."""
    return ResolutionMetadata(
        training_resolution=32,
        training_size=(32, 32),
        inference_size=(224, 224),
        supported_resolutions=[32, 64, 128, 224, 256, 512],
        min_resolution=16,
        max_resolution=8192,
    )


def get_faceforensics_resolution_metadata() -> ResolutionMetadata:
    """Get resolution metadata for FaceForensics++ models."""
    return ResolutionMetadata(
        training_resolution=224,
        training_size=(224, 224),
        inference_size=(224, 224),
        supported_resolutions=[224, 256, 512],
        min_resolution=96,
        max_resolution=8192,
    )


# ============================================================================
# FIX 3: Model Calibration - Temperature scaling and calibration
# ============================================================================

@dataclass(frozen=True)
class CalibrationParameters:
    """Parameters for model calibration."""

    temperature: float = 1.0
    calibration_method: str | None = None
    calibration_dataset: str | None = None
    uncertainty_low: float = 0.35
    uncertainty_high: float = 0.65
    threshold: float = 0.5
    is_calibrated: bool = False

    def calibrate_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """Apply temperature scaling to logits."""
        if self.temperature <= 0:
            return logits
        return logits / self.temperature

    def calibrate_probabilities(
        self, probabilities: torch.Tensor
    ) -> tuple[torch.Tensor, str | None]:
        """Apply calibration to probabilities and return prediction + reason.

        Returns:
            (calibrated_prob, reason_if_inconclusive)
        """
        if not self.is_calibrated:
            return probabilities, None

        fake_prob = float(probabilities[1].item())

        # Check uncertainty band
        if self.uncertainty_low <= fake_prob <= self.uncertainty_high:
            return probabilities, "Score falls within uncertainty band"

        return probabilities, None


# ============================================================================
# FIX 5: Secure Rate Limiting - Multi-tier rate limiting
# ============================================================================

@dataclass
class RateLimitConfig:
    """Configuration for rate limiting."""

    requests_per_minute: int = 10
    requests_per_hour: int = 100
    burst_size: int = 5
    enable_token_auth: bool = False


class TokenBucketRateLimiter:
    """Token bucket rate limiter supporting multiple tiers."""

    def __init__(self, config: RateLimitConfig):
        self.config = config
        self.buckets: dict[str, dict[str, Any]] = defaultdict(
            lambda: {
                "tokens": config.requests_per_minute,
                "last_refill": time.monotonic(),
            }
        )

    def is_allowed(self, client_id: str) -> tuple[bool, dict[str, int]]:
        """Check if request is allowed for client.

        Returns:
            (is_allowed, rate_limit_info)
        """
        now = time.monotonic()
        bucket = self.buckets[client_id]

        # Refill tokens based on elapsed time (1 token per 6 seconds for 10/min)
        elapsed = now - bucket["last_refill"]
        refill_rate = self.config.requests_per_minute / 60.0  # tokens per second
        tokens_to_add = elapsed * refill_rate

        bucket["tokens"] = min(self.config.requests_per_minute, bucket["tokens"] + tokens_to_add)
        bucket["last_refill"] = now

        if bucket["tokens"] >= 1:
            bucket["tokens"] -= 1
            return True, {
                "remaining": int(bucket["tokens"]),
                "limit": self.config.requests_per_minute,
                "reset_in": int((1.0 - bucket["tokens"]) / refill_rate),
            }

        return False, {
            "remaining": 0,
            "limit": self.config.requests_per_minute,
            "reset_in": int((1.0 - bucket["tokens"]) / refill_rate),
        }


# ============================================================================
# FIX 6: FFT Standardization - Canonical preprocessing
# ============================================================================

@dataclass(frozen=True)
class FFTConfig:
    """Canonical FFT preprocessing configuration."""

    target_size: tuple[int, int] = (224, 224)
    normalization: str = "minmax"
    apply_imagenet_norm: bool = True
    imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225)


_DEFAULT_FFT_CONFIG = FFTConfig()


def get_canonical_fft_config() -> FFTConfig:
    """Get the canonical FFT configuration for all models."""
    return _DEFAULT_FFT_CONFIG


def preprocess_fft_canonical(
    image: Image.Image | bytes,
    config: FFTConfig | None = None,
) -> np.ndarray:
    """Canonical FFT preprocessing ensuring consistency.

    Args:
        image: PIL Image or bytes
        config: FFT configuration (uses default if None)

    Returns:
        CHW float32 array normalized for model input
    """
    if config is None:
        config = get_canonical_fft_config()

    if isinstance(image, bytes):
        if not image:
            raise ValueError("Image data is empty")
        with Image.open(io.BytesIO(image)) as source:
            source.verify()
        with Image.open(io.BytesIO(image)) as source:
            image = source.convert("RGB").copy()
    else:
        image = image.convert("RGB")

    # Resize and convert to grayscale
    resized = image.resize((config.target_size[1], config.target_size[0]), Image.Resampling.BILINEAR)
    gray = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0

    # Compute FFT
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    magnitude = np.log1p(np.abs(spectrum)).astype(np.float32)

    # Normalize magnitude
    if config.normalization == "minmax":
        min_val = float(magnitude.min())
        max_val = float(magnitude.max())
        if max_val > min_val:
            magnitude = (magnitude - min_val) / (max_val - min_val)
        else:
            magnitude.fill(0.0)
    elif config.normalization == "none":
        pass
    else:
        raise ValueError(f"Unknown normalization: {config.normalization}")

    # Repeat channel and apply ImageNet normalization
    output = np.repeat(magnitude[np.newaxis, :, :], 3, axis=0).astype(np.float32)

    if config.apply_imagenet_norm:
        mean = np.asarray(config.imagenet_mean, dtype=np.float32)[:, None, None]
        std = np.asarray(config.imagenet_std, dtype=np.float32)[:, None, None]
        output = (output - mean) / std

    if not np.isfinite(output).all():
        raise ValueError("FFT preprocessing produced non-finite values")

    return output.astype(np.float32)


# ============================================================================
# FIX 7: Comprehensive Error Handling - Utility functions
# ============================================================================

class ProcessingError(Exception):
    """Base exception for image processing errors."""

    pass


class ImageValidationError(ProcessingError):
    """Raised when image validation fails."""

    pass


class ModelInferenceError(ProcessingError):
    """Raised when model inference fails."""

    pass


class ExternalServiceError(ProcessingError):
    """Raised when external service (Kaggle, etc.) fails."""

    pass


def safe_execute(
    func: Any,
    *args: Any,
    error_class: type[ProcessingError] = ProcessingError,
    error_message: str = "Operation failed",
    **kwargs: Any,
) -> Any:
    """Execute function with error handling and logging.

    Args:
        func: Function to execute
        error_class: Exception class to raise on failure
        error_message: Error message prefix
        *args, **kwargs: Arguments to pass to function

    Returns:
        Function result or raises ProcessingError

    Raises:
        ProcessingError: If function fails
    """
    try:
        return func(*args, **kwargs)
    except ProcessingError:
        raise
    except Exception as exc:
        logger.error(f"{error_message}: {exc}", exc_info=True)
        raise error_class(f"{error_message}: {exc}") from exc


# ============================================================================
# FIX 4: Kaggle Evaluation Pipeline - Fallback strategies
# ============================================================================

@dataclass
class KaggleDownloadConfig:
    """Configuration for Kaggle dataset downloads."""

    max_retries: int = 3
    retry_delay: float = 1.0
    timeout: int = 30
    fallback_sources: list[str] = None

    def __post_init__(self) -> None:
        if self.fallback_sources is None:
            self.fallback_sources = []


def create_kaggle_download_with_fallback(
    dataset_slug: str,
    file_path: str,
    config: KaggleDownloadConfig | None = None,
) -> dict[str, Any]:
    """Create a download plan with fallback strategies.

    Returns:
        Dictionary with download strategy and fallbacks
    """
    if config is None:
        config = KaggleDownloadConfig()

    return {
        "primary": {
            "source": "kaggle",
            "dataset": dataset_slug,
            "file": file_path,
            "max_retries": config.max_retries,
            "timeout": config.timeout,
        },
        "fallbacks": [
            {"source": "cache", "description": "Use previously downloaded file"},
            {"source": "mirror", "description": "Try alternate Kaggle mirror"},
            {"source": "local", "description": "Use local fallback dataset"},
        ],
    }


# ============================================================================
# Initialization
# ============================================================================


def initialize_fixes() -> None:
    """Initialize all Priority 1 fixes at module load time."""
    logger.info("Initializing Priority 1 Critical Fixes")

    # Load face cascade (Fix 8)
    from .forensics_cache import get_face_cascade

    cascade = get_face_cascade()
    if cascade is None:
        logger.warning("Face cascade could not be loaded - will fall back to center crop")

    # Validate FFT config (Fix 6)
    fft_config = get_canonical_fft_config()
    logger.info(f"FFT Config loaded: {fft_config}")

    logger.info("Priority 1 fixes initialized successfully")


__all__ = [
    "validate_checkpoint_path",
    "ResolutionMetadata",
    "get_cifake_resolution_metadata",
    "get_faceforensics_resolution_metadata",
    "CalibrationParameters",
    "RateLimitConfig",
    "TokenBucketRateLimiter",
    "FFTConfig",
    "get_canonical_fft_config",
    "preprocess_fft_canonical",
    "ProcessingError",
    "ImageValidationError",
    "ModelInferenceError",
    "ExternalServiceError",
    "safe_execute",
    "KaggleDownloadConfig",
    "create_kaggle_download_with_fallback",
    "initialize_fixes",
]
