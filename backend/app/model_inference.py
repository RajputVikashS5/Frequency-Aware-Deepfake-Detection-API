"""Safe loading and single-image inference for a trained RGB baseline."""

from __future__ import annotations

import io
import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
import pathlib
import numpy

logger = logging.getLogger(__name__)

# Add safe globals for PyTorch loading with comprehensive numpy and torch types
try:
    torch.serialization.add_safe_globals(
        [
            pathlib.WindowsPath,
            pathlib.PosixPath,
            numpy.dtype,
            numpy.ndarray,
            torch.Tensor,
            torch.dtype,
            torch.device,
            # Common numpy types for checkpoint loading
            type(numpy.dtype(numpy.float32)),
            type(numpy.dtype(numpy.float64)),
        ]
    )
except (AttributeError, TypeError, ImportError):
    pass

# Ensure repository root and backend directory are on sys.path
_repo_root = str(Path(__file__).resolve().parents[2])
_backend_dir = str(Path(__file__).resolve().parents[1])
for _p in (_repo_root, _backend_dir):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from backend.app.preprocessing import preprocess_rgb
    from backend.app.input_contract import InputContract
    from backend.training.rgb_baseline import build_model
    from backend.training.checkpoint_io import load_checkpoint, checkpoint_metadata
except ModuleNotFoundError:
    try:
        from app.preprocessing import preprocess_rgb
        from app.input_contract import InputContract
        from training.rgb_baseline import build_model
        from training.checkpoint_io import load_checkpoint, checkpoint_metadata
    except (ImportError, ValueError):
        from .preprocessing import preprocess_rgb
        from .input_contract import InputContract
        from ..training.rgb_baseline import build_model
        from ..training.checkpoint_io import load_checkpoint, checkpoint_metadata


@dataclass(frozen=True)
class InferenceResult:
    prediction: str
    score: float
    real_probability: float
    fake_probability: float
    model_version: str
    task: str
    label_semantics: str
    score_type: str
    processing_time_ms: float
    reason: str | None = None
    calibrated: bool = False
    calibration_method: str | None = None
    calibration_dataset: str | None = None
    in_domain: bool | None = None
    warning: str | None = None


def _is_path_within_project(checkpoint_path: Path, project_root: Path) -> bool:
    """Verify checkpoint is within the project directory to prevent path traversal attacks."""
    try:
        resolved_path = checkpoint_path.resolve()
        resolved_root = project_root.resolve()
        # Get relative path - this fails if path is outside project root
        try:
            resolved_path.relative_to(resolved_root)
        except ValueError:
            return False

        # Additional security checks for path traversal patterns
        path_str = str(resolved_path).replace("\\", "/")

        # Block dangerous patterns that could indicate traversal
        dangerous_patterns = [
            "..",
            "~/",
            "~\\",
            "$env:",
            "|",
            ";",
            "`",
            "&",
            "<",
            ">",
            "(",
            ")",
            "{",
            "}",
            "[",
            "]",
            "@",
            "#",
            "%",
        ]

        # Check for any dangerous patterns in path
        for pattern in dangerous_patterns:
            if pattern in path_str:
                return False

        # Ensure path doesn't end with dangerous characters
        if path_str.rstrip("/") in ("", ".", ".."):
            return False

        return True
    except (ValueError, OSError, RuntimeError):
        return False


def _is_safe_path(path: Path) -> bool:
    """Validate that a path doesn't contain dangerous traversal patterns."""
    try:
        path_str = str(path).replace("\\", "/")
        # Block path traversal attempts
        path_parts = path_str.split("/")
        if any(part == ".." for part in path_parts):
            return False
        # Block empty path components that could indicate issues
        if any(not part for part in path_parts):
            return False
        # Block dangerous patterns
        dangerous_chars = ["|", ";", "`", "&", "<", ">", "(", ")", "{", "}", "[", "]", "@", "#", "%"]
        if any(c in path_str for c in dangerous_chars):
            return False
        return True
    except (TypeError, AttributeError):
        return False


def _get_project_root() -> Path:
    """Get the project root directory safely."""
    return Path(__file__).resolve().parents[2]


def _get_model_root() -> Path:
    """Get the models directory root for checkpoint storage."""
    project_root = _get_project_root()
    models_dir = project_root / "checkpoints"
    models_dir.mkdir(parents=True, exist_ok=True)
    return models_dir


class RGBBaselineInference:
    """Loads only an explicit, validated checkpoint; never fabricates a result."""

    def __init__(
        self,
        checkpoint_path: str,
        model_version: str = "",
        *,
        expected_task: str | None = None,
    ) -> None:
        if checkpoint_path:
            candidate = Path(checkpoint_path).expanduser()
            self._checkpoint_was_relative = not candidate.is_absolute()
            self.checkpoint_path = (
                candidate
                if candidate.is_absolute()
                else Path(__file__).resolve().parents[2] / candidate
            )
        else:
            self._checkpoint_was_relative = False
            self.checkpoint_path = None
        self.model_version = model_version
        self.expected_task = expected_task
        self._model: torch.nn.Module | None = None
        self._error: str | None = None
        self._error_at = 0.0
        self.task = ""
        self.label_semantics = ""
        self.score_type = ""
        self._error_retry_seconds = 10.0
        self.threshold = 0.5
        self.temperature = 1.0
        self.uncertainty_band = (0.35, 0.65)
        self.input_contract: InputContract | None = None
        self.calibrated = False
        self.calibration_method: str | None = None
        self.calibration_dataset: str | None = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def available(self) -> bool:
        self._load_if_configured()
        return self._model is not None

    @property
    def status_message(self) -> str:
        self._load_if_configured()
        if self._model is not None:
            return "A trained RGB baseline checkpoint is loaded. Scores are uncalibrated model probabilities."
        if not self.checkpoint_path:
            return "No trained RGB baseline checkpoint is configured."
        return "The configured model checkpoint could not be loaded." if self._error else "No trained RGB baseline checkpoint is available."

    def _load_if_configured(self) -> None:
        if self._model is not None or self.checkpoint_path is None:
            return
        if self._error is not None and time.monotonic() - self._error_at < self._error_retry_seconds:
            return
        self._error = None
        if not self.checkpoint_path.is_file():
            self._error = "checkpoint file is missing"
            self._error_at = time.monotonic()
            return
        # Relative configuration must stay inside the project; absolute paths are
        # supported for externally managed checkpoints and test fixtures.
        if self._checkpoint_was_relative and not _is_path_within_project(
            self.checkpoint_path, Path(__file__).resolve().parents[2]
        ):
            self._error = "checkpoint path is outside project directory"
            self._error_at = time.monotonic()
            return
        try:
            payload = load_checkpoint(self.checkpoint_path)
            state = payload.get("model_state") if isinstance(payload, dict) else None
            if not isinstance(state, dict):
                raise ValueError("checkpoint has no model_state")
            checkpoint_config = checkpoint_metadata(payload)
            self.input_contract = InputContract.from_meta(checkpoint_config)
            self.task = str(checkpoint_config.get("task", ""))
            self.label_semantics = str(
                checkpoint_config.get(
                    "label_semantics",
                    {
                        "faceforensicspp": "manipulated_vs_real",
                        "forgerynet": "manipulated_vs_real",
                        "cifake": "ai_generated_vs_real",
                    }.get(self.task, "real/fake"),
                )
            )
            self.score_type = str(
                checkpoint_config.get("score_type", "uncalibrated model probability")
            )
            self.threshold = float(checkpoint_config.get("threshold", 0.5))
            self.temperature = max(float(checkpoint_config.get("temperature", 1.0)), 1e-6)
            band = checkpoint_config.get("uncertainty_band", [0.35, 0.65])
            if isinstance(band, (list, tuple)) and len(band) == 2:
                self.uncertainty_band = (float(band[0]), float(band[1]))
            else:
                self.uncertainty_band = (0.35, 0.65)
            self.calibrated = bool(checkpoint_config.get("calibrated", False))
            self.calibration_method = str(checkpoint_config.get("calibration_method", "")) or None
            self.calibration_dataset = str(checkpoint_config.get("calibration_dataset", "")) or None
            if not self.task:
                raise ValueError("checkpoint is missing task metadata")
            if self.expected_task and self.task != self.expected_task:
                raise ValueError(
                    f"Checkpoint task mismatch: requested {self.expected_task!r}, "
                    f"metadata contains {self.task!r}"
                )
            model = build_model(pretrained=False)
            model.load_state_dict(state, strict=True)
            model.eval()
            model = model.to(self.device)
            self._model = model
            if not self.model_version:
                self.model_version = f"rgb-resnet18:{self.checkpoint_path.stem}"
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, EOFError) as exc:
            self._error = str(exc)
            self._error_at = time.monotonic()

    def reload(self) -> None:
        """Clear cached model/error state and retry loading on the next access."""
        self._model = None
        self._error = None
        self._error_at = 0.0

    def predict(self, image_bytes: bytes) -> InferenceResult:
        if not self.available or self._model is None:
            raise RuntimeError("No trained model is available for inference")

        start_time = time.perf_counter()

        try:
            with Image.open(io.BytesIO(image_bytes)) as source:
                width, height = source.size

            image = preprocess_rgb(
                image_bytes, contract=self.input_contract
            ).unsqueeze(0).to(self.device)

            with torch.inference_mode():
                logits = self._model(image) / self.temperature
                probabilities = torch.softmax(logits, dim=1)[0]
                real_probability = float(probabilities[0].item())
                fake_probability = float(probabilities[1].item())
                probability = fake_probability

            warning = (
                self.input_contract.warning(width, height)
                if self.input_contract is not None
                else None
            )
            in_domain = warning is None if self.input_contract is not None else None
            reason = warning
            # Task-specific prediction labels
            if self.task in {"cifake", "ai_generated_vs_real"}:
                prediction = "likely_ai_generated" if probability >= self.threshold else "likely_real"
            else:
                # faceforensicspp, forgerynet
                prediction = "likely_manipulated" if probability >= self.threshold else "likely_real"

            if warning is not None:
                prediction = "inconclusive"

            # Apply uncertainty band check
            low, high = self.uncertainty_band
            if warning is None and low <= probability <= high:
                prediction = "inconclusive"
                reason = "The calibrated model score is inside its configured uncertainty band."

            return InferenceResult(
                prediction=prediction,
                score=probability,
                real_probability=real_probability,
                fake_probability=fake_probability,
                model_version=self.model_version,
                task=self.task,
                label_semantics=self.label_semantics,
                score_type=self.score_type,
                processing_time_ms=float(round((time.perf_counter() - start_time) * 1000, 2)),
                reason=reason,
                calibrated=self.calibrated,
                calibration_method=self.calibration_method,
                calibration_dataset=self.calibration_dataset,
                in_domain=in_domain,
                warning=warning,
            )

        except Exception as exc:
            logger.exception("Inference failed")
            raise RuntimeError(f"Inference error: {exc}") from exc
