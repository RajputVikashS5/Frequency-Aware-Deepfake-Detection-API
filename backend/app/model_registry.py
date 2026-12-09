"""Runtime registry for the independent RGB, FFT, and fusion checkpoints."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from .frequency import preprocess_fft
from .input_contract import InputContract
from .model_inference import InferenceResult, _is_path_within_project
from .preprocessing import preprocess_rgb

try:
    from backend.training.fft_baseline import build_fft_model
    from backend.training.fusion_baseline import RGBFFTFusionModel
    from backend.training.checkpoint_io import load_checkpoint, checkpoint_metadata
except ModuleNotFoundError:
    from training.fft_baseline import build_fft_model
    from training.fusion_baseline import RGBFFTFusionModel
    from training.checkpoint_io import load_checkpoint, checkpoint_metadata


SUPPORTED_TASKS = ("ai_generated_vs_real", "face_manipulation")
TASK_LABEL_MAPS = {
    "ai_generated_vs_real": {"real": 0, "fake": 1},
    "face_manipulation": {"real": 0, "fake": 1},
}


@dataclass(frozen=True)
class ModelAvailability:
    key: str
    name: str
    available: bool
    message: str
    task: str | None = None
    checkpoint_version: str | None = None


class _CheckpointInference:
    """Shared safe checkpoint loading and metadata handling."""

    architecture = "ResNet-18"

    def __init__(self, key: str, name: str, checkpoint_path: str, model_version: str = "") -> None:
        candidate = Path(checkpoint_path).expanduser() if checkpoint_path else None
        self.key = key
        self.name = name
        self._checkpoint_was_relative = bool(candidate and not candidate.is_absolute())
        self.checkpoint_path = (
            candidate if candidate and candidate.is_absolute()
            else Path(__file__).resolve().parents[2] / candidate if candidate
            else None
        )
        self.model_version = model_version
        self._model: torch.nn.Module | None = None
        self._error: str | None = None
        self._error_at = 0.0
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.task = ""
        self.label_semantics = ""
        self.score_type = ""
        self.calibrated = False
        self.calibration_method: str | None = None
        self.calibration_dataset: str | None = None
        self.threshold = 0.5
        self.temperature = 1.0
        self.uncertainty_band = (0.35, 0.65)
        self.input_contract: InputContract | None = None

    @property
    def available(self) -> bool:
        self._load_if_configured()
        return self._model is not None

    @property
    def status_message(self) -> str:
        self._load_if_configured()
        if self._model is not None:
            return "Loaded; scores are uncalibrated model probabilities."
        return self._error or "No checkpoint is configured."

    def _load_model(self, state: dict[str, Any]) -> torch.nn.Module:
        raise NotImplementedError

    def _load_if_configured(self) -> None:
        if self._model is not None or self.checkpoint_path is None:
            return
        if self._error is not None and time.monotonic() - self._error_at < 10:
            return
        try:
            if not self.checkpoint_path.is_file():
                raise FileNotFoundError("checkpoint file is missing")
            if self._checkpoint_was_relative and not _is_path_within_project(
                self.checkpoint_path, Path(__file__).resolve().parents[2]
            ):
                raise ValueError("checkpoint path is outside project directory")
            payload = load_checkpoint(self.checkpoint_path)
            if not isinstance(payload, dict) or not isinstance(payload.get("model_state"), dict):
                raise ValueError("checkpoint has no model_state")
            config = checkpoint_metadata(payload)
            self.input_contract = InputContract.from_meta(config)
            self.task = str(config.get("task", ""))
            if not self.task:
                raise ValueError("checkpoint is missing task metadata")
            self.label_semantics = str(config.get("label_semantics", "real/fake"))
            self.score_type = str(config.get("score_type", "uncalibrated model probability"))
            self.calibrated = bool(config.get("calibrated", False))
            self.calibration_method = (
                str(config["calibration_method"])
                if config.get("calibration_method")
                else None
            )
            self.calibration_dataset = (
                str(config["calibration_dataset"])
                if config.get("calibration_dataset")
                else None
            )
            self.threshold = float(config.get("threshold", 0.5))
            self.temperature = max(float(config.get("temperature", 1.0)), 1e-6)
            band = config.get("uncertainty_band", [0.35, 0.65])
            if isinstance(band, (list, tuple)) and len(band) == 2:
                self.uncertainty_band = (float(band[0]), float(band[1]))
            self._model = self._load_model(payload["model_state"]).to(self.device)
            self._model.eval()
            if not self.model_version:
                self.model_version = f"{self.key}:{self.checkpoint_path.stem}"
            self._error = None
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, EOFError) as exc:
            self._error = str(exc)
            self._error_at = time.monotonic()

    def _positive_label(self) -> str:
        """Positive-class verdict label, consistent with RGB inference.

        The FFT and fusion adapters must emit the same task-specific labels as
        ``RGBBaselineInference`` so the task-level verdict aggregation can count
        them: ``likely_ai_generated`` for the AI-generated task and
        ``likely_manipulated`` for the face-manipulation task.
        """
        if self.task in {"cifake", "ai_generated_vs_real"}:
            return "likely_ai_generated"
        return "likely_manipulated"

    def _result(self, logits: torch.Tensor, started: float, image_bytes: bytes) -> InferenceResult:
        probabilities = torch.softmax(logits / self.temperature, dim=1)[0]
        real_probability = float(probabilities[0].item())
        fake_probability = float(probabilities[1].item())
        prediction = self._positive_label() if fake_probability >= self.threshold else "likely_real"
        from PIL import Image
        import io

        with Image.open(io.BytesIO(image_bytes)) as source:
            width, height = source.size
        warning = self.input_contract.warning(width, height) if self.input_contract else None
        in_domain = warning is None if self.input_contract else None
        reason = warning
        if warning is not None:
            prediction = "inconclusive"
        low, high = self.uncertainty_band
        if warning is None and low <= fake_probability <= high:
            prediction = "inconclusive"
            reason = "The model score is inside its configured uncertainty band."
        return InferenceResult(
            prediction=prediction,
            score=fake_probability,
            real_probability=real_probability,
            fake_probability=fake_probability,
            model_version=self.model_version,
            task=self.task,
            label_semantics=self.label_semantics,
            score_type=self.score_type,
            processing_time_ms=round((time.perf_counter() - started) * 1000, 2),
            reason=reason,
            calibrated=self.calibrated,
            calibration_method=self.calibration_method,
            calibration_dataset=self.calibration_dataset,
            in_domain=in_domain,
            warning=warning,
        )

    def predict(self, image_bytes: bytes) -> InferenceResult:
        raise NotImplementedError


class FFTBaselineInference(_CheckpointInference):
    """Inference adapter for the independently trained FFT ResNet-18."""

    def _load_model(self, state: dict[str, Any]) -> torch.nn.Module:
        model, _ = build_fft_model(pretrained=False)
        model.load_state_dict(state, strict=True)
        return model

    def predict(self, image_bytes: bytes) -> InferenceResult:
        if not self.available or self._model is None:
            raise RuntimeError(self.status_message)
        started = time.perf_counter()
        tensor = torch.from_numpy(
            np.ascontiguousarray(
                preprocess_fft(image_bytes, contract=self.input_contract)
            )
        ).unsqueeze(0)
        with torch.inference_mode():
            return self._result(self._model(tensor.to(self.device)), started, image_bytes)


class FusionBaselineInference(_CheckpointInference):
    """Inference adapter for the trained two-branch RGB+FFT fusion model."""

    architecture = "Two-branch ResNet-18 fusion"

    def _load_model(self, state: dict[str, Any]) -> torch.nn.Module:
        model = RGBFFTFusionModel(pretrained=False)
        model.load_state_dict(state, strict=True)
        return model

    def predict(self, image_bytes: bytes) -> InferenceResult:
        if not self.available or self._model is None:
            raise RuntimeError(self.status_message)
        started = time.perf_counter()
        rgb = preprocess_rgb(image_bytes, contract=self.input_contract).unsqueeze(0)
        fft = torch.from_numpy(
            np.ascontiguousarray(preprocess_fft(image_bytes, contract=self.input_contract))
        ).unsqueeze(0)
        with torch.inference_mode():
            return self._result(self._model(rgb.to(self.device), fft.to(self.device)), started, image_bytes)


class ModelRegistry:
    """Loads each configured model independently and never fabricates results."""

    def __init__(
        self,
        models: dict[str, _CheckpointInference],
        *,
        expected_tasks: set[str] | None = None,
    ) -> None:
        self.models = models
        self.expected_tasks = expected_tasks

    def availability(self) -> list[ModelAvailability]:
        available_models = []
        for key, model in self.models.items():
            is_available = model.available
            message = model.status_message
            if is_available and self.expected_tasks and model.task not in self.expected_tasks:
                is_available = False
                message = (
                    f"Checkpoint task {model.task!r} is incompatible with "
                    f"this registry ({', '.join(sorted(self.expected_tasks))})."
                )
            available_models.append(
                ModelAvailability(
                    key=key,
                    name=getattr(model, "name", key.upper()),
                    available=is_available,
                    message=message,
                    task=model.task or None,
                    checkpoint_version=model.model_version or None,
                )
            )
        return available_models

    def predict_all(self, image_bytes: bytes) -> dict[str, InferenceResult]:
        results: dict[str, InferenceResult] = {}
        for key, model in self.models.items():
            if model.available and (
                not self.expected_tasks or model.task in self.expected_tasks
            ):
                results[key] = model.predict(image_bytes)
        return results


@dataclass(frozen=True)
class TaskModelBinding:
    task: str
    checkpoint_path: Path
    input_contract: InputContract
    label_map: dict[str, int]
    decision_threshold: float
    model: Any


class TaskModelRegistry:
    """Resolve one configured checkpoint per independent detection task."""

    def __init__(
        self,
        checkpoint_paths: Mapping[str, str | Path | None],
        *,
        default_checkpoint_path: str | Path | None,
        fallback_default_task: str = "face_manipulation",
    ) -> None:
        unsupported = set(checkpoint_paths) - set(SUPPORTED_TASKS)
        if unsupported:
            raise ValueError(f"Unsupported task mapping(s): {sorted(unsupported)}")
        if fallback_default_task not in SUPPORTED_TASKS:
            raise ValueError(
                f"Unsupported default task {fallback_default_task!r}"
            )
        self.checkpoint_paths = {
            task: self._resolve_path(path)
            for task, path in checkpoint_paths.items()
        }
        self.default_checkpoint_path = self._resolve_path(default_checkpoint_path)
        self.fallback_default_task = fallback_default_task
        self._bindings: dict[tuple[str, Path], TaskModelBinding] = {}

    @staticmethod
    def _resolve_path(path: str | Path | None) -> Path | None:
        if not path:
            return None
        candidate = Path(path).expanduser()
        return (
            candidate
            if candidate.is_absolute()
            else Path(__file__).resolve().parents[2] / candidate
        )

    def resolve_task(self, requested_task: str | None) -> str:
        if requested_task is not None:
            if requested_task not in SUPPORTED_TASKS:
                raise ValueError(
                    f"Unknown task {requested_task!r}; supported tasks: "
                    f"{', '.join(SUPPORTED_TASKS)}"
                )
            return requested_task
        path = self.default_checkpoint_path
        if path is not None and path.is_file():
            metadata = checkpoint_metadata(load_checkpoint(path))
            task = InputContract.from_meta(metadata).task
            if task not in SUPPORTED_TASKS:
                raise ValueError(
                    f"Default checkpoint {path} declares unsupported task {task!r}"
                )
            return task
        return self.fallback_default_task

    def validate_checkpoint_task(self, requested_task: str) -> bool:
        """Validate configured checkpoint metadata without constructing a model."""
        if requested_task not in SUPPORTED_TASKS:
            raise ValueError(
                f"Unknown task {requested_task!r}; supported tasks: "
                f"{', '.join(SUPPORTED_TASKS)}"
            )
        path = self.checkpoint_paths.get(requested_task)
        if path is None or not path.is_file():
            return False
        metadata = checkpoint_metadata(load_checkpoint(path))
        contract = InputContract.from_meta(metadata)
        if contract.task != requested_task:
            raise ValueError(
                f"Checkpoint task mismatch for {path}: requested "
                f"{requested_task!r}, metadata contains {contract.task!r}"
            )
        return True

    def get_binding(
        self,
        requested_task: str,
        *,
        checkpoint_path: str | Path | None = None,
    ) -> TaskModelBinding:
        if requested_task not in SUPPORTED_TASKS:
            raise ValueError(
                f"Unknown task {requested_task!r}; supported tasks: "
                f"{', '.join(SUPPORTED_TASKS)}"
            )
        path = self._resolve_path(checkpoint_path) or self.checkpoint_paths.get(
            requested_task
        )
        if path is None:
            raise FileNotFoundError(
                f"No checkpoint is configured for task {requested_task!r}"
            )
        cache_key = (requested_task, path)
        if cache_key in self._bindings:
            return self._bindings[cache_key]

        payload = load_checkpoint(path)
        metadata = checkpoint_metadata(payload)
        contract = InputContract.from_meta(metadata)
        if contract.task != requested_task:
            raise ValueError(
                f"Checkpoint task mismatch for {path}: requested "
                f"{requested_task!r}, metadata contains {contract.task!r}"
            )
        label_map = metadata.get("label_map", TASK_LABEL_MAPS[requested_task])
        if not isinstance(label_map, dict) or set(label_map.values()) != {0, 1}:
            raise ValueError(
                f"Checkpoint {path} has an invalid label_map for {requested_task!r}"
            )
        threshold = float(metadata.get("threshold", 0.5))
        if not 0 <= threshold <= 1:
            raise ValueError(f"Checkpoint {path} has an invalid decision threshold")

        from .model_inference import RGBBaselineInference

        model = RGBBaselineInference(str(path), expected_task=requested_task)
        if not model.available:
            raise RuntimeError(
                f"Unable to load checkpoint for task {requested_task!r}: "
                f"{model.status_message}"
            )
        binding = TaskModelBinding(
            task=requested_task,
            checkpoint_path=path,
            input_contract=contract,
            label_map=dict(label_map),
            decision_threshold=threshold,
            model=model,
        )
        self._bindings[cache_key] = binding
        return binding
