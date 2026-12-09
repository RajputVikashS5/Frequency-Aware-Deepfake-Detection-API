"""Optional optimizer and precision controls shared by baseline trainers."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import torch
from torch import nn
from torch.amp.grad_scaler import GradScaler


def resolve_training_device(require_cuda: bool = False, device_index: int = 0) -> torch.device:
    """Resolve the training device, refusing silent CPU fallback when CUDA is required.

    When ``require_cuda`` is true and CUDA is unavailable the call raises with a
    concrete, actionable message instead of silently switching to CPU.
    """
    if device_index < 0:
        raise ValueError("device_index must be non-negative")
    if require_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is required for this training run but is unavailable. "
                "Training will not fall back to CPU. Verify the NVIDIA driver, "
                "install a CUDA-enabled PyTorch build, and re-check with "
                "`python -c \"import torch; print(torch.cuda.is_available())\"`."
            )
        if device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"cuda:{device_index} requested but only {torch.cuda.device_count()} "
                "CUDA device(s) are visible."
            )
        return torch.device(f"cuda:{device_index}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def effective_batch_size(batch_size: int, gradient_accumulation_steps: int) -> int:
    """Effective batch size after gradient accumulation (at least the physical one)."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1")
    return batch_size * gradient_accumulation_steps


def accumulated_optimizer_step(
    loss: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    grad_clip_norm: float | None,
    micro_step_index: int,
    accumulation_steps: int,
    total_micro_steps: int,
) -> bool:
    """Run one micro-step of gradient accumulation; return True when the optimizer stepped.

    The micro-batch loss is scaled by ``1 / accumulation_steps`` so the effective
    update is equivalent to one on a batch ``accumulation_steps`` times larger,
    without changing the effective learning rate. The optimizer steps on every
    ``accumulation_steps`` micro-step and on the final partial batch. Gradients are
    unscaled before clipping so the clip bound applies to true gradient magnitudes.
    """
    if accumulation_steps < 1:
        raise ValueError("accumulation_steps must be at least 1")
    scaler.scale(loss / accumulation_steps).backward()
    at_boundary = (micro_step_index % accumulation_steps == 0) or (
        micro_step_index == total_micro_steps
    )
    if not at_boundary:
        return False
    if grad_clip_norm is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return True


def build_training_controls(
    config: Any,
    train_rows: Sequence[Any],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[nn.CrossEntropyLoss, Any | None, Any, bool, list[float] | None]:
    if config.grad_clip_norm is not None and config.grad_clip_norm <= 0:
        raise ValueError("grad_clip_norm must be positive when configured")
    if config.early_stopping_patience is not None and config.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be at least 1")

    class_weights: list[float] | None = None
    weight_tensor = None
    if config.class_imbalance:
        counts = Counter(int(row.label) for row in train_rows)
        if set(counts) != {0, 1}:
            raise ValueError("Train-only class weighting requires both labels in the train split")
        total = sum(counts.values())
        class_weights = [
            total / (2 * counts[label])
            for label in (0, 1)
        ]
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32, device=device)

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(config.epochs)),
        )
        if config.cosine_annealing
        else None
    )
    amp_enabled = bool(config.amp and device.type == "cuda")
    scaler = GradScaler("cuda", enabled=amp_enabled)
    return nn.CrossEntropyLoss(weight=weight_tensor), scheduler, scaler, amp_enabled, class_weights


def autocast_context(device: torch.device, enabled: bool) -> Any:
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def optimizer_step(
    loss: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    grad_clip_norm: float | None,
) -> None:
    scaler.scale(loss).backward()
    if grad_clip_norm is not None:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
    scaler.step(optimizer)
    scaler.update()
