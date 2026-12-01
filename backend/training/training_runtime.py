"""Optional optimizer and precision controls shared by baseline trainers."""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import torch
from torch import nn
from torch.amp.grad_scaler import GradScaler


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
