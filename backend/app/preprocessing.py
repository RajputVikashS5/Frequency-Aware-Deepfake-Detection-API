"""Safe, shared RGB image preprocessing for training and inference."""

from __future__ import annotations

import io
import random
from dataclasses import dataclass

import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from .input_contract import DEFAULT_MODEL_INPUT_SIZE, InputContract


@dataclass(frozen=True)
class Normalization:
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


def decode_rgb(data: bytes) -> Image.Image:
    """Decode bytes into an independent RGB PIL image."""

    if not data:
        raise ValueError("Image data is empty")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.verify()
        with Image.open(io.BytesIO(data)) as image:
            return image.convert("RGB").copy()
    except (OSError, UnidentifiedImageError) as exc:
        raise ValueError(f"Unable to decode image: {exc}") from exc


def preprocess_rgb(
    image: Image.Image | bytes,
    *,
    target_size: tuple[int, int] | None = None,
    contract: InputContract | None = None,
    normalization: Normalization | None = Normalization(),
    crop_mode: str | None = None,
) -> torch.Tensor:
    """Resize and return a normalized float32 CHW tensor."""

    target_size = (
        contract.model_input_size
        if contract is not None
        else target_size or DEFAULT_MODEL_INPUT_SIZE
    )
    if len(target_size) != 2 or any(size <= 0 for size in target_size):
        raise ValueError("target_size must contain two positive integers")
    decoded = decode_rgb(image) if isinstance(image, bytes) else image.convert("RGB")
    if crop_mode is None:
        crop_mode = (
            "center"
            if contract is not None
            and contract.aspect_ratio_policy == "shorter_side_center_crop"
            else "stretch"
        )
    if crop_mode == "stretch":
        resized = decoded.resize(
            (target_size[1], target_size[0]), Image.Resampling.BILINEAR
        )
    elif crop_mode in {"center", "random"}:
        resized = _resize_shorter_side(decoded, target_size)
        excess_width = resized.width - target_size[1]
        excess_height = resized.height - target_size[0]
        if crop_mode == "center":
            left = excess_width // 2
            top = excess_height // 2
        else:
            left = random.randint(0, excess_width)
            top = random.randint(0, excess_height)
        resized = resized.crop(
            (left, top, left + target_size[1], top + target_size[0])
        )
    else:
        raise ValueError("crop_mode must be 'stretch', 'center', or 'random'")
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(np.transpose(array, (2, 0, 1)).copy()).to(torch.float32)
    if normalization is not None:
        mean = torch.tensor(normalization.mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(normalization.std, dtype=torch.float32).view(3, 1, 1)
        if torch.any(std <= 0):
            raise ValueError("normalization standard deviations must be positive")
        tensor = (tensor - mean) / std
    return tensor


def _resize_shorter_side(
    image: Image.Image,
    target_size: tuple[int, int],
) -> Image.Image:
    target_height, target_width = target_size
    scale = max(target_height / image.height, target_width / image.width)
    resized_width = max(target_width, round(image.width * scale))
    resized_height = max(target_height, round(image.height * scale))
    return image.resize(
        (resized_width, resized_height), Image.Resampling.BILINEAR
    )
