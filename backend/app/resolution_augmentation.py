"""Legacy resolution-augmentation helpers.

AdaptiveResNet18 is unused and known to be incomplete.
"""

from __future__ import annotations

import random
from io import BytesIO
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter


@dataclass(frozen=True)
class ResolutionStrategy:
    """Strategy for resolution augmentation during training."""

    min_size: int = 128
    max_size: int = 320
    random_scale: bool = True
    preserve_aspect_ratio: bool = True
    pooling_type: str = "adaptive_avg"  # "adaptive_avg", "adaptive_max", "gap"
    output_size: Tuple[int, int] = (224, 224)


@dataclass(frozen=True)
class TrainingConfigWithResolution:
    """Training configuration with resolution augmentation settings."""

    epochs: int = 5
    batch_size: int = 16
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    seed: int = 42
    augmentation_degradation: bool = False
    augmentation_resolution: bool = True  # Enable resolution augmentation
    resolution_strategy: ResolutionStrategy | None = None


@dataclass(frozen=True)
class AugmentationConfig:
    """Class-independent image degradation parameters loaded from experiment config."""

    jpeg_probability: float
    jpeg_quality: tuple[int, int]
    downscale_probability: float
    downscale_scale: tuple[float, float]
    blur_probability: float
    blur_radius: tuple[float, float]
    noise_probability: float
    noise_std: tuple[float, float]

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "AugmentationConfig":
        def operation(name: str) -> Mapping[str, Any]:
            value = config.get(name)
            if not isinstance(value, Mapping):
                raise ValueError(f"augmentation config is missing {name!r}")
            return value

        result = cls(
            jpeg_probability=float(operation("jpeg")["probability"]),
            jpeg_quality=_range(operation("jpeg")["quality"], int, "jpeg.quality"),
            downscale_probability=float(
                operation("downscale_upscale")["probability"]
            ),
            downscale_scale=_range(
                operation("downscale_upscale")["scale"],
                float,
                "downscale_upscale.scale",
            ),
            blur_probability=float(operation("gaussian_blur")["probability"]),
            blur_radius=_range(
                operation("gaussian_blur")["radius"],
                float,
                "gaussian_blur.radius",
            ),
            noise_probability=float(operation("gaussian_noise")["probability"]),
            noise_std=_range(
                operation("gaussian_noise")["std"], float, "gaussian_noise.std"
            ),
        )
        probabilities = (
            result.jpeg_probability,
            result.downscale_probability,
            result.blur_probability,
            result.noise_probability,
        )
        if any(not 0 <= value <= 1 for value in probabilities):
            raise ValueError("augmentation probabilities must be between 0 and 1")
        if any(lower > upper for lower, upper in (
            result.jpeg_quality,
            result.downscale_scale,
            result.blur_radius,
            result.noise_std,
        )):
            raise ValueError("augmentation ranges must be in ascending order")
        if result.jpeg_quality[0] < 1 or result.jpeg_quality[1] > 100:
            raise ValueError("JPEG quality must be between 1 and 100")
        if result.downscale_scale[0] <= 0 or result.downscale_scale[1] > 1:
            raise ValueError("downscale scales must be greater than 0 and at most 1")
        if result.blur_radius[0] < 0 or result.noise_std[0] < 0:
            raise ValueError("blur radius and noise standard deviation must be non-negative")
        return result


def _range(value: Any, converter: type, field_name: str) -> tuple[Any, Any]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field_name} must contain exactly two values")
    try:
        return converter(value[0]), converter(value[1])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must contain numeric values") from exc


def apply_class_independent_augmentation(
    image: Image.Image,
    config: AugmentationConfig,
    *,
    rng: Any = random,
) -> Image.Image:
    """Apply configured degradations to an original PIL image, without class input."""
    image = image.convert("RGB")
    if rng.random() < config.jpeg_probability:
        buffer = BytesIO()
        quality = rng.randint(*config.jpeg_quality)
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            image = compressed.convert("RGB").copy()

    if rng.random() < config.downscale_probability:
        scale = rng.uniform(*config.downscale_scale)
        reduced_size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale)),
        )
        image = image.resize(reduced_size, Image.Resampling.BILINEAR).resize(
            image.size, Image.Resampling.BILINEAR
        )

    if rng.random() < config.blur_probability:
        radius = rng.uniform(*config.blur_radius)
        image = image.filter(ImageFilter.GaussianBlur(radius=radius))

    if rng.random() < config.noise_probability:
        standard_deviation = rng.uniform(*config.noise_std)
        values = np.asarray(image, dtype=np.float32)
        noise = np.random.normal(0.0, standard_deviation, values.shape)
        image = Image.fromarray(
            np.clip(values + noise, 0, 255).astype(np.uint8), mode="RGB"
        )
    return image


def apply_resolution_augmentation(
    image: Image.Image,
    strategy: ResolutionStrategy | None = None,
    training: bool = True,
) -> Image.Image:
    """Apply resolution augmentation to an image.

    Args:
        image: PIL Image input
        strategy: Resolution strategy config (uses default if None)
        training: Whether in training mode (affects randomness)

    Returns:
        Augmented RGB PIL image, ready for the shared final preprocessing transform.
    """
    if strategy is None:
        strategy = ResolutionStrategy()

    if training and strategy.random_scale:
        # Random scale between min and max
        scale = random.uniform(strategy.min_size / 256.0, strategy.max_size / 256.0)
        new_size = (int(strategy.output_size[0] * scale), int(strategy.output_size[1] * scale))
        image = image.resize(new_size, Image.Resampling.BILINEAR)

    # Resize to final output size
    image = image.resize(strategy.output_size, Image.Resampling.BILINEAR)

    # Convert to RGB if not already
    if image.mode != "RGB":
        image = image.convert("RGB")

    return image


def adaptive_pool2d(
    x: torch.Tensor,
    output_size: Tuple[int, int] = (1, 1),
    pool_type: str = "avg",
) -> torch.Tensor:
    """Apply adaptive pooling to handle variable input sizes.

    Args:
        x: Input tensor (N, C, H, W)
        output_size: Desired output size (h, w)
        pool_type: Type of pooling ("avg", "max", "min")

    Returns:
        Pooled tensor (N, C, output_size[0], output_size[1])
    """
    pool_type = pool_type.lower()
    if pool_type == "avg":
        return F.adaptive_avg_pool2d(x, output_size)
    elif pool_type == "max":
        return F.adaptive_max_pool2d(x, output_size)
    elif pool_type == "min":
        # Adaptive min pooling approximation
        return -F.adaptive_max_pool2d(-x, output_size)
    else:
        # Default to avg pooling
        return F.adaptive_avg_pool2d(x, output_size)


class EfficientNetBlock(nn.Module):
    """EfficientNet-style block with inverted residuals."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        expand_ratio: int = 6,
        stride: int = 1,
        kernel_size: int = 3,
    ) -> None:
        super().__init__()

        hidden_channels = in_channels * expand_ratio

        self.block = nn.Sequential(
            # Pointwise convolution (expand)
            nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(),

            # Depthwise convolution
            nn.Conv2d(
                hidden_channels,
                hidden_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=kernel_size // 2,
                groups=hidden_channels,
                bias=False,
            ),
            nn.BatchNorm2d(hidden_channels),
            nn.SiLU(),

            # Pointwise convolution (project)
            nn.Conv2d(hidden_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class AdaptiveResNet18(nn.Module):
    """ResNet-18 with adaptive pooling for variable input sizes.

    Features:
    - Standard ResNet-18 backbone
    - Adaptive average pooling at the end
    - Compatible with any input resolution
    """

    def __init__(
        self,
        num_classes: int = 2,
        width_multiplier: float = 1.0,
        adaptive_pool: bool = True,
    ) -> None:
        super().__init__()

        # Initial convolution
        self.stem = nn.Sequential(
            nn.Conv2d(3, int(64 * width_multiplier), kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(int(64 * width_multiplier)),
            nn.SiLU(),
        )

        # ResNet layers (simplified - using basic blocks)
        self.layer1 = self._make_layer(int(64 * width_multiplier), int(64 * width_multiplier), 2, stride=1)
        self.layer2 = self._make_layer(int(64 * width_multiplier), int(128 * width_multiplier), 2, stride=2)
        self.layer3 = self._make_layer(int(128 * width_multiplier), int(256 * width_multiplier), 2, stride=2)
        self.layer4 = self._make_layer(int(256 * width_multiplier), int(512 * width_multiplier), 2, stride=2)

        # Adaptive pooling for variable input sizes
        if adaptive_pool:
            self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        else:
            self.global_pool = nn.AvgPool2d(7)

        # Classifier
        self.classifier = nn.Linear(int(512 * width_multiplier), num_classes)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(
        self,
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int,
    ) -> nn.Sequential:
        """Create a ResNet layer with basic blocks."""
        layers = []
        for i in range(blocks):
            layer_stride = stride if i == 0 else 1
            layers.append(
                BasicBlock(in_channels, out_channels, stride=layer_stride)
            )
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Stem
        x = self.stem(x)

        # ResNet layers
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # Adaptive pooling
        x = self.global_pool(x)

        # Flatten
        x = torch.flatten(x, 1)

        # Classifier
        x = self.classifier(x)

        return x


class BasicBlock(nn.Module):
    """Basic ResNet block."""

    expansion: int = 1

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, groups: int = 1, base_width: int = 64) -> None:
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.relu = nn.SiLU(inplace=True)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=groups,
            bias=False,
        )
        self.downsample: Optional[nn.Module] = None
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x

        out = self.conv1(self.relu(self.norm1(x)))
        out = self.conv2(self.relu(self.norm2(out)))

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        return out


class EfficientNetBackbone(nn.Module):
    """EfficientNet backbone for variable input size handling.

    Uses EfficientNet-style inverted residuals with adaptive pooling.
    Much better at handling variable input sizes than ResNet.
    """

    def __init__(
        self,
        num_classes: int = 2,
        model_name: str = "efficientnet_b0",
        width_multiplier: float = 1.0,
    ) -> None:
        super().__init__()

        self.model_name = model_name
        self.width_multiplier = width_multiplier

        # EfficientNet-style blocks
        # Initial conv
        self.initial_conv = nn.Conv2d(
            3,
            int(32 * width_multiplier),
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        )
        self.initial_bn = nn.BatchNorm2d(int(32 * width_multiplier))
        self.initial_silu = nn.SiLU(inplace=True)

        # Feature extractor blocks
        self.blocks = nn.ModuleList([
            EfficientNetBlock(int(32 * width_multiplier), int(32 * width_multiplier), expand_ratio=1),
            EfficientNetBlock(int(32 * width_multiplier), int(64 * width_multiplier), stride=2),
            EfficientNetBlock(int(64 * width_multiplier), int(64 * width_multiplier), expand_ratio=1),
            EfficientNetBlock(int(64 * width_multiplier), int(128 * width_multiplier), stride=2),
            EfficientNetBlock(int(128 * width_multiplier), int(128 * width_multiplier), expand_ratio=1),
            EfficientNetBlock(int(128 * width_multiplier), int(256 * width_multiplier), stride=2),
            EfficientNetBlock(int(256 * width_multiplier), int(256 * width_multiplier), expand_ratio=1),
            EfficientNetBlock(int(256 * width_multiplier), int(512 * width_multiplier), stride=2),
            EfficientNetBlock(int(512 * width_multiplier), int(512 * width_multiplier), expand_ratio=1),
            EfficientNetBlock(int(512 * width_multiplier), int(512 * width_multiplier), expand_ratio=1),
            EfficientNetBlock(int(512 * width_multiplier), int(512 * width_multiplier), expand_ratio=1),
            EfficientNetBlock(int(512 * width_multiplier), int(512 * width_multiplier), expand_ratio=1),
        ])

        # Adaptive pooling
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))

        # Classifier
        self.classifier = nn.Linear(int(512 * width_multiplier), num_classes)

        # Initialize weights (EfficientNet style)
        self._initialize_efficientnet_weights()

    def _initialize_efficientnet_weights(self) -> None:
        """Initialize weights using EfficientNet initialization scheme."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.001)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1.0)
                nn.init.constant_(m.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial_conv(x)
        x = self.initial_bn(x)
        x = self.initial_silu(x)

        # Apply blocks with progressive downsampling
        for block in self.blocks:
            x = block(x)

        # Adaptive pooling handles variable input sizes
        x = self.global_pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)

        return x


def create_model(
    model_type: str = "resnet18",
    num_classes: int = 2,
    width_multiplier: float = 1.0,
    use_adaptive_pool: bool = True,
) -> nn.Module:
    """Factory function to create different model architectures.

    Args:
        model_type: "resnet18", "efficientnet", or "convnext"
        num_classes: Number of output classes
        width_multiplier: Width multiplier for model scaling
        use_adaptive_pool: Whether to use adaptive pooling

    Returns:
        Initialized model
    """
    if model_type == "resnet18_adaptive":
        raise ValueError("AdaptiveResNet18 is unused and known to be incomplete.")
    elif model_type == "efficientnet_b0":
        return EfficientNetBackbone(
            num_classes=num_classes,
            model_name="efficientnet_b0",
            width_multiplier=width_multiplier,
        )
    elif model_type == "efficientnet_b3":
        return EfficientNetBackbone(
            num_classes=num_classes,
            model_name="efficientnet_b3",
            width_multiplier=width_multiplier,
        )
    elif model_type == "resnet18":
        # Standard ResNet18 without adaptive pooling
        weights = torch.tensor if hasattr(torch, 'tensor') else None
        from torchvision.models import resnet18, ResNet18_Weights
        model = resnet18(weights=ResNet18_Weights.DEFAULT if not use_adaptive_pool else None)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def apply_resolution_augmentation_to_dataset(
    dataset,
    strategy: ResolutionStrategy,
    transform: Optional[nn.Module] = None,
) -> Any:
    """Apply resolution augmentation to a dataset.

    Args:
        dataset: PyTorch dataset
        strategy: Resolution augmentation strategy
        transform: Optional additional transform

    Returns:
        Dataset with resolution augmentation applied
    """
    from torch.utils.data import Dataset

    if not isinstance(dataset, Dataset):
        raise ValueError("Input must be a PyTorch Dataset")

    # Create wrapper that applies resolution augmentation
    class ResolutionAugmentedDataset(Dataset):
        def __init__(
            self,
            base_dataset,
            strategy: ResolutionStrategy,
            transform: Optional[nn.Module] = None,
        ) -> None:
            self.base_dataset = base_dataset
            self.strategy = strategy
            self.transform = transform

        def __len__(self) -> int:
            return len(self.base_dataset)

        def __getitem__(self, idx: int) -> Tuple[Any, int]:
            image, label = self.base_dataset[idx]

            # Apply resolution augmentation if training
            if self.strategy and hasattr(self, '_training') and self._training:
                image = apply_resolution_augmentation(image, self.strategy, training=True)

            # Apply additional transform if provided
            if self.transform is not None:
                if isinstance(self.transform, nn.Module):
                    image = self.transform(image)
                else:
                    # Call transform as function
                    image = self.transform(image)

            return image, label

    augmented = ResolutionAugmentedDataset(dataset, strategy)
    augmented._training = True  # Mark as training
    return augmented