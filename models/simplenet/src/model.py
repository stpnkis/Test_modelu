"""
SimpleNet: feature extractor, adaptor, discriminator and image score.

Equivalent to the official code (Liu et al., CVPR 2023, MIT licence) in the
configuration of its ``run.sh``. The comments name the corresponding official
functions; ``third_party/simplenet_official/`` holds the original files and
``tests/test_simplenet_official.py`` compares both numerically. Details and the
only intended deviation: ``docs/simplenet_implementation.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

IMPLEMENTATION = "simplenet-official-equivalent"
OFFICIAL_COMMIT = "351a2b8d4e8cfc944dbccbf9bc6ceda930c6f26b"


@dataclass(frozen=True)
class SimpleNetConfig:
    """Values of the official ``run.sh`` and the defaults it relies on.

    The configuration is fixed and must not be adapted to benchmark results.
    """

    backbone: str = "wide_resnet50_2"
    backbone_weights: str = "IMAGENET1K_V1"
    layers: Tuple[str, str] = ("layer2", "layer3")
    patch_size: int = 3
    layer_dim: int = 1536  # pretrain_embed_dimension
    feature_dim: int = 1536  # target_embed_dimension
    discriminator_hidden: int = 1024  # dsc_hidden
    discriminator_slope: float = 0.2
    noise_std: float = 0.015
    margin: float = 0.5  # dsc_margin
    adaptor_optimizer: str = "AdamW"
    adaptor_lr: float = 1e-4  # lr * 0.1 with the default lr = 1e-3
    adaptor_weight_decay: float = 0.01  # default of AdamW
    discriminator_optimizer: str = "Adam"
    discriminator_lr: float = 2e-4  # dsc_lr
    discriminator_weight_decay: float = 1e-5
    batch_size: int = 8
    num_workers: int = 2
    epochs: int = 160  # meta_epochs * gan_epochs = 40 * 4


def build_backbone(config: SimpleNetConfig, pretrained: bool = True) -> nn.Module:
    """Create the torchvision backbone (``backbones.load``)."""
    weights = config.backbone_weights if pretrained else None
    return getattr(models, config.backbone)(weights=weights)


@torch.no_grad()
def pass_dummy_image(backbone: nn.Module, image_size: int) -> None:
    """Repeat a side effect of ``NetworkFeatureAggregator.feature_dimensions``.

    The official code determines the feature dimensions with an image of ones while
    the backbone is still in training mode. This moves the running statistics of all
    BatchNorm layers once, before they are used for every feature. The published
    code works with these statistics, so they are reproduced here.
    """
    device = next(backbone.parameters()).device
    backbone.train()
    backbone(torch.ones(1, 3, image_size, image_size, device=device))
    backbone.eval()


class FeatureExtractor(nn.Module):
    """Return one feature vector per patch of ``layer2`` (``SimpleNet._embed``).

    The backbone is frozen, always in evaluation mode and ends after ``layer3``.
    The official code also computes ``layer4`` but does not use it.
    """

    def __init__(self, backbone: nn.Module, config: SimpleNetConfig) -> None:
        super().__init__()
        if tuple(config.layers) != ("layer2", "layer3"):
            raise ValueError(f"Unsupported layers: {config.layers}")
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
        )
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.patch_size = config.patch_size
        self.layer_dim = config.layer_dim
        self.feature_dim = config.feature_dim
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> FeatureExtractor:
        """Stay in evaluation mode, whatever mode the whole model gets."""
        return super().train(False)

    def _neighbourhoods(self, features: torch.Tensor) -> torch.Tensor:
        """Stack the neighbourhood of every position: ``[B, C * 9, H, W]``.

        ``PatchMaker.patchify``
        """
        batch, channels, height, width = features.shape
        size = self.patch_size
        unfolded = F.unfold(features, kernel_size=size, padding=(size - 1) // 2)
        return unfolded.reshape(batch, channels * size**2, height, width)

    @staticmethod
    def _pool(vectors: torch.Tensor, dim: int) -> torch.Tensor:
        """Average ``[N, D]`` to ``[N, dim]`` (``MeanMapper``, ``Aggregator``)."""
        return F.adaptive_avg_pool1d(vectors.unsqueeze(1), dim).squeeze(1)

    @torch.no_grad()
    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return ``[B * H * W, feature_dim]``, the patches of one image together."""
        layer2 = self.layer2(self.stem(images))
        layer3 = self.layer3(layer2)
        fine = self._neighbourhoods(layer2)
        coarse = self._neighbourhoods(layer3)
        # One map at a time, as in the official code: PyTorch rounds differently if
        # the maps are channels, and training amplifies such differences.
        coarse = F.interpolate(
            coarse.flatten(0, 1).unsqueeze(1),
            size=fine.shape[-2:],
            mode="bilinear",
            align_corners=False,
        ).reshape(len(images), -1, *fine.shape[-2:])
        layers = [
            self._pool(x.permute(0, 2, 3, 1).flatten(0, 2), self.layer_dim)
            for x in (fine, coarse)
        ]
        return self._pool(torch.cat(layers, dim=1), self.feature_dim)


def _init_weight(module: nn.Module) -> None:
    """``init_weight``: Xavier normal for the weights, PyTorch default for biases."""
    if isinstance(module, nn.Linear):
        nn.init.xavier_normal_(module.weight)


class Adaptor(nn.Linear):
    """One linear layer (``Projection`` with ``pre_proj = 1``)."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim, dim)
        self.apply(_init_weight)


class Discriminator(nn.Sequential):
    """Two-layer perceptron, high output for normal patches (``Discriminator``)."""

    def __init__(self, dim: int, hidden: int, slope: float) -> None:
        super().__init__(
            nn.Linear(dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.LeakyReLU(slope),
            nn.Linear(hidden, 1, bias=False),
        )
        self.apply(_init_weight)


class SimpleNet(nn.Module):
    """Frozen feature extractor with a trainable adaptor and discriminator."""

    def __init__(self, backbone: nn.Module, config: SimpleNetConfig) -> None:
        super().__init__()
        self.extractor = FeatureExtractor(backbone, config)
        # Adaptor first: the order decides which random numbers each part gets.
        self.adaptor = Adaptor(config.feature_dim)
        self.discriminator = Discriminator(
            config.feature_dim, config.discriminator_hidden, config.discriminator_slope
        )

    def patch_scores(self, images: torch.Tensor) -> torch.Tensor:
        """Return the anomaly score of every patch, ``[B, H * W]``."""
        output = self.discriminator(self.adaptor(self.extractor(images)))
        return -output.reshape(len(images), -1)

    @torch.no_grad()
    def score(self, images: torch.Tensor) -> torch.Tensor:
        """Return one score per image: the largest patch score (``_predict``).

        Higher means more anomalous. The scores are unbounded and can be negative.
        """
        return self.patch_scores(images).amax(dim=1)


def create_model(
    config: SimpleNetConfig, image_size: int, device: torch.device
) -> SimpleNet:
    """Create an untrained model in the order of ``SimpleNet.load``.

    With the same seed, the official code and this function give equal weights.
    """
    backbone = build_backbone(config).to(device)
    pass_dummy_image(backbone, image_size)
    return SimpleNet(backbone, config).to(device)
