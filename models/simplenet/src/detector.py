"""SimpleNet: rebuild the saved detector for profiling."""

from __future__ import annotations

from typing import Any, Callable, Dict, List
from unittest import mock

import torch
from run_benchmark import _score_batch
from torchvision import models
from train import Adaptor, Discriminator, FeatureExtractor


def _build_extractor(backbone: str, layers: List[str]) -> FeatureExtractor:
    """Create the extractor without downloading weights that get replaced."""
    build = getattr(models, backbone)
    with mock.patch.object(models, backbone, lambda weights: build()):
        return FeatureExtractor(backbone, layers)


def load(
    config: Dict[str, Any], state: Dict[str, Any], device: torch.device
) -> Callable[[torch.Tensor], List[float]]:
    """Return a function that scores a batch of preprocessed images."""
    extractor = _build_extractor(config["backbone"], config["layers"])
    adaptor = Adaptor(config["in_features"], config["adaptor_dim"])
    discriminator = Discriminator(config["adaptor_dim"])
    for name, module in (
        ("extractor", extractor),
        ("adaptor", adaptor),
        ("discriminator", discriminator),
    ):
        module.load_state_dict(state[name])
        module.to(device).eval()
    return lambda images: _score_batch(
        extractor, adaptor, discriminator, images, device
    )
