"""SimpleNet: rebuild the saved detector for profiling."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch
from model import SimpleNet, SimpleNetConfig, build_backbone


def load(
    config: Dict[str, Any], state: Dict[str, Any], device: torch.device
) -> Callable[[torch.Tensor], List[float]]:
    """Return a function that scores a batch of preprocessed images."""
    model_config = SimpleNetConfig(**config)
    # All weights come from the saved state, so nothing is downloaded.
    model = SimpleNet(build_backbone(model_config, pretrained=False), model_config)
    model.load_state_dict(state)
    model.to(device).eval()
    return lambda images: model.score(images).cpu().tolist()
