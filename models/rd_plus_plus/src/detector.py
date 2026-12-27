"""RD++: rebuild the saved detector for profiling."""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Dict, List
from unittest import mock

import torch
from scipy.ndimage import gaussian_filter
from torchvision import models
from train import (
    BottleneckNetwork,
    Decoder,
    Encoder,
    MultiProjectionLayer,
    compute_anomaly_map,
)


def _build_encoder() -> Encoder:
    """Create the encoder without downloading weights that get replaced."""
    build = models.wide_resnet50_2
    with mock.patch.object(models, "wide_resnet50_2", lambda weights: build()):
        return Encoder()


def load(
    config: Dict[str, Any], state: Dict[str, Any], device: torch.device
) -> Callable[[torch.Tensor], List[float]]:
    """Return a function that scores a batch of preprocessed images."""
    width = config["width_per_group"]
    modules = {
        "encoder": _build_encoder(),
        "bn": BottleneckNetwork(width_per_group=width),
        "decoder": Decoder(layers=config["decoder_layers"], width_per_group=width),
        "proj_layer": MultiProjectionLayer(base=config["proj_base"]),
    }
    for name, module in modules.items():
        module.load_state_dict(state[name])
        module.to(device).eval()
    return partial(_score, modules, config["image_size"])


@torch.no_grad()
def _score(
    modules: Dict[str, torch.nn.Module], image_size: int, images: torch.Tensor
) -> List[float]:
    # Same operations as _score_images in run_benchmark.py.
    inputs = modules["encoder"](images)
    outputs = modules["decoder"](modules["bn"](modules["proj_layer"](inputs)))
    maps = compute_anomaly_map(inputs, outputs, image_size).cpu().numpy()
    return [float(gaussian_filter(m, sigma=4).max()) for m in maps]
