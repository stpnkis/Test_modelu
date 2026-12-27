"""PatchCore: rebuild the saved detector for profiling."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel


def load(
    config: Dict[str, Any], state: Dict[str, torch.Tensor], device: torch.device
) -> Callable[[torch.Tensor], List[float]]:
    """Return a function that scores a batch of preprocessed images."""
    model = PatchcoreModel(
        layers=config["layers"],
        backbone=config["backbone"],
        pre_trained=False,  # the saved state contains the backbone weights
        num_neighbors=config["num_neighbors"],
    )
    model.load_state_dict(state)
    model.to(device).eval()

    @torch.no_grad()
    def score(images: torch.Tensor) -> List[float]:
        return model(images)["pred_score"].cpu().numpy().flatten().tolist()

    return score
