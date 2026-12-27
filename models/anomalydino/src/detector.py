"""AnomalyDINO: rebuild the saved detector for profiling."""

from __future__ import annotations

from typing import Any, Callable, Dict, List

import torch
import torch.nn.functional as F
from train import DINOv2FeatureExtractor


def load(
    config: Dict[str, Any], state: Dict[str, Any], device: torch.device
) -> Callable[[torch.Tensor], List[float]]:
    """Return a function that scores a batch of preprocessed images."""
    if config["aggregation"] != "topk_mean":
        raise ValueError(f"Unsupported aggregation: {config['aggregation']}")
    extractor = DINOv2FeatureExtractor(config["backbone"], layers=config["layers"])
    extractor.load_state_dict(state["extractor"])
    extractor.to(device).eval()
    ref_norm = state["ref_norm"].to(device)
    topk_ratio = config["topk_ratio"]

    @torch.no_grad()
    def score_image(image: torch.Tensor) -> float:
        # Same operations as _score_single_image in run_benchmark.py.
        features = extractor(image)
        patches = F.normalize(features.reshape(-1, features.shape[-1]), dim=1)
        max_similarity, _ = torch.mm(patches, ref_norm.t()).max(dim=1)
        distances = 1.0 - max_similarity
        k = max(1, int(len(distances) * topk_ratio))
        return float(distances.topk(k).values.mean().cpu())

    return lambda images: [score_image(image) for image in images.split(1)]
