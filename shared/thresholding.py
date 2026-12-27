"""
Decision threshold from the scores of val/ok images.

Test images and labels are never used.

Strategies:
    ``quantile``  p-quantile (default p = 0.98)
    ``max``       maximum
    ``k_sigma``   mean + k × standard deviation (default k = 3)
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np

logger = logging.getLogger(__name__)


def compute_threshold(
    val_scores: List[float] | np.ndarray,
    strategy: str = "quantile",
    *,
    quantile_p: float = 0.98,
    k_sigma: float = 3.0,
) -> float:
    """Compute the threshold; scores >= threshold are classified as anomalous.

    Args:
        val_scores: Scores of the val/ok images.
        strategy:   ``"quantile"`` | ``"max"`` | ``"k_sigma"``.
        quantile_p: Quantile (0–1) for the quantile strategy.
        k_sigma:    Multiplier for the k-sigma strategy.

    Raises:
        ValueError: If there are no scores, scores that are not finite, or the
            strategy is unknown.
    """
    scores = np.asarray(val_scores, dtype=float)
    if scores.size == 0:
        raise ValueError("val_scores must not be empty.")
    if not np.all(np.isfinite(scores)):
        raise ValueError(
            "val_scores contains NaN or Inf values. "
            "This usually indicates a broken model (producing NaN scores) "
            "or a preprocessing error."
        )

    if strategy == "quantile":
        threshold = float(np.quantile(scores, quantile_p))
        logger.info(
            "Threshold (quantile p=%.3f): %.6f  [val_ok n=%d, min=%.4f, max=%.4f]",
            quantile_p,
            threshold,
            len(scores),
            float(scores.min()),
            float(scores.max()),
        )
    elif strategy == "max":
        threshold = float(scores.max())
        logger.info(
            "Threshold (max): %.6f  [val_ok n=%d]",
            threshold,
            len(scores),
        )
    elif strategy == "k_sigma":
        mu = float(scores.mean())
        sigma = float(scores.std(ddof=1)) if len(scores) > 1 else 0.0
        threshold = mu + k_sigma * sigma
        logger.info(
            "Threshold (k_sigma, k=%.1f): %.6f  [mean=%.4f, std=%.4f, val_ok n=%d]",
            k_sigma,
            threshold,
            mu,
            sigma,
            len(scores),
        )
    else:
        raise ValueError(
            f"Unknown threshold strategy '{strategy}'. "
            f"Available: quantile, max, k_sigma."
        )

    return threshold
