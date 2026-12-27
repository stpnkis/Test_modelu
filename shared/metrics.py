"""
Image-level and pixel-level metrics.

Image level: AUROC, average precision (AU-PR), precision, recall, F1.

Pixel level: AU-PRO up to FPR = 0.3, if the model produces anomaly maps and the
dataset has masks. The benchmark passes only NOK images, so false positives on
OK images do not influence AU-PRO.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


# ── Image-level metrics ─────────────────────────────────────────────────────


def compute_image_metrics(
    labels: np.ndarray | List[int],
    scores: np.ndarray | List[float],
    threshold: float,
) -> Dict[str, Any]:
    """Compute image-level metrics, rounded to four decimals.

    Args:
        labels:    Labels (0 = normal, 1 = anomalous).
        scores:    Anomaly scores (higher = more anomalous).
        threshold: Decision threshold from val/ok.
    """
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)

    unique_labels = set(labels.tolist())
    if unique_labels != {0, 1}:
        raise ValueError(
            f"compute_image_metrics requires both normal (0) and anomalous (1) "
            f"labels in the test set, got unique labels: {unique_labels}. "
            f"Check that both test/ok and test/nok are non-empty."
        )

    auroc = float(roc_auc_score(labels, scores))
    ap = float(average_precision_score(labels, scores))
    preds = (scores >= threshold).astype(int)

    return {
        "auroc": round(auroc, 4),
        "average_precision": round(ap, 4),
        "precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "threshold": round(threshold, 6),
        "n_test_total": len(labels),
        "n_test_ok": int((labels == 0).sum()),
        "n_test_nok": int((labels == 1).sum()),
    }


# ── Pixel-level metrics (AU-PRO) ────────────────────────────────────────────


def _compute_pro_curve(
    anomaly_maps: List[np.ndarray],
    masks: List[np.ndarray],
    num_thresholds: int = 300,
) -> tuple:
    """Return false positive rate and per-region overlap for all thresholds.

    The overlap is averaged over the connected components of the masks.
    """
    from scipy import ndimage

    all_scores = np.concatenate([am.ravel() for am in anomaly_maps])
    thresholds = np.linspace(all_scores.max(), all_scores.min(), num_thresholds)

    fprs = []
    pros = []

    for t in thresholds:
        fpr_per_image = []
        pro_per_image = []

        for amap, mask in zip(anomaly_maps, masks):
            binary_pred = (amap >= t).astype(int)
            binary_mask = (mask > 0).astype(int)

            normal_pixels = (binary_mask == 0).sum()
            if normal_pixels > 0:
                fp = ((binary_pred == 1) & (binary_mask == 0)).sum()
                fpr_per_image.append(fp / normal_pixels)

            labeled, num_components = ndimage.label(binary_mask)
            for comp_idx in range(1, num_components + 1):
                region = labeled == comp_idx
                region_size = region.sum()
                if region_size > 0:
                    overlap = (binary_pred[region] == 1).sum()
                    pro_per_image.append(overlap / region_size)

        fprs.append(np.mean(fpr_per_image) if fpr_per_image else 0.0)
        pros.append(np.mean(pro_per_image) if pro_per_image else 0.0)

    return np.array(fprs), np.array(pros)


def compute_aupro(
    anomaly_maps: Optional[List[np.ndarray]],
    masks: Optional[List[np.ndarray]],
    fpr_limit: float = 0.3,
) -> Dict[str, Any]:
    """Compute AU-PRO up to *fpr_limit*, normalized to 1.0 for a perfect result.

    Returns ``"N/A"`` and ``aupro_reason`` if it cannot be computed.
    """
    if anomaly_maps is None or masks is None:
        return {
            "aupro": "N/A",
            "aupro_reason": "Model does not produce anomaly maps or dataset has no masks.",
        }

    if len(anomaly_maps) == 0 or len(masks) == 0:
        return {
            "aupro": "N/A",
            "aupro_reason": "No anomaly maps or masks available for AU-PRO.",
        }

    if len(anomaly_maps) != len(masks):
        return {
            "aupro": "N/A",
            "aupro_reason": (
                f"Mismatch: {len(anomaly_maps)} anomaly maps vs {len(masks)} masks."
            ),
        }

    for i, (amap, mask) in enumerate(zip(anomaly_maps, masks)):
        if amap.shape != mask.shape:
            raise RuntimeError(
                f"AU-PRO shape mismatch at index {i}: "
                f"anomaly_map shape={amap.shape} vs mask shape={mask.shape}. "
                f"Ensure masks use the same geometric transforms as images "
                f"with nearest interpolation."
            )

    fpr, pro = _compute_pro_curve(anomaly_maps, masks)

    order = np.argsort(fpr)
    fpr = fpr[order]
    pro = pro[order]

    valid = fpr <= fpr_limit
    if valid.sum() < 2:
        return {
            "aupro": "N/A",
            "aupro_reason": f"Insufficient data points below FPR={fpr_limit}.",
        }

    fpr_clipped = fpr[valid]
    pro_clipped = pro[valid]

    aupro_raw = float(auc(fpr_clipped, pro_clipped))
    aupro_normalized = aupro_raw / fpr_limit

    return {
        "aupro": round(aupro_normalized, 4),
        "aupro_fpr_limit": fpr_limit,
    }
