"""
Store a finished detector so that latency and memory can be measured in a new
process, without anything left over from training.

Files in the results directory of a run:

    detector.pt    tensors needed for inference, nothing else
    detector.json  configuration, digest of detector.pt and reference scores
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import torch

from shared.fingerprint import sha256_file
from shared.results_io import get_results_dir

logger = logging.getLogger(__name__)

WEIGHTS_FILE = "detector.pt"
INFO_FILE = "detector.json"

# Images per end of the test set whose scores are checked after loading.
MIN_REFERENCE_IMAGES = 4


def _to_cpu(value: Any) -> Any:
    """Copy tensors to the CPU; the copy never drags a larger storage along."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    return {key: _to_cpu(item) for key, item in value.items()}


def _reference_batches(
    image_paths: List[str], scores: List[float], batch_size: int
) -> List[Dict[str, Any]]:
    """Select batches from both ends of the test set (OK and NOK images).

    Batches keep their original composition, because a score can depend on the
    batch size in the last digits.
    """
    starts = list(range(0, len(scores), batch_size))
    count = -(-MIN_REFERENCE_IMAGES // batch_size)
    selected = sorted({*starts[:count], *starts[-count:]})
    return [
        {
            "image_paths": image_paths[start : start + batch_size],
            "scores": scores[start : start + batch_size],
        }
        for start in selected
    ]


def save_detector(
    experiments_root: str | Path,
    dataset_id: str,
    model_name: str,
    seed: int,
    config: Dict[str, Any],
    state: Dict[str, Any],
    image_paths: List[str],
    scores: List[float],
    batch_size: int,
    preprocessing_mode: str = "baseline",
    n_train: int = 100,
) -> Path:
    """Save a detector after scoring has finished.

    Args:
        config:      Arguments needed to rebuild the detector.
        state:       (Nested) dictionary of tensors needed for inference.
        image_paths: Test images in scoring order.
        scores:      Scores of these images in full precision.
        batch_size:  Batch size used for scoring.
    """
    if len(image_paths) != len(scores):
        raise ValueError(f"{len(image_paths)} images but {len(scores)} scores")

    results_dir = get_results_dir(
        experiments_root,
        dataset_id,
        model_name,
        seed,
        preprocessing_mode=preprocessing_mode,
        n_train=n_train,
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    weights_path = results_dir / WEIGHTS_FILE
    partial = weights_path.with_suffix(".partial")
    torch.save(_to_cpu(state), partial)
    os.replace(partial, weights_path)

    info = {
        "model_name": model_name,
        "dataset_id": dataset_id,
        "seed": seed,
        "n_train": n_train,
        "preprocessing_mode": preprocessing_mode,
        "config": config,
        "weights": {
            "file": WEIGHTS_FILE,
            "sha256": sha256_file(weights_path),
            "size_bytes": weights_path.stat().st_size,
        },
        "reference": {
            "batch_size": batch_size,
            "batches": _reference_batches(image_paths, scores, batch_size),
        },
    }
    write_json(info, results_dir / INFO_FILE)
    logger.info("Detector saved → %s", weights_path)
    return weights_path


def load_info(results_dir: Path) -> Dict[str, Any]:
    """Read ``detector.json``."""
    with open(results_dir / INFO_FILE) as f:
        return json.load(f)


def load_state(results_dir: Path, info: Dict[str, Any]) -> Dict[str, Any]:
    """Load the tensors to the CPU after checking the file digest."""
    path = results_dir / info["weights"]["file"]
    if sha256_file(path) != info["weights"]["sha256"]:
        raise ValueError(f"{path} does not match the digest in {INFO_FILE}")
    return torch.load(path, map_location="cpu", weights_only=True)


def write_json(value: Dict[str, Any], path: Path) -> None:
    """Write a JSON file that is either complete or absent."""
    partial = path.with_suffix(".partial")
    with open(partial, "w") as f:
        json.dump(value, f, indent=2)
    os.replace(partial, path)
