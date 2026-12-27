"""
Result files of a run.

    <root>/<dataset>/<model>/mode=<mode>/n_train=<n>/seed=<seed>/
        results.json     metrics, runtime, configuration, environment, fingerprint
        predictions.csv  path, score, label and prediction of every test image
        detector.pt      tensors of the finished detector (not versioned)
        detector.json    detector configuration and reference scores
        profile.json     latency and memory measured in a separate process

``load_results`` also reads the older layout ``<root>/<dataset>/<model>/<seed>/``.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import platform
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# Files in the results directory of a run
RESULTS_FILE = "results.json"
PREDICTIONS_FILE = "predictions.csv"
DETECTOR_INFO_FILE = "detector.json"
DETECTOR_WEIGHTS_FILE = "detector.pt"
PROFILE_FILE = "profile.json"


def write_json(value: Dict[str, Any], path: Path) -> None:
    """Write a JSON file that is either complete or absent."""
    partial = path.with_suffix(".partial")
    with open(partial, "w") as f:
        json.dump(value, f, indent=2)
    os.replace(partial, path)


# ── Environment metadata ─────────────────────────────────────────────────────


def _get_provenance() -> Dict[str, Any]:
    """Return the provenance that the host passes to the container.

    Commit, dirty flag, image ID and run fingerprint can only be determined on
    the host. Empty if a script is started by hand.
    """
    return json.loads(os.environ.get("BENCHMARK_PROVENANCE", "{}"))


def _get_git_sha() -> str:
    """Return the commit reported by the host, or ask git, or 'unknown'."""
    if "git_sha" in _get_provenance():
        return _get_provenance()["git_sha"]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return "unknown"


def _get_environment_info() -> Dict[str, Any]:
    """Collect versions and GPU information."""
    import torch

    env: Dict[str, Any] = {
        "git_sha": _get_git_sha(),
        "timestamp": datetime.now().isoformat(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        env["cuda_version"] = torch.version.cuda or "unknown"
        env["gpu_name"] = torch.cuda.get_device_name(0)
        env["gpu_count"] = torch.cuda.device_count()
        env["gpu_memory_total_mb"] = round(
            torch.cuda.get_device_properties(0).total_memory / (1024 * 1024), 1
        )
    return env


def get_environment_record() -> Dict[str, Any]:
    """Return the environment and fingerprint blocks of a result file."""
    provenance = _get_provenance()
    return {
        "environment": {
            **_get_environment_info(),
            "git_dirty": provenance.get("git_dirty"),
            "docker_image_id": provenance.get("docker_image_id"),
        },
        "fingerprint": provenance.get("fingerprint"),
    }


def get_results_dir(
    experiments_root: str | Path,
    dataset_id: str,
    model_name: str,
    seed: int,
    preprocessing_mode: str = "baseline",
    n_train: int = 100,
) -> Path:
    """Return the results directory of a run."""
    return (
        Path(experiments_root)
        / dataset_id
        / model_name
        / f"mode={preprocessing_mode}"
        / f"n_train={n_train}"
        / f"seed={seed}"
    )


def get_results_dir_legacy(
    experiments_root: str | Path,
    dataset_id: str,
    model_name: str,
    seed: int,
) -> Path:
    """Return the results directory in the older layout."""
    return Path(experiments_root) / dataset_id / model_name / str(seed)


def save_results(
    experiments_root: str | Path,
    dataset_id: str,
    model_name: str,
    seed: int,
    metrics: Dict[str, Any],
    runtime: Optional[Dict[str, Any]] = None,
    config: Optional[Dict[str, Any]] = None,
    preprocessing_mode: str = "baseline",
    n_train: int = 100,
) -> Path:
    """Write ``results.json`` including environment and fingerprint.

    Args:
        experiments_root:   Root of the results.
        dataset_id:         Dataset.
        model_name:         Model, e.g. ``"patchcore"``.
        seed:               Random seed.
        metrics:            Image-level and pixel-level metrics.
        runtime:            Values of the runtime profiler.
        config:             Model configuration.
        preprocessing_mode: Preprocessing mode.
        n_train:            Number of training images.
    """
    results_dir = get_results_dir(
        experiments_root,
        dataset_id,
        model_name,
        seed,
        preprocessing_mode=preprocessing_mode,
        n_train=n_train,
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "dataset_id": dataset_id,
        "model_name": model_name,
        "seed": seed,
        "preprocessing_mode": preprocessing_mode,
        "n_train": n_train,
        "timestamp": datetime.now().isoformat(),
        **get_environment_record(),
        "metrics": metrics,
        "runtime": runtime or {},
        "config": config or {},
    }

    results_path = results_dir / "results.json"
    with open(results_path, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    logger.info("Results saved → %s", results_path)
    return results_path


def load_results(
    experiments_root: str | Path,
    dataset_id: str,
    model_name: str,
    seed: int,
    preprocessing_mode: str = "baseline",
    n_train: int = 100,
) -> Dict[str, Any]:
    """Read ``results.json``, also from the older layout."""
    results_dir = get_results_dir(
        experiments_root,
        dataset_id,
        model_name,
        seed,
        preprocessing_mode=preprocessing_mode,
        n_train=n_train,
    )
    results_path = results_dir / "results.json"
    if not results_path.exists():
        legacy_dir = get_results_dir_legacy(
            experiments_root,
            dataset_id,
            model_name,
            seed,
        )
        results_path = legacy_dir / "results.json"
    with open(results_path) as f:
        return json.load(f)


# ── Per-image predictions CSV ────────────────────────────────────────────────


def save_predictions_csv(
    experiments_root: str | Path,
    dataset_id: str,
    model_name: str,
    seed: int,
    image_paths: List[str],
    scores: List[float],
    labels: List[int],
    predictions: List[int],
    preprocessing_mode: str = "baseline",
    n_train: int = 100,
) -> Path:
    """Write score, label and prediction of every test image.

    Args:
        image_paths:  Paths of the test images.
        scores:       Anomaly scores.
        labels:       Labels (0 = normal, 1 = anomalous).
        predictions:  Predictions at the threshold.
    """
    results_dir = get_results_dir(
        experiments_root,
        dataset_id,
        model_name,
        seed,
        preprocessing_mode=preprocessing_mode,
        n_train=n_train,
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    csv_path = results_dir / "predictions.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "score", "label", "prediction"])
        for path, score, label, pred in zip(image_paths, scores, labels, predictions):
            writer.writerow([path, f"{score:.6f}", label, pred])

    logger.info("Predictions CSV saved → %s  (%d rows)", csv_path, len(image_paths))
    return csv_path
