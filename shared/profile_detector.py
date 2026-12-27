"""
Measure inference latency and GPU memory of a saved detector in a new process.

The measured operation is the same for all methods: from a preprocessed tensor
on the GPU to the finished image score as a Python float. Image loading and
preprocessing are excluded; smoothing, aggregation and the transfer of the score
to the CPU are included.

Run inside a model container:

    python -m shared.profile_detector --run-dir <results directory of the run>

``profile.json`` is written only if the loaded detector reproduces the reference
scores of the original run.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import torch
from PIL import Image

from shared.detector_io import load_info, load_state
from shared.preprocessing import build_transforms
from shared.results_io import PROFILE_FILE, get_environment_record, write_json
from shared.runtime_profiler import _synchronize
from shared.seed_utils import set_seed

logger = logging.getLogger(__name__)

WARMUP = 10
ITERATIONS = 500
SCORE_TOLERANCE = 1e-4

ScoreFn = Callable[[torch.Tensor], List[float]]


class ScoreMismatchError(RuntimeError):
    """The loaded detector gives other scores than the original run."""


def _memory_mb(device: torch.device, peak: bool) -> Dict[str, float] | None:
    """Return allocated and reserved GPU memory in MiB, ``None`` on the CPU."""
    if device.type != "cuda":
        return None
    prefix = "max_memory" if peak else "memory"
    return {
        f"{kind}_mb": round(
            getattr(torch.cuda, f"{prefix}_{kind}")(device) / (1024 * 1024), 2
        )
        for kind in ("allocated", "reserved")
    }


def summarize_latency(times_ms: List[float]) -> Dict[str, float]:
    """Return mean, sample standard deviation, median and 95th percentile."""
    values = np.asarray(times_ms)
    summary = {
        "mean_ms": values.mean(),
        "std_ms": values.std(ddof=1),
        "median_ms": np.median(values),
        "p95_ms": np.percentile(values, 95),
        "min_ms": values.min(),
        "max_ms": values.max(),
    }
    return {name: round(float(value), 4) for name, value in summary.items()}


def measure_latency(
    score: ScoreFn,
    sample: torch.Tensor,
    device: torch.device,
    warmup: int,
    iterations: int,
) -> List[float]:
    """Return the duration of every measured call in milliseconds."""
    for _ in range(warmup):
        score(sample)
        _synchronize(device)
    times = []
    for _ in range(iterations):
        _synchronize(device)
        start = time.perf_counter()
        score(sample)
        _synchronize(device)
        times.append((time.perf_counter() - start) * 1000)
    return times


def check_scores(
    score: ScoreFn,
    load_image: Callable[[str], torch.Tensor],
    reference: Dict[str, Any],
    device: torch.device,
    tolerance: float,
) -> Dict[str, Any]:
    """Compare the scores of the reference images with the original run."""
    expected: List[float] = []
    actual: List[float] = []
    for batch in reference["batches"]:
        images = torch.stack([load_image(path) for path in batch["image_paths"]])
        actual += score(images.to(device))
        expected += batch["scores"]
    difference = np.abs(np.asarray(actual) - np.asarray(expected))
    scale = np.abs(expected)
    if min(expected) < 0:
        # Scores around zero (SimpleNet): relative to the largest one, because a
        # difference relative to a value close to zero has no meaning.
        scale = np.full_like(scale, scale.max())
    relative = difference / np.maximum(scale, 1e-12)
    result = {
        "n_images": len(expected),
        "batch_size": reference["batch_size"],
        "max_abs_difference": float(difference.max()),
        "max_rel_difference": float(relative.max()),
        "rel_tolerance": tolerance,
    }
    # Written as "not <=" so that NaN counts as a mismatch.
    if not result["max_rel_difference"] <= tolerance:
        raise ScoreMismatchError(
            f"The loaded detector does not reproduce the original scores: {result}"
        )
    return result


def profile_run(
    run_dir: Path,
    load_detector: Callable[[Dict[str, Any], Dict[str, Any], torch.device], ScoreFn],
    device: torch.device,
    warmup: int = WARMUP,
    iterations: int = ITERATIONS,
    tolerance: float = SCORE_TOLERANCE,
) -> Dict[str, Any]:
    """Profile the detector of one run and write ``profile.json``."""
    output_path = run_dir / PROFILE_FILE
    if output_path.exists():
        raise FileExistsError(f"{output_path} already exists")

    info = load_info(run_dir)
    set_seed(info["seed"])  # same cuDNN settings as in the original run
    transform = build_transforms(info["preprocessing_mode"])

    def load_image(path: str) -> torch.Tensor:
        return transform(Image.open(path).convert("RGB"))

    state = load_state(run_dir, info)
    score = load_detector(info["config"], state, device)
    del state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    idle = _memory_mb(device, peak=False)

    # First test/ok image, as in the profiling at the end of the original run.
    sample_path = info["reference"]["batches"][0]["image_paths"][0]
    sample = load_image(sample_path).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    times = measure_latency(score, sample, device, warmup, iterations)
    peak = _memory_mb(device, peak=True)

    # After the measurement, because larger batches would raise the memory peak.
    score_check = check_scores(score, load_image, info["reference"], device, tolerance)

    profile = {
        **{key: info[key] for key in ("dataset_id", "model_name", "seed")},
        "n_train": info["n_train"],
        "preprocessing_mode": info["preprocessing_mode"],
        "timestamp": datetime.now().isoformat(),
        **get_environment_record(),
        "detector_sha256": info["weights"]["sha256"],
        "detector_size_bytes": info["weights"]["size_bytes"],
        "device": str(device),
        "batch_size": 1,
        "input_shape": list(sample.shape),
        "sample_image": sample_path,
        "warmup_iterations": warmup,
        "measured_iterations": iterations,
        "latency": summarize_latency(times),
        "memory": {"idle": idle, "peak": peak},
        "score_check": score_check,
    }
    write_json(profile, output_path)
    logger.info("Profile saved → %s", output_path)
    logger.info("Latency: %s", profile["latency"])
    logger.info("Memory: %s", profile["memory"])
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile a saved detector")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=Path("src"))
    parser.add_argument("--warmup", type=int, default=WARMUP)
    parser.add_argument("--iterations", type=int, default=ITERATIONS)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    sys.path.insert(0, str(args.source_dir.resolve()))
    detector = importlib.import_module("detector")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    profile_run(args.run_dir, detector.load, device, args.warmup, args.iterations)


if __name__ == "__main__":
    main()
