#!/usr/bin/env python3
"""SimpleNet: train and evaluate one split (runs inside the container)."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List

import torch
from PIL import Image
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from shared.detector_io import save_detector
from shared.metrics import compute_image_metrics
from shared.preprocessing import (
    build_transforms,
    get_image_size,
    log_transform_pipeline,
    validate_transform_pipeline,
)
from shared.results_io import get_results_dir, save_predictions_csv, save_results
from shared.runtime_profiler import profile_model
from shared.seed_utils import set_seed
from shared.split_manager import get_split_dir, load_split_manifest
from shared.thresholding import compute_threshold

from model import IMPLEMENTATION, OFFICIAL_COMMIT, SimpleNet, SimpleNetConfig
from train import ImageDirectory, train_simplenet

logger = logging.getLogger(__name__)

CONFIG = SimpleNetConfig()
TRAINING_LOG_FILE = "training_log.csv"
AUPRO_REASON = (
    "Not evaluated: the method provides an anomaly map, but this benchmark uses "
    "only its image score."
)


def score_directory(
    model: SimpleNet, directory: Path, transform: Callable, device: torch.device
) -> Dict[str, List]:
    """Return paths and scores of all images of a directory, sorted by name."""
    dataset = ImageDirectory(directory, transform)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    scores: List[float] = []
    for images in loader:
        scores += model.score(images.to(device)).cpu().tolist()
    return {"paths": [str(path) for path in dataset.paths], "scores": scores}


def save_training_log(log: List[Dict[str, float]], path: Path) -> None:
    """Write loss, p_true and p_fake of every epoch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(log[0]))
        writer.writeheader()
        writer.writerows(log)


def main() -> None:
    parser = argparse.ArgumentParser(description="SimpleNet benchmark run")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n-train", type=int, required=True)
    parser.add_argument("--preprocessing-mode", default="baseline")
    parser.add_argument("--splits-root", default="splits")
    parser.add_argument("--experiments-root", default="experiments")
    parser.add_argument("--threshold-strategy", default="quantile")
    parser.add_argument("--threshold-quantile-p", type=float, default=0.98)
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    image_size = get_image_size(args.preprocessing_mode)
    run = {
        "experiments_root": args.experiments_root,
        "dataset_id": args.dataset_id,
        "model_name": "simplenet",
        "seed": args.seed,
        "preprocessing_mode": args.preprocessing_mode,
        "n_train": args.n_train,
    }

    # ── Split ────────────────────────────────────────────────────────
    split = (args.splits_root, args.dataset_id, args.seed, args.n_train)
    split_dir = get_split_dir(*split)
    load_split_manifest(*split)  # fails if the split does not exist
    transform = build_transforms(args.preprocessing_mode)
    validate_transform_pipeline(transform)
    log_transform_pipeline(transform, "simplenet")

    # ── Training: only the directory of the training images is passed on ──
    logger.info("Training %s (%s)", IMPLEMENTATION, OFFICIAL_COMMIT)
    fit_start = time.perf_counter()
    model, training_log = train_simplenet(
        split_dir / "train" / "ok", transform, image_size, CONFIG, device
    )
    fit_time = time.perf_counter() - fit_start
    save_training_log(training_log, get_results_dir(**run) / TRAINING_LOG_FILE)

    # ── Threshold from val/ok ────────────────────────────────────────
    val = score_directory(model, split_dir / "val" / "ok", transform, device)
    threshold = compute_threshold(
        val["scores"],
        strategy=args.threshold_strategy,
        quantile_p=args.threshold_quantile_p,
    )

    # ── Test set ─────────────────────────────────────────────────────
    ok = score_directory(model, split_dir / "test" / "ok", transform, device)
    nok = score_directory(model, split_dir / "test" / "nok", transform, device)
    paths = ok["paths"] + nok["paths"]
    scores = ok["scores"] + nok["scores"]
    labels = [0] * len(ok["scores"]) + [1] * len(nok["scores"])
    metrics = compute_image_metrics(labels, scores, threshold)
    metrics.update({"aupro": "N/A", "aupro_reason": AUPRO_REASON})
    logger.info("Metrics: %s", metrics)
    if metrics["auroc"] < 0.5:
        logger.warning(
            "AUROC %.4f is below 0.5: defective parts get lower scores than good "
            "ones. This is a valid result; report it and do not change the sign.",
            metrics["auroc"],
        )

    # ── Runtime fields of results.json (see also profile.json) ───────
    sample_path = ok["paths"][0]

    def load_sample() -> torch.Tensor:
        image = Image.open(sample_path).convert("RGB")
        return transform(image).unsqueeze(0).to(device)

    sample = load_sample()

    @torch.no_grad()
    def model_only() -> None:
        model.patch_scores(sample)

    def end_to_end() -> None:
        model.score(load_sample())

    runtime = profile_model(
        model_only_fn=model_only,
        end_to_end_fn=end_to_end,
        device=device,
        preprocessing_mode=args.preprocessing_mode,
        image_size=image_size,
        fit_time_s=fit_time,
        config_snapshot={
            "backbone": CONFIG.backbone,
            "n_train": args.n_train,
            "seed": args.seed,
            "dataset_id": args.dataset_id,
        },
    )

    # ── Results ──────────────────────────────────────────────────────
    save_results(
        **run,
        metrics=metrics,
        runtime=runtime.to_dict(),
        config={
            "implementation": IMPLEMENTATION,
            "official_commit": OFFICIAL_COMMIT,
            "model_selection": "last epoch",
            **asdict(CONFIG),
            "n_train": args.n_train,
            "preprocessing_mode": args.preprocessing_mode,
            "image_size": image_size,
            "threshold_strategy": args.threshold_strategy,
            "threshold_quantile_p": args.threshold_quantile_p,
        },
    )
    save_predictions_csv(
        **run,
        image_paths=paths,
        scores=scores,
        labels=labels,
        predictions=[int(score >= threshold) for score in scores],
    )
    logger.info("Done. AUROC=%.4f  F1=%.4f", metrics["auroc"], metrics["f1"])

    # Input of the separate profiling step (shared/profile_detector.py)
    save_detector(
        **run,
        config=asdict(CONFIG),
        state=model.state_dict(),
        image_paths=paths,
        scores=scores,
        batch_size=1,
    )


if __name__ == "__main__":
    main()
