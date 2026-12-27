#!/usr/bin/env python3
"""
Command-line interface of the benchmark.

Examples:

    # All models on one dataset with all available training images
    python benchmark/run.py --dataset wood --all-models

    # One model and one seed
    python benchmark/run.py --dataset bottle --model patchcore --seeds 42

    # Few-shot study with nested training subsets (first seed only)
    python benchmark/run.py --dataset wood --model patchcore --mode fewshot

    # Check the dataset or rebuild the summaries without running a model
    python benchmark/run.py --dataset wood --validate-only
    python benchmark/run.py --dataset wood --all-models --aggregate-only

Settings that are not given come from benchmark/config.yaml.

Exit code: 0 success, 1 a run failed, 2 nothing started or benchmark stopped,
3 refused: the data of this dataset are not confirmed to be those of the original
benchmark, or SimpleNet has not passed the comparison with the official code. With
--all-models, the other methods are run nevertheless. 130 stopped by a signal.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.containers import StopRequested, handle_stop_signals
from benchmark.gpu_guard import GpuBusyError, GpuQueryError
from benchmark.orchestrator import (
    PROFILE_VALUES,
    RunConflictError,
    Settings,
    aggregate,
    check_dataset_location,
    run_benchmark,
)
from benchmark.provenance import ProvenanceError
from benchmark.reference_data import ReferenceDataError
from benchmark.simplenet_gate import SimpleNetGateError
from benchmark.weights import WeightsError
from shared.aggregate import format_latex_row
from shared.dataset_registry import DATASET_CONFIGS, get_dataset_config
from shared.dataset_schema import (
    DatasetValidationError,
    validate_dataset,
)
from shared.split_manager import SplitExistsError

DEFAULT_CONFIG = REPO_ROOT / "benchmark" / "config.yaml"
REFUSED = 3  # exit code

SUMMARY_KEYS = (
    "auroc",
    "average_precision",
    "precision",
    "recall",
    "f1",
    "aupro",
    "fit_time_s",
)


def build_parser(models: List[str]) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Anomaly detection benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    add = parser.add_argument
    add("--dataset", required=True, choices=sorted(DATASET_CONFIGS))
    add("--model", choices=models, help="run one model")
    add("--all-models", action="store_true", help="run all configured models")
    add("--mode", choices=["main", "fewshot"], help="benchmark mode")
    add("--n-train-ok", type=int, help="number of training images (main mode only)")
    add("--seeds", type=int, nargs="+")
    add(
        "--preprocessing-mode",
        choices=["baseline", "high_accuracy", "edge_safe"],
    )
    add("--experiments-root", help="output directory, must start with experiments_")
    add("--splits-root", help="split directory, must start with splits_")
    add(
        "--overwrite-splits",
        action="store_true",
        help="replace existing splits that differ from the requested ones",
    )
    add(
        "--gpu-display-limit-mb",
        type=float,
        help="GPU memory allowed for graphics processes in total",
    )
    add("--aggregate-only", action="store_true", help="only rebuild summary.json")
    add("--validate-only", action="store_true", help="only check the dataset")
    add("-v", "--verbose", action="store_true")
    return parser


def _format(group: Dict[str, Any], key: str, sign: str = "±") -> str:
    mean, std = group["mean"][key], group["std"][key]
    return "N/A" if mean == "N/A" else f"{mean:.4f} {sign} {std:.4f}"


def format_table_row(summary: Dict[str, Any]) -> str:
    """Return a LaTeX row: metrics, profiled latency and peak allocated memory.

    The latency and memory columns of ``format_latex_row`` are replaced, because
    they come from the original measurement at the end of a run.
    """
    metrics = format_latex_row(summary).split(" & ")[:7]
    profile = [
        _format(summary["profile"], key, r"\pm")
        for key in ("latency_mean_ms", "memory_peak_allocated_mb")
    ]
    columns = [value if value == "N/A" else f"${value}$" for value in profile]
    return " & ".join([*metrics, *columns]) + r" \\"


def _print_summary(summary: Dict[str, Any]) -> None:
    if "error" in summary:
        print(f"\n{summary['model_name']}: FAILED ({summary['error']})")
        return
    if "refused" in summary:
        print(f"\n{summary['model_name']}: NOT RUN ({summary['refused']})")
        return
    print(f"\n{summary['model_name']} (seeds {summary['seeds']}):")
    for key in SUMMARY_KEYS:
        print(f"  {key:26s} {_format(summary, key)}")
    for key in PROFILE_VALUES:
        print(f"  {key:26s} {_format(summary['profile'], key)}")
    print(f"  LaTeX: {format_table_row(summary)}")


def main(argv: List[str] | None = None) -> int:
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    parser = build_parser(cfg["models"])
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    if not args.validate_only and bool(args.model) == args.all_models:
        parser.error("specify either --model <name> or --all-models")
    models = cfg["models"] if args.all_models else [args.model]
    seeds = args.seeds or cfg["seeds"]
    preprocessing_mode = args.preprocessing_mode or cfg["preprocessing_mode"]

    dataset = get_dataset_config(args.dataset)
    if (args.mode or cfg["benchmark_mode"]) == "fewshot":
        if args.n_train_ok is not None:
            parser.error("--n-train-ok cannot be combined with --mode fewshot")
        n_train_values = dataset.few_shot_levels
        seeds = seeds[:1]
    else:
        n_train_values = [args.n_train_ok or dataset.main_train_ok]

    limit = args.gpu_display_limit_mb
    settings = Settings(
        repo_root=REPO_ROOT,
        splits_root=args.splits_root or cfg["paths"]["splits_root"],
        experiments_root=args.experiments_root or cfg["paths"]["experiments_root"],
        display_limit_mb=cfg["gpu"]["display_limit_mb"] if limit is None else limit,
        run_interval_s=cfg["gpu"]["run_interval_s"],
        profile_interval_s=cfg["gpu"]["profile_interval_s"],
        warmup_iterations=cfg["profiling"]["warmup_iterations"],
        measured_iterations=cfg["profiling"]["measured_iterations"],
        overwrite_splits=args.overwrite_splits,
        reference_data_required=tuple(cfg["reference_data_required"]),
    )

    try:
        if args.validate_only:
            dataset_dir = check_dataset_location(REPO_ROOT, args.dataset)
            stats = validate_dataset(dataset_dir, dataset_id=args.dataset)
            print(json.dumps(stats, indent=2))
            return 0
        if args.aggregate_only:
            results = {
                n: {
                    model: aggregate(
                        settings, args.dataset, model, seeds, n, preprocessing_mode
                    )
                    for model in models
                }
                for n in n_train_values
            }
        else:
            results = run_benchmark(
                dataset_id=args.dataset,
                models=models,
                seeds=seeds,
                n_train_values=n_train_values,
                preprocessing_mode=preprocessing_mode,
                threshold_strategy=cfg["threshold_strategy"],
                threshold_quantile_p=cfg["threshold_quantile_p"],
                settings=settings,
            )
    except StopRequested as error:
        print(f"Stopped by {error}", file=sys.stderr)
        return 130
    except (ReferenceDataError, SimpleNetGateError) as error:
        print(f"NOT STARTED: {error}", file=sys.stderr)
        return REFUSED
    except (
        DatasetValidationError,
        FileNotFoundError,
        GpuBusyError,
        GpuQueryError,
        ProvenanceError,
        RunConflictError,
        SplitExistsError,
        ValueError,
        WeightsError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2

    for n_train, summaries in results.items():
        print(f"\n===== {args.dataset}, n_train={n_train} =====")
        for summary in summaries.values():
            _print_summary(summary)
    entries = [entry for group in results.values() for entry in group.values()]
    if any("error" in entry for entry in entries):
        return 1
    return REFUSED if any("refused" in entry for entry in entries) else 0


if __name__ == "__main__":
    handle_stop_signals()
    sys.exit(main())
