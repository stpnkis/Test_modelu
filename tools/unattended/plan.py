"""The planned work in its order, and how long it takes."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from statistics import mean
from typing import Dict, Iterable, List, Optional, Tuple

from benchmark.files import read_json
from tools import simplenet_check
from tools.compare_results import find_runs
from tools.unattended.common import (
    MAIN_ROOT,
    REPEAT_ROOT,
    REPO_ROOT,
    SEEDS,
    SIMPLENET,
    main_size,
)

MAIN_DATASETS = ("bottle", "wood", "casting", "pcb1")
AD2_DATASETS = ("can", "vial")
REPEATED = ("casting", 42)
FIRST_OPTIONAL_PHASE = 4
PHASES = {
    1: "PatchCore and AnomalyDINO, main datasets",
    2: "SimpleNet: comparison with the official code, main datasets",
    3: "RD++, main datasets",
    4: "Repeatability: Casting, seed 42",
    5: "SimpleNet: smaller training sets and MVTec AD 2",
    6: "PatchCore, AnomalyDINO and RD++, MVTec AD 2",
}

GPU_TESTS, OFFICIAL, NEW, COMPARE = "gpu-tests", "official", "new", "compare"


@dataclass(frozen=True)
class Item:
    """One benchmark run, or one step of the comparison of SimpleNet."""

    phase: int
    model: str
    dataset: str = ""  # MVTec AD category for the steps of the comparison
    n_train: int = 0
    seed: int = 0
    root: str = MAIN_ROOT
    step: str = ""  # empty for a benchmark run

    def __str__(self) -> str:
        if self.step:
            return " ".join(filter(None, (self.model, self.step, self.dataset)))
        repeated = " (repeated)" if self.root == REPEAT_ROOT else ""
        return (
            f"{self.model} {self.dataset} n_train={self.n_train} seed={self.seed}"
            f"{repeated}"
        )


def build_plan(until: int = max(PHASES)) -> List[Item]:
    """Return all items up to and including phase ``until``."""

    def runs(phase: int, models: Iterable[str], datasets: Iterable[str]) -> List[Item]:
        return [
            Item(phase, model, dataset, main_size(dataset), seed)
            for dataset in datasets
            for model in models
            for seed in SEEDS
        ]

    items = runs(1, ("patchcore", "anomalydino"), MAIN_DATASETS)
    items.append(Item(2, SIMPLENET, step=GPU_TESTS))
    for category in simplenet_check.CATEGORIES:
        items += [Item(2, SIMPLENET, category, step=s) for s in (OFFICIAL, NEW)]
    items.append(Item(2, SIMPLENET, step=COMPARE))
    items += runs(2, (SIMPLENET,), MAIN_DATASETS)
    items += runs(3, ("rd_plus_plus",), ("pcb1", "casting", "wood", "bottle"))
    dataset, seed = REPEATED
    items += [
        Item(4, model, dataset, main_size(dataset), seed, REPEAT_ROOT)
        for model in ("patchcore", "anomalydino", SIMPLENET, "rd_plus_plus")
    ]
    items += [
        Item(5, SIMPLENET, dataset, n_train, seed)
        for (dataset, n_train), seeds in simplenet_check.planned_runs().items()
        if n_train != main_size(dataset)
        for seed in seeds
    ]
    items += runs(5, (SIMPLENET,), AD2_DATASETS)
    items += runs(6, ("patchcore", "anomalydino", "rd_plus_plus"), AD2_DATASETS)
    return [item for item in items if item.phase <= until]


# ── Duration ─────────────────────────────────────────────────────────────────

# Where an expected duration comes from
MEASURED = "measured"  # the same run with another seed, in this queue
REFERENCE = "reference"  # fit time of the reference results, same GPU model
ESTIMATE = "estimate"

# Assumptions, used only until something has been measured
OVERHEAD_S = 90  # start of the containers, scoring, saving and profiling
SIMPLENET_IMAGES_PER_S = 80
LARGE_INPUT_FACTOR = 0.6  # speed at 288 px (comparison) relative to 224 px
PRO_S_PER_IMAGE = 20 * 60 / 160  # the original code computes PRO on one CPU core
GPU_TESTS_S = 300
EPOCHS = 160
# Training and test images of the comparison (MVTec AD)
COMPARISON_IMAGES = {"wood": (247, 79), "screw": (320, 160), "pill": (267, 167)}


@lru_cache(maxsize=None)
def _reference_fit_times() -> Dict[Tuple[str, str, int], float]:
    times = defaultdict(list)
    for key, path in find_runs(REPO_ROOT / "experiments").items():
        dataset, model, mode, n_train, _ = key
        if mode == "baseline":
            seconds = read_json(path)["runtime"].get("fit_time_s")
            if seconds is not None:
                times[(model, dataset, n_train)].append(seconds)
    return {key: mean(values) for key, values in times.items()}


class DurationModel:
    """Expected durations; measured ones replace the estimates step by step."""

    def __init__(self, simplenet_epoch: Optional[Dict[str, float]] = None) -> None:
        self._measured: Dict[Tuple[str, str, int], List[float]] = defaultdict(list)
        self._simplenet_speeds: List[float] = []
        self._epoch = simplenet_epoch

    def add(self, item: Item, seconds: float) -> None:
        """Add the duration of a finished item."""
        if item.step:
            return
        self._measured[(item.model, item.dataset, item.n_train)].append(seconds)
        if item.model == SIMPLENET and seconds > OVERHEAD_S:
            images = item.n_train * EPOCHS
            self._simplenet_speeds.append(images / (seconds - OVERHEAD_S))

    def _simplenet_speed(self) -> float:
        """Return training images per second, from the best available source."""
        if self._simplenet_speeds:
            return mean(self._simplenet_speeds)
        if self._epoch and self._epoch["epoch_s"] > 0:
            return self._epoch["n_train"] / self._epoch["epoch_s"]
        return SIMPLENET_IMAGES_PER_S

    def expected(self, item: Item) -> Tuple[float, str]:
        """Return the expected duration in seconds and its origin."""
        speed = self._simplenet_speed()
        if item.step in (OFFICIAL, NEW):
            n_train, n_test = COMPARISON_IMAGES[item.dataset]
            seconds = EPOCHS * n_train / (speed * LARGE_INPUT_FACTOR)
            seconds += 40 * n_test / (3 * speed * LARGE_INPUT_FACTOR)
            pro = n_test * PRO_S_PER_IMAGE if item.step == OFFICIAL else 0.0
            return seconds + pro, ESTIMATE
        if item.step:
            return (GPU_TESTS_S if item.step == GPU_TESTS else 0.0), ESTIMATE
        key = (item.model, item.dataset, item.n_train)
        if self._measured[key]:
            return mean(self._measured[key]), MEASURED
        if item.model == SIMPLENET:
            return item.n_train * EPOCHS / speed + OVERHEAD_S, ESTIMATE
        return _reference_fit_times()[key] + OVERHEAD_S, REFERENCE

    def total(self, items: Iterable[Item]) -> Dict[str, float]:
        """Return the sum of the expected durations for every origin."""
        totals = {MEASURED: 0.0, REFERENCE: 0.0, ESTIMATE: 0.0}
        for item in items:
            seconds, origin = self.expected(item)
            totals[origin] += seconds
        return totals


def format_hours(totals: Dict[str, float]) -> str:
    """Return e.g. ``12.3 h (measured 4.0, reference 8.0, estimate 0.3)``."""
    parts = ", ".join(f"{k} {v / 3600:.1f}" for k, v in totals.items() if v >= 180)
    return f"{sum(totals.values()) / 3600:.1f} h" + (f" ({parts})" if parts else "")
