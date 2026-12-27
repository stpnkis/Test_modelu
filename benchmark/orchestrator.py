"""
Run the benchmark for one dataset: splits, model containers, profiling and
aggregation over seeds.

All planned runs are checked before the first one starts. A finished run is
skipped only if its fingerprint (configuration, dataset, split, code) matches;
otherwise the benchmark ends with an error and nothing is overwritten.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path, PurePosixPath
from statistics import mean, stdev
from typing import Any, Dict, List, Optional, Tuple

from benchmark.containers import CONTAINER_PREFIX, stop_container
from benchmark.files import DamagedFileError, read_json
from benchmark.gpu_guard import GpuMonitor, check_gpu_free, container_pids
from benchmark.provenance import code_fingerprint, docker_image_id, git_state
from benchmark.reference_data import (
    ReferenceDataError,
    confirm_dataset,
    confirm_split,
)
from benchmark.simplenet_gate import MODEL as SIMPLENET
from benchmark.simplenet_gate import SimpleNetGateError, check_gate
from benchmark.weights import check_weights
from shared.aggregate import aggregate_seeds, save_summary
from shared.dataset_schema import validate_dataset
from shared.fingerprint import run_fingerprint, sha256_file
from shared.results_io import (
    DETECTOR_INFO_FILE,
    DETECTOR_WEIGHTS_FILE,
    PREDICTIONS_FILE,
    PROFILE_FILE,
    RESULTS_FILE,
    get_results_dir,
    write_json,
)
from shared.split_manager import SplitExistsError, create_split

logger = logging.getLogger(__name__)

DATASETS_ROOT = "datasets"

# Values of profile.json that are averaged over the seeds
PROFILE_VALUES = {
    "latency_mean_ms": ("latency", "mean_ms"),
    "latency_median_ms": ("latency", "median_ms"),
    "latency_p95_ms": ("latency", "p95_ms"),
    "memory_idle_allocated_mb": ("memory", "idle", "allocated_mb"),
    "memory_idle_reserved_mb": ("memory", "idle", "reserved_mb"),
    "memory_peak_allocated_mb": ("memory", "peak", "allocated_mb"),
    "memory_peak_reserved_mb": ("memory", "peak", "reserved_mb"),
}

NEW = "new"
NEEDS_PROFILE = "needs profile"
FINISHED = "finished"


class RunConflictError(RuntimeError):
    """Existing results do not belong to the requested run."""


class IncompleteRunError(RunConflictError):
    """A run was interrupted. ``step`` is the step that has to be repeated."""

    def __init__(self, message: str, step: str) -> None:
        super().__init__(message)
        self.step = step


class RunFailedError(RuntimeError):
    """A model container failed or left unexpected results."""


@dataclass(frozen=True)
class Settings:
    """Options that do not influence the detection results."""

    repo_root: Path
    splits_root: str
    experiments_root: str
    display_limit_mb: float = 100
    run_interval_s: float = 5
    profile_interval_s: float = 2
    warmup_iterations: int = 10
    measured_iterations: int = 500
    overwrite_splits: bool = False
    reference_data_required: Tuple[str, ...] = ()
    log_path: Optional[Path] = None  # output of the containers, default: terminal
    time_limit_s: Optional[float] = None  # for one container


@dataclass(frozen=True)
class RunSpec:
    """One training and evaluation run."""

    model_name: str
    dataset_id: str
    seed: int
    n_train: int
    preprocessing_mode: str
    threshold_strategy: str
    threshold_quantile_p: float

    def __str__(self) -> str:
        return (
            f"{self.model_name} {self.dataset_id} n_train={self.n_train} "
            f"seed={self.seed}"
        )

    def results_dir(self, experiments_root: str | Path) -> Path:
        return get_results_dir(
            experiments_root,
            self.dataset_id,
            self.model_name,
            self.seed,
            preprocessing_mode=self.preprocessing_mode,
            n_train=self.n_train,
        )


# ── Checks before a run ──────────────────────────────────────────────────────


def check_output_root(repo_root: Path, root: str, prefix: str) -> Path:
    """Accept only ``<prefix>_*`` directories inside the repository.

    This protects the reference data in ``experiments/`` and ``splits/`` and keeps
    all stored paths relative.
    """
    path = PurePosixPath(root)
    if (
        path.is_absolute()
        or ".." in path.parts
        or not re.fullmatch(rf"{prefix}_[\w.-]+", path.parts[0] if path.parts else "")
    ):
        raise ValueError(
            f"Output directory {root!r} refused: use a path inside the repository "
            f"that starts with '{prefix}_', e.g. '{prefix}_v2'"
        )
    if prefix == "splits" and len(path.parts) != 1:
        # The relative links of a split must resolve in the container, too.
        raise ValueError(f"Splits directory {root!r} must be at the repository root")
    directory = repo_root / path
    if directory.resolve() != repo_root.resolve() / path:
        raise ValueError(f"Output directory {root!r} must not be a symbolic link")
    return directory


def check_dataset_location(repo_root: Path, dataset_id: str) -> Path:
    """Return the dataset directory; it must really be inside the repository."""
    dataset_dir = repo_root / DATASETS_ROOT / dataset_id
    expected = repo_root.resolve() / DATASETS_ROOT / dataset_id
    if dataset_dir.exists() and dataset_dir.resolve() != expected:
        raise ValueError(
            f"{dataset_dir} is a symbolic link. Its target is not visible in the "
            f"model containers. Copy the data or use a bind mount (see README.md)."
        )
    return dataset_dir


def _check_fingerprint(
    path: Path, content: Dict[str, Any], expected: Dict[str, str]
) -> None:
    stored = content.get("fingerprint") or {}
    if stored == expected:
        return
    parts = [
        key.removesuffix("_sha256")
        for key in expected
        if key != "run_sha256" and stored.get(key) != expected[key]
    ]
    raise RunConflictError(
        f"{path} belongs to another run (different {', '.join(parts)}). Nothing was "
        f"changed. Keep it and choose another --experiments-root, or move it away."
    )


def _read_stored(path: Path, step: str) -> Dict[str, Any]:
    """Read a file of a run; a damaged one means that ``step`` was interrupted."""
    try:
        return read_json(path)
    except DamagedFileError as error:
        raise IncompleteRunError(
            f"{error}. Nothing was changed. Move the "
            f"{'directory' if step == 'run' else 'file'} away to repeat the {step}.",
            step,
        ) from error


def run_state(run_dir: Path, fingerprint: Dict[str, str]) -> str:
    """Decide whether a run is new, finished or only lacks its profile."""
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return NEW
    results_path = run_dir / RESULTS_FILE
    results: Dict[str, Any] = {}
    if results_path.exists():
        results = _read_stored(results_path, "run")
        _check_fingerprint(results_path, results, fingerprint)
    required = (RESULTS_FILE, PREDICTIONS_FILE, DETECTOR_INFO_FILE)
    missing = [name for name in required if not (run_dir / name).exists()]
    if not missing and "gpu_exclusivity" not in results:
        missing = ["gpu_exclusivity in results.json"]
    if missing:
        raise IncompleteRunError(
            f"{run_dir} contains an incomplete run (missing: {', '.join(missing)}). "
            f"Nothing was changed. Move the directory away to repeat the run.",
            "run",
        )
    profile_path = run_dir / PROFILE_FILE
    if profile_path.exists():
        profile = _read_stored(profile_path, "profile")
        _check_fingerprint(profile_path, profile, fingerprint)
        if "gpu_exclusivity" not in profile:
            raise IncompleteRunError(
                f"{profile_path} is incomplete (missing: gpu_exclusivity). Nothing "
                f"was changed. Move the file away to repeat the profiling.",
                "profile",
            )
        return FINISHED
    weights = _read_stored(run_dir / DETECTOR_INFO_FILE, "run")["weights"]
    weights_path = run_dir / DETECTOR_WEIGHTS_FILE
    if not weights_path.exists() or sha256_file(weights_path) != weights["sha256"]:
        raise IncompleteRunError(
            f"{run_dir} has no {PROFILE_FILE}, and {DETECTOR_WEIGHTS_FILE} is missing "
            f"or damaged. Nothing was changed. Move the directory away to repeat the "
            f"run.",
            "run",
        )
    return NEEDS_PROFILE


# ── Containers ───────────────────────────────────────────────────────────────


def container_command(
    spec: RunSpec, name: str, provenance: Dict[str, Any], script: List[str]
) -> List[str]:
    """Build the ``docker compose run`` command for one container."""
    return [
        "docker",
        "compose",
        "-f",
        f"models/{spec.model_name}/docker-compose.yml",
        "run",
        "--rm",
        "-T",  # no terminal: the output is stored in a file
        "--name",
        name,
        "-e",
        f"BENCHMARK_PROVENANCE={json.dumps(provenance)}",
        spec.model_name,
        "python",
        *script,
    ]


def run_script(spec: RunSpec, settings: Settings) -> List[str]:
    """Return the script and arguments of the training and evaluation run."""
    return [
        "src/run_benchmark.py",
        "--dataset-id",
        spec.dataset_id,
        "--seed",
        str(spec.seed),
        "--n-train",
        str(spec.n_train),
        "--preprocessing-mode",
        spec.preprocessing_mode,
        "--threshold-strategy",
        spec.threshold_strategy,
        "--threshold-quantile-p",
        str(spec.threshold_quantile_p),
        "--splits-root",
        settings.splits_root,
        "--experiments-root",
        settings.experiments_root,
    ]


def profile_script(spec: RunSpec, settings: Settings) -> List[str]:
    """Return the module and arguments of the profiling step."""
    return [
        "-m",
        "shared.profile_detector",
        "--run-dir",
        spec.results_dir(settings.experiments_root).as_posix(),
        "--warmup",
        str(settings.warmup_iterations),
        "--iterations",
        str(settings.measured_iterations),
    ]


def run_monitored(
    command: List[str],
    name: str,
    monitor: Optional[GpuMonitor],
    settings: Settings,
    variables: Optional[Dict[str, str]] = None,
) -> None:
    """Run a container and watch the GPU until it ends.

    The container is stopped if a foreign compute process appears, if it exceeds the
    time limit or if the benchmark is interrupted. A container that does not use the
    GPU needs no ``monitor``. ``variables`` are added to those of the compose file.
    """
    env = {
        **os.environ,
        **(variables or {}),
        "BENCHMARK_SPLITS_ROOT": settings.splits_root,
        "BENCHMARK_EXPERIMENTS_ROOT": settings.experiments_root,
        "UID": str(os.getuid()),
        "GID": str(os.getgid()),
    }
    limit = settings.time_limit_s
    started = time.monotonic()
    log = open(settings.log_path, "ab") if settings.log_path else None
    process = None
    try:
        # In a session of its own, Ctrl+C reaches only this process, which then stops
        # the container in the same way as after any other error.
        process = subprocess.Popen(
            command,
            cwd=settings.repo_root,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log and subprocess.STDOUT,
            start_new_session=True,
        )
        while process.poll() is None:
            if monitor:
                monitor.sample()
            if limit and time.monotonic() - started > limit:
                raise RunFailedError(f"Container exceeded {limit / 3600:.1f} hours")
            try:
                process.wait(timeout=monitor.interval_s if monitor else 1)
            except subprocess.TimeoutExpired:
                pass
        if monitor:
            monitor.sample()
    except BaseException:
        stop_container(name, process)
        raise
    finally:
        if log:
            log.close()
    if process.returncode != 0:
        raise RunFailedError(f"Container exited with code {process.returncode}")


def watch_container(name: str, settings: Settings, interval_s: float) -> GpuMonitor:
    """Return a monitor that knows the processes of one container."""
    return GpuMonitor(
        display_limit_mb=settings.display_limit_mb,
        interval_s=interval_s,
        own_pids=lambda: container_pids(name),
    )


def set_aside(
    spec: RunSpec,
    settings: Settings,
    step: str,
    reason: BaseException,
    monitor: Optional[GpuMonitor] = None,
) -> None:
    """Record a failed step and move unfinished results out of the way."""
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    label = f"{stamp}_{spec.model_name}_{spec.dataset_id}_n{spec.n_train}_s{spec.seed}"
    target = settings.repo_root / settings.experiments_root / "_aborted" / label
    target.mkdir(parents=True)
    run_dir = settings.repo_root / spec.results_dir(settings.experiments_root)
    if step == "run" and run_dir.exists():
        run_dir.rename(target / "results")
    elif step == "profile" and (run_dir / PROFILE_FILE).exists():
        (run_dir / PROFILE_FILE).rename(target / PROFILE_FILE)
    record = {
        "run": asdict(spec),
        "step": step,
        "reason": f"{type(reason).__name__}: {reason}",
        "gpu_exclusivity": monitor.report() if monitor else None,
    }
    write_json(record, target / "aborted.json")
    logger.error("%s: %s failed, details in %s", spec, step, target)


def _execute(
    spec: RunSpec,
    settings: Settings,
    provenance: Dict[str, Any],
    weights: Dict[str, str],
    step: str,
) -> None:
    """Run one step (``run`` or ``profile``) of a run and check its output."""
    run_dir = settings.repo_root / spec.results_dir(settings.experiments_root)
    name = f"{CONTAINER_PREFIX}{spec.model_name}-{step}-{os.getpid()}"
    if step == "run":
        script, output = run_script(spec, settings), run_dir / RESULTS_FILE
        interval = settings.run_interval_s
    else:
        script, output = profile_script(spec, settings), run_dir / PROFILE_FILE
        interval = settings.profile_interval_s

    planned_code = provenance["fingerprint"]["code_sha256"]
    if code_fingerprint(settings.repo_root, spec.model_name) != planned_code:
        raise RunConflictError("The code changed while the benchmark was running")
    before = check_gpu_free(settings.display_limit_mb)
    monitor = watch_container(name, settings, interval)
    logger.info("%s: %s", spec, "training and evaluation" if step == "run" else step)
    try:
        command = container_command(spec, name, provenance, script)
        run_monitored(command, name, monitor, settings)
        if not output.exists():
            raise RunFailedError(f"The container did not create {output.name}")
        result = read_json(output)
        result["gpu_exclusivity"] = {
            **monitor.report(),
            "memory_used_before_mb": before.memory_used_mb,
        }
        if step == "run":
            result["pretrained_weights"] = weights
        write_json(result, output)
        _check_outputs(run_dir, settings, provenance["fingerprint"])
    except BaseException as error:
        set_aside(spec, settings, step, error, monitor)
        raise
    if not monitor.exclusive:
        logger.warning(
            "%s: the GPU was not verifiably free, see gpu_exclusivity in %s",
            spec,
            output,
        )


def _check_outputs(
    run_dir: Path, settings: Settings, fingerprint: Dict[str, str]
) -> None:
    """Check that the files of a run are complete and free of personal data."""
    run_state(run_dir, fingerprint)
    with open(run_dir / PREDICTIONS_FILE, newline="") as f:
        paths = [PurePosixPath(row["image_path"]) for row in csv.DictReader(f)]
    for path in paths:
        if path.parts[0] != settings.splits_root or ".." in path.parts:
            raise RunFailedError(f"Unexpected image path in predictions.csv: {path}")
    for file in (*run_dir.glob("*.json"), run_dir / PREDICTIONS_FILE):
        match = re.search(r"/(home|Users|root)/[^\s\"',]*", file.read_text())
        if match:
            raise RunFailedError(f"{file.name} contains a home directory: {match[0]}")


# ── Benchmark ────────────────────────────────────────────────────────────────


def plan(
    specs: List[RunSpec],
    settings: Settings,
    confirmed_splits: Optional[Dict[str, str]] = None,
) -> Dict[RunSpec, Dict[str, Any]]:
    """Create the splits and determine the state of every run.

    Raises an error before anything is started if existing splits or results do
    not match, if a split is not one of ``confirmed_splits`` (if given), if weights
    are missing, or if SimpleNet has not passed the comparison with the original.
    """
    git = git_state(settings.repo_root)
    if git["git_dirty"]:
        logger.warning("The code has uncommitted changes; results are marked dirty")
    models = {spec.model_name for spec in specs}
    if SIMPLENET in models:
        check_gate(settings.repo_root)
    code = {m: code_fingerprint(settings.repo_root, m) for m in models}
    images = {m: docker_image_id(settings.repo_root, m) for m in models}
    weights = {m: check_weights(settings.repo_root, m) for m in models}

    manifests: Dict[tuple, Dict[str, Any]] = {}
    planned = {}
    for spec in specs:
        split = (spec.dataset_id, spec.n_train, spec.seed)
        if split not in manifests:
            try:
                manifests[split] = create_split(
                    dataset_dir=settings.repo_root / DATASETS_ROOT / spec.dataset_id,
                    splits_root=settings.repo_root / settings.splits_root,
                    dataset_id=spec.dataset_id,
                    n_train=spec.n_train,
                    seed=spec.seed,
                    overwrite=settings.overwrite_splits,
                )
            except SplitExistsError as error:
                if confirmed_splits is None:
                    raise
                raise ReferenceDataError(str(error)) from error
            if confirmed_splits is not None:
                confirm_split(confirmed_splits, manifests[split])
        fingerprint = run_fingerprint(
            asdict(spec), manifests[split], code[spec.model_name]
        )
        run_dir = settings.repo_root / spec.results_dir(settings.experiments_root)
        planned[spec] = {
            "state": run_state(run_dir, fingerprint),
            "weights": weights[spec.model_name],
            "provenance": {
                **git,
                "docker_image_id": images[spec.model_name],
                "fingerprint": fingerprint,
            },
        }
    return planned


def _prepare(dataset_id: str, settings: Settings) -> Optional[Dict[str, str]]:
    """Check directories and data; return the confirmed splits if they are required."""
    check_output_root(settings.repo_root, settings.splits_root, "splits")
    experiments_dir = check_output_root(
        settings.repo_root, settings.experiments_root, "experiments"
    )
    confirmed = None
    if dataset_id in settings.reference_data_required:
        confirmed = confirm_dataset(settings.repo_root, dataset_id)
    dataset_dir = check_dataset_location(settings.repo_root, dataset_id)
    validate_dataset(dataset_dir, dataset_id=dataset_id)
    # Docker would create missing mount sources as root.
    experiments_dir.mkdir(parents=True, exist_ok=True)
    return confirmed


def _complete(spec: RunSpec, settings: Settings, entry: Dict[str, Any]) -> bool:
    """Execute the missing steps of a planned run; ``False`` if there are none."""
    if entry["state"] == FINISHED:
        logger.info("%s: finished with the same fingerprint, skipped", spec)
        return False
    for step in ("run", "profile") if entry["state"] == NEW else ("profile",):
        _execute(spec, settings, entry["provenance"], entry["weights"], step)
    return True


def run_single(spec: RunSpec, settings: Settings) -> bool:
    """Complete one run; return ``False`` if it was finished before.

    All errors are passed on. ``summary.json`` is not written, see :func:`aggregate`.
    """
    confirmed = _prepare(spec.dataset_id, settings)
    return _complete(spec, settings, plan([spec], settings, confirmed)[spec])


def run_benchmark(
    dataset_id: str,
    models: List[str],
    seeds: List[int],
    n_train_values: List[int],
    preprocessing_mode: str,
    threshold_strategy: str,
    threshold_quantile_p: float,
    settings: Settings,
) -> Dict[int, Dict[str, Dict[str, Any]]]:
    """Run all combinations and return ``{n_train: {model: summary}}``.

    If a run fails, the remaining seeds of that model are skipped and its entry
    contains ``error`` instead of a summary. A busy GPU ends the whole benchmark.
    Datasets in ``settings.reference_data_required`` are refused with
    ReferenceDataError unless their data are those of the original benchmark.
    SimpleNet is refused with SimpleNetGateError unless it has passed the comparison
    with the official code; among several models, only its entry contains ``refused``.
    """
    refused: Dict[str, Dict[str, Any]] = {}
    if SIMPLENET in models and len(models) > 1:
        try:
            check_gate(settings.repo_root)
        except SimpleNetGateError as error:
            logger.error("%s Other methods are run.", error)
            models = [model for model in models if model != SIMPLENET]
            refused[SIMPLENET] = {"model_name": SIMPLENET, "refused": str(error)}
    confirmed = _prepare(dataset_id, settings)

    specs = {
        (n_train, model): [
            RunSpec(
                model,
                dataset_id,
                seed,
                n_train,
                preprocessing_mode,
                threshold_strategy,
                threshold_quantile_p,
            )
            for seed in seeds
        ]
        for n_train in n_train_values
        for model in models
    }
    planned = plan(
        [spec for group in specs.values() for spec in group], settings, confirmed
    )
    for spec, entry in planned.items():
        logger.info("Planned: %s (%s)", spec, entry["state"])

    summaries: Dict[int, Dict[str, Dict[str, Any]]] = {}
    for (n_train, model), group in specs.items():
        results = summaries.setdefault(n_train, dict(refused))
        try:
            for spec in group:
                _complete(spec, settings, planned[spec])
        except RunFailedError as error:
            logger.error("Skipping the remaining seeds of %s", model)
            results[model] = {"model_name": model, "error": f"{spec}: {error}"}
            continue
        results[model] = aggregate(
            settings, dataset_id, model, seeds, n_train, preprocessing_mode
        )
    return summaries


def aggregate_profiles(run_dirs: List[Path]) -> Dict[str, Dict[str, Any]]:
    """Return mean and sample standard deviation of the profiles of all seeds.

    A value is "N/A" if it is missing for any seed.
    """
    paths = [run_dir / PROFILE_FILE for run_dir in run_dirs]
    profiles = [read_json(path) if path.exists() else {} for path in paths]
    result: Dict[str, Dict[str, Any]] = {"mean": {}, "std": {}}
    for name, keys in PROFILE_VALUES.items():
        values = profiles
        for key in keys:
            values = [(value or {}).get(key) for value in values]
        known = None not in values
        spread = stdev(values) if known and len(values) > 1 else 0.0
        result["mean"][name] = round(mean(values), 4) if known else "N/A"
        result["std"][name] = round(spread, 4) if known else "N/A"
    return result


def aggregate(
    settings: Settings,
    dataset_id: str,
    model_name: str,
    seeds: List[int],
    n_train: int,
    preprocessing_mode: str,
) -> Dict[str, Any]:
    """Aggregate the seeds of one model and write ``summary.json``."""
    root = check_output_root(
        settings.repo_root, settings.experiments_root, "experiments"
    )
    run_dirs = [
        get_results_dir(root, dataset_id, model_name, seed, preprocessing_mode, n_train)
        for seed in seeds
    ]
    for run_dir in run_dirs:  # names a damaged file, unlike the function below
        if (run_dir / RESULTS_FILE).exists():
            read_json(run_dir / RESULTS_FILE)
    summary = aggregate_seeds(
        experiments_root=root,
        dataset_id=dataset_id,
        model_name=model_name,
        seeds=seeds,
        preprocessing_mode=preprocessing_mode,
        n_train=n_train,
    )
    summary["profile"] = aggregate_profiles(run_dirs)
    save_summary(summary, run_dirs[0].parent / "summary.json")
    return summary
