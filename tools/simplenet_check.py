#!/usr/bin/env python3
"""
Reference check and complete runs of SimpleNet (host side).

    python tools/simplenet_check.py gpu-tests
    python tools/simplenet_check.py official --data /path/to/mvtec_ad
    python tools/simplenet_check.py new      --data /path/to/mvtec_ad
    python tools/simplenet_check.py compare
    python tools/simplenet_check.py official --repeat --category wood --data ...
    python tools/simplenet_check.py estimate
    python tools/simplenet_check.py run --dry-run
    python tools/simplenet_check.py run
    python tools/simplenet_check.py curve

``gpu-tests`` runs tests/test_simplenet_official.py in the container. ``official`` runs
the unmodified original code and ``new`` the implementation of the benchmark: same data,
seed and configuration (``run.sh``). ``compare`` decides by rules that were fixed before
the runs:

- The tests on the GPU have passed.
- In every category, the AUROC after the last epoch differs by at most 0.01.
- If a category exceeds this, the original code is run once more with the same seed
  (``official --repeat``). The category passes with a note if the two original runs
  differ from each other by at least as much as the new implementation from the first
  one. Otherwise it fails.

Only after a passed comparison does the benchmark start any run of SimpleNet
(``benchmark/simplenet_gate.py``). ``run`` starts the 42 runs one after the other. A
dataset whose data are not confirmed (see tools/check_reference_data.py) is left out,
the others are run; the exit code is then 3. ``tools/brno.py run`` does all this
unattended.

Everything except the benchmark runs is stored in ``reference_check/``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark import simplenet_gate
from benchmark.containers import handle_stop_signals
from benchmark.files import DamagedFileError, read_json
from benchmark.gpu_guard import GpuBusyError, GpuQueryError, check_gpu_free
from benchmark.orchestrator import (
    RunFailedError,
    Settings,
    run_monitored,
    watch_container,
)
from benchmark.reference_data import ReferenceDataError, confirm_dataset
from benchmark.run import REFUSED
from benchmark.weights import TORCH_CACHE, WeightsError, check_weights
from shared.dataset_registry import DATASET_CONFIGS
from tools.compare_results import find_runs
from tools.model_weights import PYTEST_DIR, default_settings
from tools.tool_containers import compose_command, container_name, prepare_mounts

CONFIG = yaml.safe_load((REPO_ROOT / "benchmark" / "config.yaml").read_text())
SPLITS_ROOT = CONFIG["paths"]["splits_root"]
CHECK_DIR = REPO_ROOT / simplenet_gate.CHECK_DIR
OFFICIAL_DIR = REPO_ROOT / "third_party" / "simplenet_official"
OFFICIAL_IMAGE = "simplenet-official"

# Image AUROC of the paper (Table 1), for orientation only. Wood is also part of the
# benchmark, Screw and Pill are not.
CATEGORIES = {"wood": 1.000, "screw": 0.982, "pill": 0.990}
CRITERION = 0.01  # allowed difference of the AUROC after the last epoch
TESTS_PER_RUN = 40  # meta epochs
CURVE_SEED = 42


def model_digest() -> str:
    """Return one digest over the source files of the implementation."""
    return simplenet_gate.model_digest(REPO_ROOT)


def _write(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {path.relative_to(REPO_ROOT)}")


# ── Containers ───────────────────────────────────────────────────────────────


def official_arguments(category: str) -> List[str]:
    """Return the arguments of ``run.sh`` with other paths, GPU and category."""
    text = (OFFICIAL_DIR / "run.sh").read_text().replace("\\\n", " ")
    command = text[text.index("python3 main.py") :]
    command = command.replace('"${dataset_flags[@]}"', f"-d {category}")
    command = command.replace("$datapath", "/data")
    arguments = shlex.split(command)
    for option, value in (("--gpu", "0"), ("--results_path", "/results")):
        arguments[arguments.index(option) + 1] = value
    return arguments


def official_command(data: Path, category: str, output: Path, name: str) -> List[str]:
    """Build the command that runs the original code, mounted read-only."""
    volumes = (
        f"{OFFICIAL_DIR}:/official:ro",
        f"{data}:/data:ro",
        f"{output}:/results",
        f"{REPO_ROOT / TORCH_CACHE}:/cache/torch:ro",
    )
    return [
        *("docker", "run", "--rm", "--name", name, "--network", "none"),
        *("--gpus", "all", "--shm-size", "8gb"),
        *("--user", f"{os.getuid()}:{os.getgid()}"),
        *("-e", "HOME=/tmp", "-e", "TORCH_HOME=/cache/torch"),
        *(part for volume in volumes for part in ("-v", volume)),
        *("-w", "/official", OFFICIAL_IMAGE),
        *official_arguments(category),
    ]


def container_command(
    arguments: List[str], name: str, data: Path | None = None
) -> List[str]:
    """Build the command for ``simplenet_container.py`` in the benchmark image."""
    volumes = [f"{CHECK_DIR}:/app/{CHECK_DIR.name}"]
    if data:
        volumes.append(f"{data}:/data:ro")
    arguments = ["tools/simplenet_container.py", *arguments]
    return compose_command("simplenet", name, arguments, volumes)


def gpu_tests_command(name: str) -> List[str]:
    """Build the command for the tests; pytest comes from the cache."""
    volumes = [f"{REPO_ROOT}:/repo:ro", f"{REPO_ROOT / PYTEST_DIR}:/pytest:ro"]
    arguments = ["-m", "pytest", "-q", "-s", "-p", "no:cacheprovider"]
    arguments += ["tests/test_simplenet_official.py"]
    command = compose_command("simplenet", name, arguments, volumes)
    variables = ("SIMPLENET_TEST_DEVICE=cuda", "PYTHONPATH=/pytest")
    options = ["-w", "/repo", *(p for value in variables for p in ("-e", value))]
    position = command.index("--name")
    return [*command[:position], *options, *command[position:]]


def execute(command: List[str], name: str, log: Path, settings: Settings) -> None:
    """Run a container on a free GPU and keep its output in a file."""
    check_weights(REPO_ROOT, "simplenet")
    check_gpu_free(settings.display_limit_mb)
    prepare_mounts(settings)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.unlink(missing_ok=True)
    print(shlex.join(command), flush=True)
    print(f"Output: {log.relative_to(REPO_ROOT)}", flush=True)
    monitor = watch_container(name, settings, CONFIG["gpu"]["run_interval_s"])
    run_monitored(command, name, monitor, replace(settings, log_path=log))


# ── Comparison with the original code ────────────────────────────────────────


def parse_official_log(text: str) -> List[float]:
    """Return the image AUROC after every meta epoch (four epochs)."""
    pattern = r"----- (\d+) I-AUROC:([\d.]+)\(MAX:"
    found = [(int(i), float(auroc)) for i, auroc in re.findall(pattern, text)]
    if [i for i, _ in found] != list(range(len(found))) or not found:
        raise ValueError("The log does not contain a complete series of tests")
    return [auroc for _, auroc in found]


def _missing_data(data: Path, categories: List[str]) -> List[str]:
    parts = ("train/good", "test/good", "ground_truth")
    paths = [data / category / part for category in categories for part in parts]
    return [str(path) for path in paths if not path.is_dir()]


def _official_options() -> Dict[str, str]:
    options = shlex.split((OFFICIAL_DIR / "run.sh").read_text().replace("\\\n", " "))
    names = {"seed": "--seed", "resize": "--resize", "image_size": "--imagesize"}
    return {name: options[options.index(o) + 1] for name, o in names.items()}


def _set_aside(path: Path) -> None:
    """Move the output of an interrupted run away; it is not deleted."""
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
        name = "_".join(path.relative_to(CHECK_DIR).parts)
        target = CHECK_DIR / "_aborted" / f"{stamp}_{name}"
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
        print(f"Interrupted run moved to {target.relative_to(REPO_ROOT)}")


def run_category(kind: str, category: str, data: Path, settings: Settings) -> bool:
    """Run ``official``, ``official_repeat`` or ``new`` for one category.

    Returns ``False`` if the result exists already. All errors are passed on.
    """
    directory = CHECK_DIR / kind / category
    result, log = directory / "result.json", directory / "log.txt"
    if result.exists():
        try:
            read_json(result)
        except DamagedFileError:
            _set_aside(result)
        else:
            print(f"Finished already: {result.relative_to(REPO_ROOT)}")
            return False
    options = _official_options()
    name = container_name("simplenet", kind.replace("_", "-"), category)
    if kind == "new":
        partial = directory / "partial.json"
        partial.unlink(missing_ok=True)
        arguments = ["mvtec", "--data", "/data", "--category", category]
        for option, value in options.items():
            arguments += [f"--{option.replace('_', '-')}", value]
        target = f"{CHECK_DIR.name}/{partial.relative_to(CHECK_DIR)}"
        command = container_command([*arguments, "--output", target], name, data)
        execute(command, name, log, settings)
        value = read_json(partial)
        _write(result, {**value, "model_sha256": model_digest()})
        partial.unlink()
        return True
    # The original code would load an old checkpoint and not train.
    output = directory / "output"
    _set_aside(output)
    output.mkdir(parents=True)
    execute(official_command(data, category, output, name), name, log, settings)
    auroc = parse_official_log(log.read_text(errors="replace"))
    value = {
        "category": category,
        **{name: int(option) for name, option in options.items()},
        "official_commit": read_json(OFFICIAL_DIR / "SOURCE.json")["commit"],
        "arguments": official_arguments(category),
        "epoch": [4 * (i + 1) for i in range(len(auroc))],
        "auroc": auroc,
    }
    _write(result, value)
    return True


def run_reference(args: argparse.Namespace) -> int:
    """Run ``official`` or ``new`` for all categories; finished ones are kept."""
    data = args.data.resolve()
    missing = _missing_data(data, args.category)
    if missing:
        print(
            "MVTec AD in its original structure is needed. Missing:",
            *missing,
            sep="\n  ",
        )
        return 2
    kind = "official_repeat" if getattr(args, "repeat", False) else args.command
    for category in args.category:
        run_category(kind, category, data, _settings(args))
    return 0


def run_gpu_tests(settings: Settings) -> bool:
    """Run the comparison tests on the GPU and store the outcome."""
    log = CHECK_DIR / "gpu_tests.txt"
    name = container_name("simplenet", "tests")
    result = {"passed": True, "model_sha256": model_digest()}
    try:
        execute(gpu_tests_command(name), name, log, settings)
    except RunFailedError as error:
        text = log.read_text(errors="replace") if log.exists() else ""
        # Only a failed test is an outcome; everything else can be repeated.
        if not re.search(r"\d+ failed", text):
            raise
        result.update({"passed": False, "error": str(error)})
    text = log.read_text(errors="replace")
    result["summary"] = text.strip().splitlines()[-1]
    # A dot of pytest can precede or follow the text on the same line.
    result["measured"] = re.findall(r"\[measured\] (.*?)\.*$", text, re.MULTILINE)
    _write(CHECK_DIR / "gpu_tests.json", result)
    return result["passed"]


def gpu_tests(args: argparse.Namespace) -> int:
    passed = run_gpu_tests(_settings(args))
    print("GPU tests: " + ("passed" if passed else "FAILED"))
    return 0 if passed else 1


def gpu_tests_problem() -> Optional[str]:
    path = CHECK_DIR / "gpu_tests.json"
    if not path.exists():
        return "the tests on the GPU have not been run"
    result = read_json(path)
    if result["model_sha256"] != model_digest():
        return "the implementation changed since the tests on the GPU"
    return None if result["passed"] else "the tests on the GPU have failed"


def _load_series(kind: str, category: str) -> Optional[Dict[str, Any]]:
    path = CHECK_DIR / kind / category / "result.json"
    return read_json(path) if path.exists() else None


def judge(official: float, new: float, repeat: Optional[float]) -> Dict[str, Any]:
    """Apply the rules for one category to the AUROC after the last epoch.

    ``repeat`` is the second run of the original code, if there is one. It is used only
    if the criterion is not met.
    """
    difference = new - official
    size = round(abs(difference), 6)
    values = {"passed": size <= CRITERION, "note": None, "difference": difference}
    values["official_repeat_difference"] = None
    if values["passed"] or size != size:  # NaN never passes
        return values
    if repeat is None:
        return {**values, "note": "the original code has to be repeated"}
    spread = repeat - official
    values["official_repeat_difference"] = spread
    if round(abs(spread), 6) >= size:
        return {
            **values,
            "passed": True,
            "note": "difference within the spread of the original",
        }
    return {**values, "note": "difference larger than the spread of the original"}


def evaluate() -> Dict[str, Any]:
    """Compare all categories and return the content of ``summary.json``."""
    rows: Dict[str, Dict[str, Any]] = {}
    problems, repeat_needed = [], []
    tests_problem = gpu_tests_problem()
    if tests_problem:
        problems.append(tests_problem)
    for category, paper in CATEGORIES.items():
        official, new, repeat = (
            _load_series(kind, category)
            for kind in ("official", "new", "official_repeat")
        )
        if official is None or new is None:
            problems.append(f"{category}: results are missing")
            continue
        series = {"official": official, "new": new, "repeated official": repeat}
        invalid = []
        for kind, result in series.items():
            if result is None:
                continue
            invalid += [
                f"{category}: different {name}"
                for name in ("seed", "resize", "image_size")
                if official[name] != result[name]
            ]
            if len(result["auroc"]) != TESTS_PER_RUN:
                invalid.append(f"{category}: {kind} run is not complete")
        if new["model_sha256"] != model_digest():
            invalid.append(f"{category}: the implementation changed since the run")
        problems += invalid
        last = {k: r["auroc"][-1] if r else None for k, r in series.items()}
        verdict = judge(last["official"], last["new"], last["repeated official"])
        if not verdict["passed"]:
            text = f"{category}: difference {verdict['difference']:+.4f} is too large"
            problems.append(f"{text}; {verdict['note']}" if verdict["note"] else text)
            if repeat is None and verdict["note"] and not invalid:
                repeat_needed.append(category)
        rows[category] = {
            "official_last_epoch": last["official"],
            "new_last_epoch": last["new"],
            "official_repeat_last_epoch": last["repeated official"],
            **verdict,
            "official_maximum": max(official["auroc"]),
            "new_maximum": max(new["auroc"]),
            "paper": paper,
        }
    return {
        "passed": not problems,
        "criterion": CRITERION,
        "rule_for_larger_differences": "passes if two runs of the original code with "
        "the same seed differ by at least as much",
        "model_sha256": model_digest(),
        "problems": problems,
        "repeat_needed": repeat_needed,
        "categories": rows,
    }


def compare(args: argparse.Namespace) -> int:
    """Compare the AUROC after the last epoch and store the decision."""
    summary = evaluate()
    columns = {
        "official": "official_last_epoch",
        "new": "new_last_epoch",
        "difference": "difference",
        "repeated": "official_repeat_last_epoch",
        "official max": "official_maximum",
        "new max": "new_maximum",
        "paper": "paper",
    }
    print(f"{'category':<10}" + "".join(f"{title:>13}" for title in columns))
    for category, row in summary["categories"].items():
        cells = ("-" if row[k] is None else f"{row[k]:.4f}" for k in columns.values())
        print(f"{category:<10}" + "".join(f"{cell:>13}" for cell in cells))
    print(
        "\nofficial, new, repeated: after the last epoch. The maximum over all tests "
        "is what\nthe original code reports; it is selected with test data. Paper: for "
        "orientation."
    )
    for category, row in summary["categories"].items():
        if row["passed"] and row["note"]:
            print(f"  NOTE {category}: {row['note']}")
    for problem in summary["problems"]:
        print(f"  PROBLEM {problem}")
    decision = "PASSED" if summary["passed"] else "NOT MET"
    print(f"\nCriterion (difference up to {CRITERION}): {decision}")
    if summary["repeat_needed"]:
        categories = " ".join(summary["repeat_needed"])
        print(f"Next: official --repeat --category {categories}, then compare again.")
    _write(CHECK_DIR / "summary.json", summary)
    return 0 if summary["passed"] else 1


def gate_problem() -> str | None:
    """Return why the benchmark runs must not start, or ``None``."""
    return simplenet_gate.gate_problem(REPO_ROOT)


# ── Smoke test ───────────────────────────────────────────────────────────────


def smoke(settings: Settings, n_train: int) -> Dict[str, Any]:
    """Train two epochs on Bottle, reload the detector and return the measurements."""
    path = CHECK_DIR / "smoke" / "simplenet.json"
    path.unlink(missing_ok=True)
    name = container_name("simplenet", "smoke")
    target = f"{CHECK_DIR.name}/{path.relative_to(CHECK_DIR)}"
    arguments = ["smoke", *_split_arguments("bottle", n_train), "--epochs", "2"]
    command = container_command([*arguments, "--output", target], name)
    execute(command, name, path.with_suffix(".txt"), settings)
    return read_json(path)


# ── Benchmark runs ───────────────────────────────────────────────────────────


def planned_runs() -> Dict[Tuple[str, int], List[int]]:
    """Return ``{(dataset, n_train): seeds}`` of all SimpleNet reference results.

    Main runs come first, so a problem shows up before the few-shot study.
    """
    groups: Dict[Tuple[str, int], List[int]] = {}
    for dataset, model, mode, n_train, seed in find_runs(REPO_ROOT / "experiments"):
        if model == "simplenet" and mode == "baseline":
            groups.setdefault((dataset, n_train), []).append(seed)

    def order(group: Tuple[str, int]) -> Tuple[bool, str, int]:
        dataset, n_train = group
        return n_train != DATASET_CONFIGS[dataset].main_train_ok, dataset, n_train

    return {
        group: sorted(groups[group], key=CONFIG["seeds"].index)
        for group in sorted(groups, key=order)
    }


def benchmark_command(
    dataset: str, n_train: int, seeds: List[int], display_limit_mb: float
) -> List[str]:
    return [
        *(sys.executable, "benchmark/run.py", "--dataset", dataset),
        *("--model", "simplenet", "--n-train-ok", str(n_train)),
        *("--seeds", *map(str, seeds)),
        *("--gpu-display-limit-mb", f"{display_limit_mb:g}"),
    ]


def refused_datasets() -> Dict[str, str]:
    """Return the planned datasets that must not be run and the reasons."""
    refused = {}
    for dataset in dict.fromkeys(dataset for dataset, _ in planned_runs()):
        if dataset in CONFIG["reference_data_required"]:
            try:
                confirm_dataset(REPO_ROOT, dataset)
            except ReferenceDataError as error:
                refused[dataset] = str(error)
    return refused


def run_all(args: argparse.Namespace) -> int:
    groups = planned_runs()
    for (dataset, n_train), seeds in groups.items():
        print(f"{dataset:<8} n_train={n_train:<4} seeds {seeds}")
    print(f"{sum(map(len, groups.values()))} runs")
    problem = gate_problem()
    if problem:
        print(f"\nThe runs are not started: {problem}.")
    refused = refused_datasets()
    for dataset, reason in refused.items():
        print(f"\nWithout {dataset}: {reason}")
    if args.dry_run or problem:
        return 0 if args.dry_run else 2
    for (dataset, n_train), seeds in groups.items():
        if dataset in refused:
            continue
        limit = _settings(args).display_limit_mb
        command = benchmark_command(dataset, n_train, seeds, limit)
        print("\n" + shlex.join(command), flush=True)
        code = subprocess.run(command, cwd=REPO_ROOT).returncode
        if code == REFUSED:
            refused[dataset] = "refused by benchmark/run.py, see the message above"
        elif code != 0:
            print("Stopped. Solve the problem and start the same command again.")
            return code
    for dataset, reason in refused.items():
        print(f"\nNOT RUN: {dataset}. {reason}\nAll other runs are finished.")
    return REFUSED if refused else 0


def _main_sizes(refused: Iterable[str]) -> Dict[str, int]:
    """Return the training size of the main run of every dataset to be run."""
    datasets = dict.fromkeys(dataset for dataset, _ in planned_runs())
    return {
        dataset: DATASET_CONFIGS[dataset].main_train_ok
        for dataset in datasets
        if dataset not in refused
    }


def _split_arguments(dataset: str, n_train: int) -> List[str]:
    """Create the split if necessary and return the arguments that select it."""
    from shared.split_manager import create_split

    source = REPO_ROOT / "datasets" / dataset
    create_split(source, REPO_ROOT / SPLITS_ROOT, dataset, n_train, CURVE_SEED)
    arguments = ["--dataset-id", dataset, "--n-train", str(n_train)]
    return [*arguments, "--seed", str(CURVE_SEED), "--splits-root", SPLITS_ROOT]


def total_hours(times: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    """Estimate the training time of all runs; it grows with the number of images."""
    hours: Dict[str, float] = {}
    for (dataset, n_train), seeds in planned_runs().items():
        if dataset not in times:
            continue
        entry = times[dataset]
        seconds = entry["epoch_s"] * n_train / entry["n_train"] * entry["epochs"]
        hours[dataset] = hours.get(dataset, 0.0) + len(seeds) * seconds / 3600
    return hours


def estimate(args: argparse.Namespace) -> int:
    times, refused = {}, refused_datasets()
    for dataset, n_train in _main_sizes(refused).items():
        path = CHECK_DIR / "epoch_times" / f"{dataset}.json"
        if not path.exists():
            arguments = _split_arguments(dataset, n_train)
            target = path.relative_to(REPO_ROOT).as_posix()
            name = container_name("simplenet", "time", dataset)
            command = container_command(["time", *arguments, "--output", target], name)
            execute(command, name, path.with_suffix(".txt"), _settings(args))
        times[dataset] = read_json(path)
    hours = total_hours(times)
    for dataset, value in hours.items():
        print(
            f"{dataset:<8} {times[dataset]['epoch_s']:8.1f} s per epoch {value:8.1f} h"
        )
    count = sum(len(seeds) for (d, _), seeds in planned_runs().items() if d in times)
    print(f"All {count} runs: {sum(hours.values()):.1f} h")
    for dataset, reason in refused.items():
        print(f"Without {dataset}: {reason}")
    print("Training only; scoring and profiling take a few additional minutes per run.")
    return 0


def curve(args: argparse.Namespace) -> int:
    """Show the AUROC during the training, after all runs are finished."""
    refused = refused_datasets()
    finished = find_runs(REPO_ROOT / CONFIG["paths"]["experiments_root"])
    missing = [
        (dataset, n_train, seed)
        for (dataset, n_train), seeds in planned_runs().items()
        for seed in seeds
        if dataset not in refused
        and (dataset, "simplenet", "baseline", n_train, seed) not in finished
    ]
    if missing:
        print(f"Not started: {len(missing)} benchmark runs are not finished, e.g.")
        print(missing[0])
        return 2
    for dataset, n_train in _main_sizes(refused).items():
        path = CHECK_DIR / "epoch_curves" / f"{dataset}.json"
        if not path.exists():
            arguments = _split_arguments(dataset, n_train)
            target = path.relative_to(REPO_ROOT).as_posix()
            name = container_name("simplenet", "curve", dataset)
            command = container_command(["curve", *arguments, "--output", target], name)
            execute(command, name, path.with_suffix(".txt"), _settings(args))
        values = read_json(path)["auroc"]
        run = (dataset, "simplenet", "baseline", n_train, CURVE_SEED)
        result = read_json(finished[run])["metrics"]["auroc"]
        print(
            f"{dataset:<8} benchmark {result:.4f}, repeated: last epoch "
            f"{values[-1]:.4f}, maximum {max(values):.4f} (selected with test data)"
        )
    return 0


def _settings(args: argparse.Namespace) -> Settings:
    limit = args.gpu_display_limit_mb
    settings = replace(default_settings(), time_limit_s=None)
    return settings if limit is None else replace(settings, display_limit_mb=limit)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reference check and runs of SimpleNet",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("official", "new"):
        command = commands.add_parser(name)
        command.add_argument("--data", type=Path, required=True)
        choices = list(CATEGORIES)
        command.add_argument("--category", nargs="+", choices=choices, default=choices)
        command.set_defaults(function=run_reference)
        if name == "official":
            command.add_argument(
                "--repeat", action="store_true", help="second run with the same seed"
            )
    for name, function in (
        ("gpu-tests", gpu_tests),
        ("compare", compare),
        ("estimate", estimate),
        ("curve", curve),
        ("run", run_all),
    ):
        commands.add_parser(name).set_defaults(function=function)
    commands.choices["run"].add_argument(
        "--dry-run", action="store_true", help="only list the runs"
    )
    for command in commands.choices.values():
        command.add_argument(
            "--gpu-display-limit-mb",
            type=float,
            help="GPU memory allowed for graphics processes in total",
        )
    args = parser.parse_args(argv)
    try:
        return args.function(args)
    except (GpuBusyError, GpuQueryError, RunFailedError, WeightsError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    handle_stop_signals()
    sys.exit(main())
