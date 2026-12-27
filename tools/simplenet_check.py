#!/usr/bin/env python3
"""
Reference check and complete runs of SimpleNet (host side).

    python tools/simplenet_check.py official --data /path/to/mvtec_ad
    python tools/simplenet_check.py new      --data /path/to/mvtec_ad
    python tools/simplenet_check.py compare
    python tools/simplenet_check.py estimate
    python tools/simplenet_check.py run --dry-run
    python tools/simplenet_check.py run
    python tools/simplenet_check.py curve

``official`` runs the unmodified original code and ``new`` the implementation of the
benchmark: same data, seed and configuration (``run.sh``). ``compare`` checks the
criterion that was fixed before the runs. ``run`` starts the 42 benchmark runs of
SimpleNet and refuses to do so until the check has passed for the current code.
A dataset whose data are not confirmed (see tools/check_reference_data.py) is left out,
the others are run; the exit code is then 3.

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
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.gpu_guard import check_gpu_free
from benchmark.reference_data import ReferenceDataError, confirm_dataset
from benchmark.run import DATASET_REFUSED
from shared.dataset_registry import DATASET_CONFIGS
from shared.fingerprint import sha256_file, sha256_json
from tools.compare_results import find_runs

CONFIG = yaml.safe_load((REPO_ROOT / "benchmark" / "config.yaml").read_text())
SPLITS_ROOT = CONFIG["paths"]["splits_root"]
CHECK_DIR = REPO_ROOT / "reference_check"
OFFICIAL_DIR = REPO_ROOT / "third_party" / "simplenet_official"
MODEL_DIR = REPO_ROOT / "models" / "simplenet" / "src"

# Image AUROC of the paper (Table 1), for orientation only. Wood is also part of the
# benchmark, Screw and Pill are not.
CATEGORIES = {"wood": 1.000, "screw": 0.982, "pill": 0.990}
CRITERION = 0.01  # allowed difference of the AUROC after the last epoch
TESTS_PER_RUN = 40  # meta epochs
CURVE_SEED = 42


def model_digest() -> str:
    """Return one digest over the source files of the implementation."""
    files = sorted(MODEL_DIR.glob("*.py"))
    return sha256_json([[path.name, sha256_file(path)] for path in files])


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


def official_command(data: Path, category: str, output: Path) -> List[str]:
    """Build the command that runs the original code, mounted read-only."""
    volumes = (f"{OFFICIAL_DIR}:/official:ro", f"{data}:/data:ro", f"{output}:/results")
    return [
        *("docker", "run", "--rm", "--gpus", "all", "--shm-size", "8gb"),
        *("--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp"),
        *(part for volume in volumes for part in ("-v", volume)),
        *("-w", "/official", "simplenet-official"),
        *official_arguments(category),
    ]


def container_command(arguments: List[str], data: Path | None = None) -> List[str]:
    """Build the command for ``simplenet_container.py`` in the benchmark image."""
    volumes = [
        f"{REPO_ROOT / 'tools'}:/app/tools:ro",
        f"{CHECK_DIR}:/app/{CHECK_DIR.name}",
    ]
    if data:
        volumes.append(f"{data}:/data:ro")
    return [
        *("docker", "compose", "-f", "models/simplenet/docker-compose.yml"),
        *("run", "--rm", "-T"),  # no terminal, because the output is stored
        *(part for volume in volumes for part in ("-v", volume)),
        *("simplenet", "python", "tools/simplenet_container.py"),
        *arguments,
    ]


def execute(command: List[str], log: Path) -> None:
    """Run a container on a free GPU, show its output and keep it in a file."""
    check_gpu_free(CONFIG["gpu"]["display_limit_mb"])
    # Docker would create missing mount sources as root.
    for name in (SPLITS_ROOT, CONFIG["paths"]["experiments_root"]):
        (REPO_ROOT / name).mkdir(exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    print(shlex.join(command), flush=True)
    env = {**os.environ, "UID": str(os.getuid()), "GID": str(os.getgid())}
    with open(log, "w", encoding="utf-8") as f:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in process.stdout:
            f.write(line)
            progress_bar = re.search(r"it/s|s/it|\?it", line)
            if not progress_bar or "I-AUROC" in line:
                print(line, end="", flush=True)
    if process.wait() != 0:
        raise SystemExit(f"Container failed with exit code {process.returncode}: {log}")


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
    options = shlex.split((OFFICIAL_DIR / "run.sh").read_text().replace("\\\n", " "))
    seed, resize, size = (
        options[options.index(name) + 1]
        for name in ("--seed", "--resize", "--imagesize")
    )
    for category in args.category:
        directory = CHECK_DIR / args.command / category
        result = directory / "result.json"
        if result.exists():
            print(f"Finished already: {result.relative_to(REPO_ROOT)}")
            continue
        if args.command == "official":
            output = directory / "output"
            if output.exists():
                # The original code would load an old checkpoint and not train.
                print(f"{output} is left over from a failed run. Move it away first.")
                return 2
            output.mkdir(parents=True)
            execute(official_command(data, category, output), directory / "log.txt")
            auroc = parse_official_log((directory / "log.txt").read_text())
            commit = json.loads((OFFICIAL_DIR / "SOURCE.json").read_text())["commit"]
            _write(
                result,
                {
                    "category": category,
                    "seed": int(seed),
                    "resize": int(resize),
                    "image_size": int(size),
                    "official_commit": commit,
                    "arguments": official_arguments(category),
                    "epoch": [4 * (i + 1) for i in range(len(auroc))],
                    "auroc": auroc,
                },
            )
        else:
            target = f"{CHECK_DIR.name}/{directory.relative_to(CHECK_DIR)}/partial.json"
            arguments = ["mvtec", "--data", "/data", "--category", category]
            arguments += ["--seed", seed, "--resize", resize, "--image-size", size]
            execute(
                container_command([*arguments, "--output", target], data),
                directory / "log.txt",
            )
            value = json.loads((REPO_ROOT / target).read_text())
            (REPO_ROOT / target).unlink()
            _write(result, {**value, "model_sha256": model_digest()})
    return 0


def compare(args: argparse.Namespace) -> int:
    """Compare the AUROC after the last epoch and store the decision."""
    rows, problems = {}, []
    header = ("official", "new", "difference", "official max", "new max", "paper")
    print(f"{'category':<10}" + "".join(f"{title:>14}" for title in header))
    for category, paper in CATEGORIES.items():
        paths = [
            CHECK_DIR / kind / category / "result.json" for kind in ("official", "new")
        ]
        if not all(path.exists() for path in paths):
            problems.append(f"{category}: results are missing")
            continue
        official, new = (json.loads(path.read_text()) for path in paths)
        for name in ("seed", "resize", "image_size"):
            if official[name] != new[name]:
                problems.append(f"{category}: different {name}")
        for kind, result in (("official", official), ("new", new)):
            if len(result["auroc"]) != TESTS_PER_RUN:
                problems.append(f"{category}: {kind} run is not complete")
        if new["model_sha256"] != model_digest():
            problems.append(f"{category}: the implementation changed since the run")
        difference = new["auroc"][-1] - official["auroc"][-1]
        if not round(abs(difference), 6) <= CRITERION:
            problems.append(f"{category}: difference {difference:+.4f} is too large")
        rows[category] = {
            "official_last_epoch": official["auroc"][-1],
            "new_last_epoch": new["auroc"][-1],
            "difference": difference,
            "official_maximum": max(official["auroc"]),
            "new_maximum": max(new["auroc"]),
            "paper": paper,
        }
        values = rows[category].values()
        print(f"{category:<10}" + "".join(f"{value:>14.4f}" for value in values))
    print(
        "\nofficial, new: after the last epoch. The maximum over all tests is what the "
        "original code\nreports; it is selected with test data. Paper: for orientation."
    )
    for problem in problems:
        print(f"  PROBLEM {problem}")
    passed = not problems
    decision = "PASSED" if passed else "NOT MET"
    print(f"\nCriterion (difference up to {CRITERION}): {decision}")
    summary = {
        "passed": passed,
        "criterion": CRITERION,
        "model_sha256": model_digest(),
        "problems": problems,
        "categories": rows,
    }
    _write(CHECK_DIR / "summary.json", summary)
    return 0 if passed else 1


def gate_problem() -> str | None:
    """Return why the benchmark runs must not start, or ``None``."""
    path = CHECK_DIR / "summary.json"
    if not path.exists():
        return "the comparison with the official code has not been done"
    summary = json.loads(path.read_text())
    if not summary["passed"]:
        return "the comparison with the official code has not met the criterion"
    if summary["model_sha256"] != model_digest():
        return "the implementation changed since the comparison"
    return None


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


def benchmark_command(dataset: str, n_train: int, seeds: List[int]) -> List[str]:
    return [
        *(sys.executable, "benchmark/run.py", "--dataset", dataset),
        *("--model", "simplenet", "--n-train-ok", str(n_train)),
        *("--seeds", *map(str, seeds)),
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
        command = benchmark_command(dataset, n_train, seeds)
        print("\n" + shlex.join(command), flush=True)
        code = subprocess.run(command, cwd=REPO_ROOT).returncode
        if code == DATASET_REFUSED:
            refused[dataset] = "refused by benchmark/run.py, see the message above"
        elif code != 0:
            print("Stopped. Solve the problem and start the same command again.")
            return code
    for dataset, reason in refused.items():
        print(f"\nNOT RUN: {dataset}. {reason}\nAll other runs are finished.")
    return DATASET_REFUSED if refused else 0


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
            command = container_command(["time", *arguments, "--output", target])
            execute(command, path.with_suffix(".txt"))
        times[dataset] = json.loads(path.read_text())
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
            command = container_command(["curve", *arguments, "--output", target])
            execute(command, path.with_suffix(".txt"))
        values = json.loads(path.read_text())["auroc"]
        run = (dataset, "simplenet", "baseline", n_train, CURVE_SEED)
        result = json.loads(finished[run].read_text())["metrics"]["auroc"]
        print(
            f"{dataset:<8} benchmark {result:.4f}, repeated: last epoch "
            f"{values[-1]:.4f}, maximum {max(values):.4f} (selected with test data)"
        )
    return 0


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
    for function in (compare, estimate, curve):
        commands.add_parser(function.__name__).set_defaults(function=function)
    command = commands.add_parser("run")
    command.add_argument("--dry-run", action="store_true", help="only list the runs")
    command.set_defaults(function=run_all)
    args = parser.parse_args(argv)
    return args.function(args)


if __name__ == "__main__":
    sys.exit(main())
