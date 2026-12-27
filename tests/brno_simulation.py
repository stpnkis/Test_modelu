#!/usr/bin/env python3
"""Simulation of tools/brno.py without Docker, GPU, weights and datasets.

:func:`create_template` builds a clone of the repository with the working tree of this
one, synthetic datasets with the real numbers of images, the original checkout made by
the original split code, and MVTec AD directories. The commands ``docker`` and
``nvidia-smi`` are replaced by fake_docker.py and fake_nvidia_smi.py.

Started as a script inside the clone, this file runs tools/brno.py with other values for
waiting times, free disk space and the digests of the weights. ``BRNO_SIMULATION`` is a
JSON object that can also limit the plan to some models, datasets and seeds.

To look at the output of a complete simulation (a few minutes):

    python tests/brno_simulation.py --create /tmp/simulation
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from collections import namedtuple
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

MVTEC = {"wood": (247, 19, 60), "screw": (320, 41, 119), "pill": (267, 26, 141)}


# ── Used by the stand-in for docker ──────────────────────────────────────────


def fake_weights(model: str) -> Tuple[Path, bytes]:
    """Return path and content of the file that replaces the weights of a model."""
    from benchmark.weights import CACHE_DIR, WEIGHTS

    pattern = WEIGHTS[model].pattern.replace("*", "main")
    return Path(CACHE_DIR, pattern), WEIGHTS[model].name.encode()


def image_versions(container: str) -> Dict[str, str]:
    """Return the versions that preflight expects in the image of a container."""
    from tools.unattended.preflight import expected_versions

    name = container.removeprefix("benchmark-").rsplit("-", 2)[0]
    return expected_versions(name)


# ── Creation ─────────────────────────────────────────────────────────────────


def _git(repo: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    command = ["git", *identity, *arguments]
    result = subprocess.run(command, cwd=repo, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"git {arguments[0]}: {result.stderr}")
    return result.stdout


def _clone(target: Path) -> None:
    """Clone the repository and commit the current working tree."""
    _git(REPO_ROOT, "clone", "-q", "--shared", str(REPO_ROOT), str(target))
    listed = _git(REPO_ROOT, "ls-files", "-z", "-co", "--exclude-standard")
    current = {name for name in listed.split("\0") if (REPO_ROOT / name).is_file()}
    for name in set(_git(target, "ls-files", "-z").split("\0")) - current - {""}:
        (target / name).unlink()
    for name in current - {""}:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO_ROOT / name, target / name)
    _git(target, "add", "-A")
    if _git(target, "status", "--porcelain"):
        _git(target, "commit", "-q", "-m", "working tree")


def _write_images(root: Path, names: List[str], value: int = 255) -> None:
    """Write small images with different content."""
    from io import BytesIO

    from PIL import Image

    buffer = BytesIO()
    Image.new("L", (3, 2), value).save(buffer, "PNG")
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            buffer.getvalue() + str(path.relative_to(root.parent)).encode()
        )


def _create_original(root: Path) -> None:
    """Create datasets, splits and predictions of the first benchmark."""
    from shared.dataset_registry import DATASET_CONFIGS
    from tests.test_split_reference import OK_NAMES, _nok_names, load_reference
    from tools.compare_results import find_runs

    create_split = load_reference()["split_manager"].create_split
    for dataset, config in DATASET_CONFIGS.items():
        nok, masks = _nok_names(config)
        names = [*OK_NAMES[dataset](config), *nok, *masks]
        _write_images(root / "datasets" / dataset / config.data_subdir, names)
    for dataset, model, mode, n_train, seed in find_runs(REPO_ROOT / "experiments"):
        split = root / "splits" / dataset / f"seed{seed}" / f"n{n_train}"
        if not split.exists():
            source = root / "datasets" / dataset
            create_split(source, root / "splits", dataset, n_train, seed)
        run = root / "experiments" / dataset / model / f"mode={mode}"
        run = run / f"n_train={n_train}" / f"seed={seed}"
        run.mkdir(parents=True)
        with open(run / "predictions.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "score", "label", "prediction"])
            for path in sorted((split / "test").glob("*ok/*")):
                writer.writerow([path.relative_to(root), 0.5, 0, 0])


def _create_mvtec(root: Path) -> None:
    for category, (train, good, defects) in MVTEC.items():
        names = [f"train/good/{i:03d}.png" for i in range(train)]
        names += [f"test/good/{i:03d}.png" for i in range(good)]
        names += [f"test/scratch/{i:03d}.png" for i in range(defects)]
        names += [f"ground_truth/scratch/{i:03d}_mask.png" for i in range(defects)]
        _write_images(root / category, names)


def create_template(root: Path) -> None:
    """Create everything that is there before the first command in Brno."""
    root.mkdir(parents=True, exist_ok=True)
    _clone(root / "repo")
    _create_original(root / "original")
    shutil.copytree(root / "original" / "datasets", root / "repo" / "datasets")
    _create_mvtec(root / "mvtec")
    (root / "state").mkdir()
    (root / "bin").mkdir()
    for name, script in (("docker", "docker"), ("nvidia-smi", "nvidia_smi")):
        path = REPO_ROOT / "tests" / f"fake_{script}.py"
        command = root / "bin" / name
        python = f'"{sys.executable}"'
        # Only a container needs other packages; without them, Python starts faster.
        command.write_text(
            f'#!/bin/sh\ncase " $* " in *" run "*) o= ;; *) o=-S ;; esac\n'
            f'exec {python} $o "{path}" "$@"\n'
        )
        command.chmod(0o755)


# ── Execution ────────────────────────────────────────────────────────────────


class Simulation:
    """A copy of the template in which the commands of tools/brno.py are executed."""

    def __init__(self, root: Path, **options: Any) -> None:
        self.root, self.options = root, options
        self.repo, self.state = root / "repo", root / "state"
        self.started: List[subprocess.Popen] = []

    def arguments(self, *arguments: str) -> Dict[str, Any]:
        """Return the arguments for ``subprocess``."""
        script = self.repo / "tests" / "brno_simulation.py"
        env = {
            **{k: v for k, v in os.environ.items() if k != "PYTHONDONTWRITEBYTECODE"},
            "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(self.repo),
            "FAKE_DOCKER_STATE": str(self.state),
            "FAKE_DOCKER_MODE": "simulation",
            "BRNO_SIMULATION": json.dumps(self.options),
        }
        return {
            "args": [sys.executable, str(script), *arguments],
            "cwd": self.repo,
            "env": env,
            "text": True,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.STDOUT,
        }

    def call(self, *arguments: str, timeout: float = 600) -> Tuple[int, str]:
        """Execute a command and return its exit code and output."""
        result = subprocess.run(**self.arguments(*arguments), timeout=timeout)
        return result.returncode, result.stdout

    def start(self, *arguments: str) -> subprocess.Popen:
        self.started.append(subprocess.Popen(**self.arguments(*arguments)))
        return self.started[-1]

    def preflight(self) -> Tuple[int, str]:
        original, mvtec = str(self.root / "original"), str(self.root / "mvtec")
        return self.call("preflight", "--original", original, "--mvtec", mvtec)

    def rules(self, *rules: Tuple[str, str, int]) -> None:
        """Change the behaviour of single containers, see fake_docker.py."""
        (self.state / "rules.json").write_text(json.dumps(rules))

    def read(self, name: str) -> Any:
        return json.loads((self.repo / name).read_text())

    def items(self) -> Dict[str, Dict[str, Any]]:
        """Return the entries of ``status.json`` by name."""
        status = self.read("brno_state/status.json")
        return {entry["name"]: entry for entry in status["items"]}

    def containers(self) -> List[str]:
        """Return a description of every container of a benchmark run."""
        path = self.state / "runs.log"
        return path.read_text().splitlines() if path.exists() else []


def run_command(arguments: List[str], options: Dict[str, Any]) -> int:
    """Run tools/brno.py with the values of the simulation."""
    from benchmark import gpu_guard, weights
    from tools import brno
    from tools.unattended import common, preflight, queue

    for model, entry in weights.WEIGHTS.items():
        digest = sha256(entry.name.encode()).hexdigest()
        weights.WEIGHTS[model] = replace(entry, sha256=digest)
    common.CONFIG["gpu"].update({"run_interval_s": 0.1, "profile_interval_s": 0.1})
    gpu_guard.CONFIRM_DELAY_S = 0.05
    preflight.PROBE_INTERVAL_S = 0.1
    queue.WAIT_S = 0.3
    queue.MAX_WAIT_S = options.get("max_wait_s", 60)
    usage = namedtuple("usage", "total used free")
    free = options.get("free_gb", 500) * 1e9
    shutil.disk_usage = lambda path: usage(1e12, 1e12 - free, free)

    def selected(item: Any) -> bool:
        limits = {"models": item.model}
        if not item.step:
            limits |= {"datasets": item.dataset, "seeds": item.seed}
        return all(value in options.get(key, [value]) for key, value in limits.items())

    build_plan = queue.build_plan
    queue.build_plan = lambda until: list(filter(selected, build_plan(until)))
    return brno.main(arguments)


def main() -> int:
    if sys.argv[1:2] == ["--create"]:
        root = Path(sys.argv[2]).resolve()
        create_template(root)
        simulation = Simulation(root)
        for command in ("preflight", "smoke", "status", "run", "status"):
            print(f"\n$ python tools/brno.py {command}", flush=True)
            if command == "preflight":
                code, output = simulation.preflight()
            else:
                code, output = simulation.call(command, timeout=3600)
            print(f"{output}[exit code {code}]", flush=True)
        return 0
    return run_command(sys.argv[1:], json.loads(os.environ["BRNO_SIMULATION"]))


if __name__ == "__main__":
    sys.exit(main())
