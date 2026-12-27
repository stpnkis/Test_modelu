#!/usr/bin/env python3
"""Stand-in for the docker command.

Containers write their results with the real functions, but without a model and without
importing torch. ``FAKE_DOCKER_STATE`` is a directory for the call log and the running
"containers": one file with the PID for each name.

test_orchestrator.py uses ``FAKE_DOCKER_MODE`` to select the behaviour of all runs. In a
simulation of tools/brno.py (tests/brno_simulation.py), a run repeats the metrics of the
reference result, and ``rules.json`` in the state directory changes single containers:
``[[words that describe the container, action, how often], ...]``. Actions:

    fail         end with an error
    slow         work for a long time
    outside      metrics outside the tolerance
    foreign      somebody else starts to compute on the GPU
    auroc=0.9    result of the comparison of SimpleNet
"""

import hashlib
import json
import os
import shutil
import signal
import sys
import time
import types
from pathlib import Path

STATE = Path(os.environ["FAKE_DOCKER_STATE"])
MODE = os.environ.get("FAKE_DOCKER_MODE", "ok")
SIMULATION = MODE == "simulation"
SECONDS = 0.25  # duration of a container in a simulation
ARGS = sys.argv[1:]


def option(name: str) -> str:
    return ARGS[ARGS.index(name) + 1]


# ── Running containers ───────────────────────────────────────────────────────


def running() -> dict[str, int]:
    """Return ``{name: pid}`` of all containers whose process is alive."""
    result = {}
    for path in (STATE / "containers").glob("*"):
        pid = int(path.read_text() or 0)
        if pid and Path(f"/proc/{pid}").exists():
            result[path.name] = pid
    return result


def describe() -> str:
    """Return the words by which ``rules.json`` selects this container."""
    names = ("--dataset-id", "--n-train", "--seed", "--category", "--model", "-d")
    words = [option("--name"), *(option(name) for name in names if name in ARGS)]
    if "--run-dir" in ARGS:
        words += option("--run-dir").replace("=", "/").split("/")
    return " ".join(words)


def selected_action() -> str:
    path = STATE / "rules.json"
    rules = json.loads(path.read_text()) if path.exists() else []
    words = set(describe().replace("-", " ").split())
    for rule in rules:
        if rule[2] > 0 and set(rule[0].replace("-", " ").split()) <= words:
            rule[2] -= 1
            path.write_text(json.dumps(rules))
            return rule[1]
    return ""


def wait(action: str) -> None:
    if action == "foreign":
        (STATE / "foreign").touch()
    time.sleep(60 if action in ("foreign", "slow") else SECONDS)


# ── Benchmark runs ───────────────────────────────────────────────────────────


def simulated_result(run: dict, action: str) -> dict:
    """Return metrics, configuration and runtime of the reference result."""
    reference = Path("experiments", run["dataset_id"], run["model_name"])
    reference /= f"mode=baseline/n_train={run['n_train']}/seed={run['seed']}"
    result = json.loads((reference / "results.json").read_text())
    if action == "outside":
        result["metrics"]["auroc"] = round(result["metrics"]["auroc"] - 0.1, 4)
    return {key: result[key] for key in ("metrics", "config", "runtime")}


def simulated_predictions(run: dict, splits: str, metrics: dict) -> dict:
    """Return predictions for the real test images with the FN and FP of the metrics."""
    from tools.compare_results import errors_from_metrics

    split = Path(splits, run["dataset_id"], f"seed{run['seed']}", f"n{run['n_train']}")
    errors = [count or 0 for count in errors_from_metrics(metrics)]
    rows = {"image_paths": [], "scores": [], "labels": [], "predictions": []}
    for label, wrong in ((1, errors[0]), (0, errors[1])):
        subset = "nok" if label else "ok"
        for i, path in enumerate(sorted((split / "test" / subset).iterdir())):
            prediction = 1 - label if i < wrong else label
            values = (path.as_posix(), float(prediction), label, prediction)
            for column, value in zip(rows.values(), values):
                column.append(value)
    return rows


def write_run(action: str) -> None:
    from shared.results_io import save_predictions_csv, save_results

    root, splits = option("--experiments-root"), option("--splits-root")
    run = {
        "experiments_root": root,
        "dataset_id": option("--dataset-id"),
        "model_name": ARGS[ARGS.index("python") - 1],
        "seed": int(option("--seed")),
        "n_train": int(option("--n-train")),
    }
    if SIMULATION:
        result = simulated_result(run, action)
        images = simulated_predictions(run, splits, result["metrics"])
        save_results(**result, **run)
        wait(action)
    else:
        if MODE == "home":
            splits = "/home/somebody/splits"
        names = ("auroc", "average_precision", "precision", "recall")
        metrics = {**dict.fromkeys(names, 0.9), "f1": 0.9, "aupro": "N/A"}
        save_results(metrics=metrics, **run)
        if MODE == "slow":
            time.sleep(60)
        images = {"image_paths": [f"{splits}/tiny/a.png"], "scores": [0.5]}
        images |= {"labels": [1], "predictions": [1]}
    path = save_predictions_csv(**images, **run)
    path.with_name("detector.pt").write_bytes(b"weights")
    info = {"weights": {"sha256": hashlib.sha256(b"weights").hexdigest()}}
    path.with_name("detector.json").write_text(json.dumps(info))


def write_profile(action: str) -> None:
    from shared.results_io import get_environment_record

    profile = {**get_environment_record(), "latency": {"mean_ms": 1.0}}
    if SIMULATION:
        wait(action)
        memory = {"allocated_mb": 210.5, "reserved_mb": 260.0}
        profile["latency"] = {"mean_ms": 3.1, "median_ms": 3.0, "p95_ms": 3.4}
        profile["memory"] = {"idle": memory, "peak": memory}
    (Path(option("--run-dir")) / "profile.json").write_text(json.dumps(profile))


# ── Tools ────────────────────────────────────────────────────────────────────


def mounted(target: str) -> Path:
    """Return the host path that is mounted at ``target``."""
    volumes = [ARGS[i + 1].split(":") for i, arg in enumerate(ARGS) if arg == "-v"]
    return next(Path(volume[0]) for volume in volumes if volume[1] == target)


def series(action: str) -> list[float]:
    last = float(action[6:]) if action.startswith("auroc=") else 0.99
    return [round(last - 0.001 * i, 6) for i in reversed(range(40))]


def load_weights() -> None:
    """Store the files of a "download" and prove that the cache is filled."""
    from tests.brno_simulation import fake_weights

    model = option("--model")
    path, content = fake_weights(model)
    if os.environ.get("BENCHMARK_NETWORK") == "bridge":
        if (STATE / "offline").exists():
            sys.exit("urlopen error: Temporary failure in name resolution")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        if model == "anomalydino":
            code = Path("container_cache/torch/hub/facebookresearch_dinov2_main")
            code.mkdir(exist_ok=True)
            (code / "hubconf.py").write_text("# DINOv2\n")
    if not path.exists():
        sys.exit("No such file in the cache")
    print('RESULT {"parameters": 1000, "state_sha256": "00"}')


def probe_environment() -> None:
    from tests.brno_simulation import image_versions

    name = option("--file-name")
    writable, first = option("--writable"), ARGS.index("--read-only") + 1
    host = mounted("/results") if writable == "/results" else Path(writable)
    (host / name).write_text("probe\n")
    directories = [
        {"path": writable, "expected": "writable", "exists": True, "write_error": None}
    ]
    for path in ARGS[first:]:
        error = "Read-only file system"
        entry = {"path": path, "expected": "read-only", "exists": True}
        directories.append({**entry, "write_error": error})
    time.sleep(SECONDS)
    gpu = {"available": True, "name": "NVIDIA GeForce RTX 3090", "difference": 1e-7}
    versions = {"torchvision": "0.16.0", **image_versions(option("--name"))}
    if (STATE / "old_numpy").exists():
        versions["numpy"] = "1.0"
    result = {"versions": versions, "gpu": gpu, "directories": directories}
    print("RESULT " + json.dumps(result))


def simplenet_tool(action: str) -> None:
    """Stand-in for tools/simplenet_container.py."""
    command = ARGS[ARGS.index("tools/simplenet_container.py") + 1]
    wait(action)
    if command == "smoke":
        memory = {"allocated_mb": 900.0, "reserved_mb": 1000.0}
        result = {"epoch_s": 2.0, "n_train": int(option("--n-train"))}
        result |= {"device": "cuda", "memory": {"idle": memory, "peak": memory}}
        result["score_check"] = {"max_rel_difference": 1.2e-7}
    else:
        names = {"seed": "--seed", "resize": "--resize", "image_size": "--image-size"}
        result = {name: int(option(value)) for name, value in names.items()}
        result |= {"category": option("--category"), "auroc": series(action)}
    path = Path(option("--output"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))


def official_simplenet(action: str) -> None:
    wait(action)
    for i, auroc in enumerate(series(action)):
        print(f"----- {i} I-AUROC:{auroc:.4f}(MAX:0.9900)")


def run_container() -> int:
    (STATE / "containers").mkdir(exist_ok=True)
    name = option("--name") if "--name" in ARGS else "unnamed"
    (STATE / "containers" / name).write_text(str(os.getpid()))
    if "--entrypoint" in ARGS:  # copy of the volume with the DINOv2 files
        shutil.copytree(STATE / "volume", mounted("/new"), dirs_exist_ok=True)
        return 0
    cuda = types.SimpleNamespace(is_available=lambda: False)
    sys.modules["torch"] = types.SimpleNamespace(__version__="0", cuda=cuda)
    print("fake container", flush=True)
    if MODE == "fail":
        return 3
    action = selected_action() if SIMULATION else ""
    benchmark = {"src/run_benchmark.py", "shared.profile_detector"} & set(ARGS)
    if benchmark:
        with open(STATE / "runs.log", "a") as f:
            f.write(describe() + "\n")
    if action == "fail":
        print("RuntimeError: simulated failure")
        return 3
    if "tools/container_probe.py" in ARGS:
        load_weights() if "load" in ARGS else probe_environment()
    elif "tools/simplenet_container.py" in ARGS:
        simplenet_tool(action)
    elif "main.py" in ARGS:
        official_simplenet(action)
    elif "pip" in ARGS:
        (mounted("/pytest") / "pytest-8.0.0.dist-info").mkdir(exist_ok=True)
    elif "pytest" in ARGS:
        wait(action)
        print(". [measured] forward: 1e-07\n9 passed in 60.00s")
    else:
        os.environ["BENCHMARK_PROVENANCE"] = option("-e").partition("=")[2]
        profile = "shared.profile_detector" in ARGS
        write_profile(action) if profile else write_run(action)
    return 0


def main() -> int:
    with open(STATE / "calls.log", "a") as f:
        f.write(" ".join(ARGS) + "\n")
    if (STATE / "docker_stopped").exists():
        print("Cannot connect to the Docker daemon", file=sys.stderr)
        return 1
    if "config" in ARGS:
        model = Path(option("-f")).parent.name
        print(f"{model}-{model}" if SIMULATION else "patchcore-patchcore")
    elif ARGS[0] == "version":
        print("29.2.1")
    elif ARGS[:2] == ["image", "inspect"]:
        missing = STATE / f"missing_{ARGS[-1]}"
        if MODE == "no image" or missing.exists():
            return 1
        print("sha256:1234")
    elif ARGS[0] == "volume":
        return 0 if (STATE / "volume").exists() else 1
    elif ARGS[0] == "ps":
        print("\n".join(running()))
    elif ARGS[0] == "top":
        if ARGS[1] not in running():
            return 1
        print(f"PID\n{running()[ARGS[1]]}")
    elif ARGS[0] == "kill":
        if ARGS[1] not in running():
            return 1
        os.kill(running()[ARGS[1]], signal.SIGKILL)
    elif "run" in ARGS:
        return run_container()
    return 0


if __name__ == "__main__":
    sys.exit(main())
