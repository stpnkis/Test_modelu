#!/usr/bin/env python3
"""Stand-in for the docker command in test_orchestrator.py.

``compose run`` writes the results with the real functions, but without a model
and without importing torch. ``FAKE_DOCKER_MODE`` selects the behaviour, ``FAKE_DOCKER_STATE`` is a
directory for the call log and the PID of the running "container".
"""

import json
import os
import signal
import sys
import time
import types
from pathlib import Path

STATE = Path(os.environ["FAKE_DOCKER_STATE"])
MODE = os.environ.get("FAKE_DOCKER_MODE", "ok")
ARGS = sys.argv[1:]


def option(name: str) -> str:
    return ARGS[ARGS.index(name) + 1]


def write_run() -> None:
    from shared.results_io import save_predictions_csv, save_results

    root, splits = option("--experiments-root"), option("--splits-root")
    run = {
        "experiments_root": root,
        "dataset_id": option("--dataset-id"),
        "model_name": ARGS[ARGS.index("python") - 1],
        "seed": int(option("--seed")),
        "n_train": int(option("--n-train")),
    }
    if MODE == "home":
        splits = "/home/somebody/splits"
    metrics = dict.fromkeys(("auroc", "average_precision", "precision", "recall"), 0.9)
    save_results(metrics={**metrics, "f1": 0.9, "aupro": "N/A"}, **run)
    if MODE == "slow":
        time.sleep(60)
    images = {"image_paths": [f"{splits}/tiny/a.png"], "scores": [0.5]}
    path = save_predictions_csv(labels=[1], predictions=[1], **images, **run)
    path.with_name("detector.pt").write_bytes(b"weights")
    path.with_name("detector.json").write_text("{}")


def write_profile() -> None:
    from shared.results_io import get_environment_record

    profile = {**get_environment_record(), "latency": {"mean_ms": 1.0}}
    (Path(option("--run-dir")) / "profile.json").write_text(json.dumps(profile))


def main() -> int:
    with open(STATE / "calls.log", "a") as f:
        f.write(" ".join(ARGS) + "\n")
    if "config" in ARGS:
        print("patchcore-patchcore")
    elif ARGS[:2] == ["image", "inspect"]:
        if MODE == "no image":
            return 1
        print("sha256:1234")
    elif ARGS[0] == "top":
        print("PID\n" + (STATE / "pid").read_text())
    elif ARGS[0] == "kill":
        os.kill(int((STATE / "pid").read_text()), signal.SIGKILL)
    elif "run" in ARGS:
        cuda = types.SimpleNamespace(is_available=lambda: False)
        sys.modules["torch"] = types.SimpleNamespace(__version__="0", cuda=cuda)
        os.environ["BENCHMARK_PROVENANCE"] = option("-e").partition("=")[2]
        (STATE / "pid").write_text(str(os.getpid()))
        if MODE == "fail":
            return 3
        profile = "shared.profile_detector" in ARGS
        write_profile() if profile else write_run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
