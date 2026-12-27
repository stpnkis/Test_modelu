#!/usr/bin/env python3
"""
Store the pretrained weights of all methods in ``container_cache/``.

    python tools/model_weights.py

The benchmark containers have no network and read the weights only from this cache.
For every method the script

1. takes the DINOv2 files from the Docker volume of the original benchmark, if it
   exists, so that the same version of the DINOv2 code is used,
2. downloads what is missing, by loading the network once with network access,
3. compares the SHA-256 with ``benchmark/weights.py``,
4. loads the network again in the way the benchmark does: no network, cache read-only.

It also stores pytest for the SimpleNet tests on the GPU. Everything that is already in
the cache is kept. ``tools/brno.py preflight`` calls the same functions.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.containers import handle_stop_signals
from benchmark.orchestrator import RunFailedError, Settings, run_monitored
from benchmark.weights import CACHE_DIR, TORCH_CACHE, WeightsError, check_weights
from tools.tool_containers import (
    STATE_DIR,
    compose_command,
    container_name,
    prepare_mounts,
    run_probe,
)

CONFIG = yaml.safe_load((REPO_ROOT / "benchmark" / "config.yaml").read_text())
DINO_VOLUME = "anomalydino_dino_hub_cache"  # created by the original benchmark
DINO_IMAGE = "anomalydino-anomalydino"
PYTEST_DIR = f"{CACHE_DIR}/pytest"
# Only for filling the cache; see the compose files.
ONLINE = {
    "BENCHMARK_NETWORK": "bridge",
    "BENCHMARK_CACHE_MODE": "rw",
    "BENCHMARK_HF_OFFLINE": "0",
}


def default_settings() -> Settings:
    return Settings(
        repo_root=REPO_ROOT,
        splits_root=CONFIG["paths"]["splits_root"],
        experiments_root=CONFIG["paths"]["experiments_root"],
        display_limit_mb=CONFIG["gpu"]["display_limit_mb"],
        time_limit_s=1800,
    )


def copy_dino_volume() -> bool:
    """Copy the DINOv2 files of the original benchmark; ``False`` if there are none."""
    found = subprocess.run(
        ["docker", "volume", "inspect", DINO_VOLUME], capture_output=True
    )
    if found.returncode != 0:
        return False
    target = REPO_ROOT / TORCH_CACHE / "hub"
    target.mkdir(parents=True, exist_ok=True)
    # As root, because the files in the volume can belong to any user.
    script = f"cp -a /old/. /new/ && chown -R {os.getuid()}:{os.getgid()} /new"
    command = ["docker", "run", "--rm", "--user", "0", "--network", "none"]
    command += ["-v", f"{DINO_VOLUME}:/old:ro", "-v", f"{target}:/new"]
    result = subprocess.run(
        [*command, "--entrypoint", "sh", DINO_IMAGE, "-c", script],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise WeightsError(f"Copying {DINO_VOLUME} failed: {result.stderr.strip()}")
    (target / "trusted_list").touch()  # torch.hub cannot create it later
    return True


def _is_cached(model: str) -> bool:
    try:
        check_weights(REPO_ROOT, model)
    except WeightsError:
        return False
    return True


def prepare_model(model: str, settings: Settings) -> Dict[str, Any]:
    """Fill the cache for one method and prove that it is sufficient.

    Returns the record of :func:`check_weights` with ``source`` and ``state_sha256``.
    """
    logs = REPO_ROOT / STATE_DIR / "containers"
    arguments = ["tools/container_probe.py", "load", "--model", model]
    prepare_mounts(settings)
    source = "cache"
    if not _is_cached(model):
        source = "original benchmark"
        if model != "anomalydino" or not copy_dino_volume() or not _is_cached(model):
            source = "download"
            name = container_name(model, "download")
            command = compose_command(model, name, arguments)
            log = logs / f"{model}_download.log"
            run_probe(command, name, settings, log, variables=ONLINE)
    record = check_weights(REPO_ROOT, model)
    name = container_name(model, "load")
    command = compose_command(model, name, arguments)
    loaded = run_probe(command, name, settings, logs / f"{model}_load.log")
    return {**record, "source": source, **loaded}


def prepare_pytest(settings: Settings) -> str:
    """Install pytest into the cache and return its version."""
    target = REPO_ROOT / PYTEST_DIR
    if not list(target.glob("pytest-*.dist-info")):
        target.mkdir(parents=True, exist_ok=True)
        prepare_mounts(settings)
        name = container_name("simplenet", "pytest")
        command = compose_command(
            "simplenet",
            name,
            ["-m", "pip", "install", "-q", "--target", "/pytest", "pytest"],
            volumes=[f"{target}:/pytest"],
        )
        log = REPO_ROOT / STATE_DIR / "containers" / "pytest.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        run_monitored(command, name, None, replace(settings, log_path=log), ONLINE)
    found = list(target.glob("pytest-*.dist-info"))
    if len(found) != 1:
        raise RunFailedError(f"{PYTEST_DIR}/ does not contain pytest")
    return found[0].name.removeprefix("pytest-").removesuffix(".dist-info")


def main(argv: List[str] | None = None) -> int:
    if argv if argv is not None else sys.argv[1:]:
        print(__doc__)
        return 2
    settings, failed = default_settings(), False
    for model in CONFIG["models"]:
        try:
            record = prepare_model(model, settings)
            print(f"{model:<12} {record['name']}, {record['source']}")
            print(f"{'':<12} SHA-256 {record['sha256']}, loaded without network")
        except (RunFailedError, WeightsError) as error:
            failed = True
            print(f"{model:<12} ERROR {error}")
    try:
        print(f"{'pytest':<12} {prepare_pytest(settings)}")
    except RunFailedError as error:
        failed = True
        print(f"{'pytest':<12} ERROR {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    handle_stop_signals()
    sys.exit(main())
