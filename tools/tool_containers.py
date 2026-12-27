"""Start the helper scripts of ``tools/`` in the containers of the benchmark."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.containers import CONTAINER_PREFIX
from benchmark.gpu_guard import GpuMonitor
from benchmark.orchestrator import RunFailedError, Settings, run_monitored
from benchmark.weights import create_cache
from tools.container_probe import RESULT

STATE_DIR = "brno_state"  # logs and state of the tools, not versioned


def container_name(*parts: str) -> str:
    """Return a name that contains the PID of the process that starts it."""
    return CONTAINER_PREFIX + "-".join([*parts, str(os.getpid())])


def compose_command(
    model: str, name: str, arguments: Iterable[str], volumes: Iterable[str] = ()
) -> List[str]:
    """Build the command that runs ``python <arguments>`` in a model container."""
    volumes = [f"{REPO_ROOT / 'tools'}:/app/tools:ro", *volumes]
    return [
        *("docker", "compose", "-f", f"models/{model}/docker-compose.yml"),
        *("run", "--rm", "-T", "--name", name),
        *(part for volume in volumes for part in ("-v", volume)),
        *(model, "python"),
        *arguments,
    ]


def prepare_mounts(settings: Settings) -> None:
    """Create all mounted directories; Docker would create them as root."""
    create_cache(REPO_ROOT)
    for name in ("datasets", settings.splits_root, settings.experiments_root):
        (REPO_ROOT / name).mkdir(parents=True, exist_ok=True)


def run_probe(
    command: List[str],
    name: str,
    settings: Settings,
    log: Path,
    monitor: Optional[GpuMonitor] = None,
    variables: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Run a container and return the object of its ``RESULT`` line."""
    prepare_mounts(settings)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.unlink(missing_ok=True)
    try:
        settings = replace(settings, log_path=log)
        run_monitored(command, name, monitor, settings, variables)
    except RunFailedError as error:
        lines = log.read_text(errors="replace").strip().splitlines()
        reason = f": {lines[-1]}" if lines else ""
        shown = log.relative_to(REPO_ROOT)
        raise RunFailedError(f"{error}{reason} (see {shown})") from error
    lines = log.read_text(errors="replace").splitlines()
    results = [line for line in lines if line.startswith(RESULT)]
    if not results:
        raise RunFailedError(f"No result in {log.relative_to(REPO_ROOT)}")
    return json.loads(results[-1][len(RESULT) :])
