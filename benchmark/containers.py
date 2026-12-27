"""Find and stop containers of the benchmark. All their names start with a prefix."""

from __future__ import annotations

import signal
import subprocess
import time
from typing import Any, List, Optional

CONTAINER_PREFIX = "benchmark-"
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


class DockerError(RuntimeError):
    """Docker does not answer."""


class StopRequested(BaseException):
    """The process was asked to end; not an ``Exception``, so nothing swallows it."""


def handle_stop_signals() -> None:
    """Turn Ctrl+C, ``kill`` and a closed terminal into :class:`StopRequested`.

    Further signals are ignored, so they cannot interrupt the clean-up.
    """

    def stop(number: int, _: Any) -> None:
        for other in STOP_SIGNALS:
            signal.signal(other, signal.SIG_IGN)
        raise StopRequested(signal.Signals(number).name)

    for number in STOP_SIGNALS:
        signal.signal(number, stop)


def running_containers() -> List[str]:
    """Return the names of all running containers of the benchmark."""
    command = ["docker", "ps", "--filter", f"name=^/?{CONTAINER_PREFIX}"]
    try:
        result = subprocess.run(
            [*command, "--format", "{{.Names}}"],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise DockerError(f"docker ps failed: {error}") from error
    if result.returncode != 0:
        raise DockerError(f"docker ps failed: {result.stderr.strip()}")
    names = result.stdout.split()
    return [name for name in names if name.startswith(CONTAINER_PREFIX)]


def stop_container(
    name: str, process: Optional[subprocess.Popen] = None, timeout_s: float = 60
) -> None:
    """Kill a container and wait for ``process``, the client that started it.

    The attempt is repeated, because the client may still be creating the container.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        killed = subprocess.run(["docker", "kill", name], capture_output=True)
        if process is None:
            if killed.returncode == 0 or time.monotonic() > deadline:
                return
            time.sleep(1)
            continue
        try:
            process.wait(timeout=1)
            return
        except subprocess.TimeoutExpired:
            if time.monotonic() > deadline:
                process.kill()
                process.wait()
                return
