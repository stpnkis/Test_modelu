"""
Make sure that nobody else uses the GPU before and during a run.

Processes are read from ``nvidia-smi`` on the host:

* A foreign compute process (type ``C`` or ``C+G``) always blocks a start and
  stops a running container.
* Graphics processes (type ``G``, e.g. the desktop) are allowed up to a total
  memory limit. Exceeding it blocks a start; during a run it is only recorded.

The GPU is sampled at intervals, so a process that starts and ends between two
samples is not seen.
"""

from __future__ import annotations

import logging
import subprocess
import time
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

logger = logging.getLogger(__name__)

CONFIRM_DELAY_S = 1.0


class GpuQueryError(RuntimeError):
    """The state of the GPU cannot be determined."""


class GpuBusyError(RuntimeError):
    """The GPU is used by somebody else."""


@dataclass(frozen=True)
class GpuProcess:
    gpu: int
    pid: int
    kind: str
    name: str
    memory_mb: Optional[float]

    @property
    def is_display(self) -> bool:
        # Unknown types count as compute processes.
        return self.kind == "G"

    def __str__(self) -> str:
        memory = "unknown" if self.memory_mb is None else f"{self.memory_mb:.0f}"
        return f"{self.name} (PID {self.pid}, type {self.kind}, {memory} MiB)"


@dataclass(frozen=True)
class GpuSnapshot:
    driver_version: str
    memory_used_mb: float
    processes: Tuple[GpuProcess, ...]


def _mib(text: Optional[str]) -> Optional[float]:
    """Parse ``"123 MiB"``; nvidia-smi writes ``N/A`` for unknown values."""
    number, _, unit = (text or "").strip().partition(" ")
    return float(number) if unit == "MiB" else None


def _program_name(text: str) -> str:
    """Keep only the program name: paths and arguments may be personal data."""
    text = text.strip()
    if not text or text.startswith("["):  # e.g. "[Not Found]"
        return text or "unknown"
    return text.split()[0].rsplit("/", 1)[-1]


def parse_smi_xml(text: str) -> GpuSnapshot:
    """Parse the output of ``nvidia-smi -q -x``."""
    try:
        root = ElementTree.fromstring(text)
    except ElementTree.ParseError as error:
        raise GpuQueryError(f"Unexpected nvidia-smi output: {error}") from error
    gpus = root.findall("gpu")
    if not gpus:
        raise GpuQueryError("nvidia-smi reports no GPU")

    processes: List[GpuProcess] = []
    memory_used = 0.0
    for index, gpu in enumerate(gpus):
        memory_used += _mib(gpu.findtext("fb_memory_usage/used")) or 0.0
        listing = gpu.find("processes")
        if listing is None or (listing.text or "").strip() == "N/A":
            raise GpuQueryError("nvidia-smi does not list the GPU processes")
        for info in listing.findall("process_info"):
            processes.append(
                GpuProcess(
                    gpu=index,
                    pid=int(info.findtext("pid", "")),
                    kind=info.findtext("type", "").strip(),
                    name=_program_name(info.findtext("process_name", "")),
                    memory_mb=_mib(info.findtext("used_memory")),
                )
            )
    driver = root.findtext("driver_version", "unknown").strip()
    return GpuSnapshot(driver, memory_used, tuple(processes))


def query_gpu() -> GpuSnapshot:
    """Read the current GPU state from nvidia-smi."""
    try:
        result = subprocess.run(
            ["nvidia-smi", "-q", "-x"], capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise GpuQueryError(f"nvidia-smi failed: {error}") from error
    if result.returncode != 0:
        message = (result.stderr or result.stdout).strip()
        raise GpuQueryError(f"nvidia-smi failed: {message}")
    return parse_smi_xml(result.stdout)


def container_pids(container: str) -> Set[int]:
    """Return the host PIDs of a container, empty if it does not run."""
    try:
        result = subprocess.run(
            ["docker", "top", container, "-eo", "pid"],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return set()
    if result.returncode != 0:
        return set()
    return {int(word) for word in result.stdout.split() if word.isdigit()}


def _display_memory(processes: List[GpuProcess]) -> float:
    """Sum the memory of graphics processes; unknown memory counts as infinite."""
    return sum(
        float("inf") if p.memory_mb is None else p.memory_mb
        for p in processes
        if p.is_display
    )


def find_conflict(
    processes: List[GpuProcess], display_limit_mb: float
) -> Optional[str]:
    """Describe why foreign processes prevent a start, ``None`` if they do not."""
    compute = [p for p in processes if not p.is_display]
    if compute:
        return "foreign compute process: " + ", ".join(map(str, compute))
    used = _display_memory(processes)
    if used > display_limit_mb:
        listed = ", ".join(str(p) for p in processes)
        return (
            f"graphics processes use {used:.0f} MiB, limit {display_limit_mb:.0f} "
            f"MiB: {listed}"
        )
    return None


def check_gpu_free(
    display_limit_mb: float,
    query: Callable[[], GpuSnapshot] = query_gpu,
    sleep: Callable[[float], None] = time.sleep,
) -> GpuSnapshot:
    """Raise :class:`GpuBusyError` unless a run may start."""
    snapshot = query()
    if find_conflict(list(snapshot.processes), display_limit_mb):
        # A process that is just ending may still be listed.
        sleep(CONFIRM_DELAY_S)
        snapshot = query()
        conflict = find_conflict(list(snapshot.processes), display_limit_mb)
        if conflict:
            raise GpuBusyError(f"Run not started, the GPU is not free: {conflict}")
    return snapshot


@dataclass
class GpuMonitor:
    """Watch the GPU while one container runs.

    ``own_pids`` returns the current host PIDs of that container. Known PIDs are
    kept, because a process can disappear from the container list before it
    disappears from nvidia-smi.
    """

    display_limit_mb: float
    interval_s: float
    own_pids: Callable[[], Set[int]]
    query: Callable[[], GpuSnapshot] = query_gpu
    sleep: Callable[[float], None] = time.sleep

    n_samples: int = 0
    n_failed_samples: int = 0
    own_max_memory_mb: Optional[float] = None
    display_limit_exceeded: bool = False
    compute_seen: bool = False
    driver_version: Optional[str] = None
    _known_pids: Set[int] = field(default_factory=set)
    _others: Dict[Tuple[int, int], Dict[str, Any]] = field(default_factory=dict)

    def _snapshot(self) -> Optional[GpuSnapshot]:
        self._known_pids |= self.own_pids()
        try:
            snapshot = self.query()
        except GpuQueryError as error:
            self.n_failed_samples += 1
            logger.warning("GPU sample failed: %s", error)
            return None
        self.n_samples += 1
        self.driver_version = snapshot.driver_version
        return snapshot

    def _foreign(self, snapshot: GpuSnapshot) -> List[GpuProcess]:
        return [p for p in snapshot.processes if p.pid not in self._known_pids]

    def sample(self) -> None:
        """Take one sample; raise :class:`GpuBusyError` on foreign computation."""
        snapshot = self._snapshot()
        if snapshot is None:
            return
        suspects = {p.pid for p in self._foreign(snapshot) if not p.is_display}
        confirmed: List[GpuProcess] = []
        if suspects:
            # A process of our own container may have started between the two
            # queries. Look again before stopping the run.
            self.sleep(CONFIRM_DELAY_S)
            second = self._snapshot()
            if second is not None:
                confirmed = [
                    p for p in self._foreign(second) if p.pid in suspects
                ]
        self._record(snapshot)
        if confirmed:
            listed = ", ".join(map(str, confirmed))
            raise GpuBusyError(f"Run stopped, foreign compute process: {listed}")

    def _record(self, snapshot: GpuSnapshot) -> None:
        foreign = self._foreign(snapshot)
        own = [p.memory_mb for p in snapshot.processes if p.pid in self._known_pids]
        used = [memory for memory in own if memory is not None]
        if used:
            self.own_max_memory_mb = max(self.own_max_memory_mb or 0.0, sum(used))
        self.compute_seen |= any(not p.is_display for p in foreign)
        if _display_memory(foreign) > self.display_limit_mb:
            if not self.display_limit_exceeded:
                logger.warning("Graphics processes exceed the GPU memory limit")
            self.display_limit_exceeded = True
        for process in foreign:
            entry = self._others.setdefault(
                (process.gpu, process.pid),
                {
                    "name": process.name,
                    "type": process.kind,
                    "max_memory_mb": process.memory_mb,
                    "n_samples": 0,
                },
            )
            entry["n_samples"] += 1
            if process.memory_mb is not None:
                known = entry["max_memory_mb"] or 0.0
                entry["max_memory_mb"] = max(known, process.memory_mb)

    @property
    def exclusive(self) -> Optional[bool]:
        """True if the GPU was free, False if not, None if unknown."""
        if self.compute_seen or self.display_limit_exceeded:
            return False
        if self.n_failed_samples or not self.n_samples:
            return None
        return True

    def report(self) -> Dict[str, Any]:
        """Return the block that is stored with the result."""
        return {
            "exclusive": self.exclusive,
            "foreign_compute_process": self.compute_seen,
            "display_limit_exceeded": self.display_limit_exceeded,
            "display_limit_mb": self.display_limit_mb,
            "other_processes": list(self._others.values()),
            "own_max_memory_mb": self.own_max_memory_mb,
            "interval_s": self.interval_s,
            "n_samples": self.n_samples,
            "n_failed_samples": self.n_failed_samples,
            "driver_version": self.driver_version,
        }
