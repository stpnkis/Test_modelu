"""State files, checks and settings shared by the commands of tools/brno.py."""

from __future__ import annotations

import fcntl
import logging
import os
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, TextIO

import yaml

from benchmark.files import DamagedFileError, read_json
from benchmark.orchestrator import RunSpec, Settings
from benchmark.provenance import ProvenanceError, _run, docker_image_id
from shared.dataset_registry import DATASET_CONFIGS
from shared.fingerprint import sha256_file, sha256_json
from shared.results_io import write_json
from tools.tool_containers import STATE_DIR

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIG = yaml.safe_load((REPO_ROOT / "benchmark" / "config.yaml").read_text())
STATE = REPO_ROOT / STATE_DIR
MODELS: List[str] = CONFIG["models"]
SEEDS: List[int] = CONFIG["seeds"]
MAIN_ROOT: str = CONFIG["paths"]["experiments_root"]
SMOKE_ROOT = f"{MAIN_ROOT}_smoke"
REPEAT_ROOT = f"{MAIN_ROOT}_repeat"
OFFICIAL_IMAGE = "simplenet-official"
GB = 1e9

OK, WARNING, ERROR = "OK", "WARNING", "ERROR"
SIMPLENET = "simplenet"  # also the scope of problems that only affect this method


class NotReadyError(RuntimeError):
    """A command cannot start."""


@dataclass
class Check:
    """Outcome of one check. ``scope`` limits an error to one dataset or SimpleNet."""

    name: str
    status: str
    detail: str
    fix: str = ""
    scope: Optional[str] = None


def print_checks(checks: List[Check]) -> None:
    """Print the table at the end of ``preflight`` and ``smoke``."""
    width = max(len(check.name) for check in checks)
    for check in checks:
        print(f"{check.status:<8} {check.name:<{width}}  {check.detail}")
        if check.status != OK:
            if check.scope and check.status == ERROR:
                print(f"{'':<8} {'':<{width}}  Blocks only: {check.scope}")
            if check.fix:
                print(f"{'':<8} {'':<{width}}  -> {check.fix}")
    counts = {s: sum(c.status == s for c in checks) for s in (OK, WARNING, ERROR)}
    print("\n" + ", ".join(f"{count} {status}" for status, count in counts.items()))


def guarded(
    checks: List[Check],
    name: str,
    function: Callable[[], List[Check]],
    fix: str = "",
    scope: Optional[str] = None,
) -> None:
    """Add the checks of a function; an exception becomes an error in the table."""
    print(f"... {name}", flush=True)
    try:
        checks += function()
    except Exception as error:  # the other checks have to be done in any case
        text = str(error).strip() or type(error).__name__
        checks.append(Check(name, ERROR, text, fix, scope))


@contextmanager
def output_to(file: TextIO) -> Iterator[None]:
    """Write everything that the used tools print or log to a file."""
    handler = logging.StreamHandler(file)
    text = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handler.setFormatter(logging.Formatter(text))
    root = logging.getLogger()
    level = root.level
    root.addHandler(handler)
    root.setLevel(logging.INFO)
    try:
        with redirect_stdout(file):
            yield
    finally:
        root.removeHandler(handler)
        root.setLevel(level)


# ── State files ──────────────────────────────────────────────────────────────


def write_state(name: str, value: Dict[str, Any]) -> None:
    STATE.mkdir(exist_ok=True)
    write_json(value, STATE / f"{name}.json")


def read_state(name: str) -> Optional[Dict[str, Any]]:
    """Return a state file, ``None`` if it does not exist or is damaged."""
    try:
        return read_json(STATE / f"{name}.json")
    except (DamagedFileError, FileNotFoundError):
        return None


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


@contextmanager
def exclusive() -> Iterator[None]:
    """Allow only one of ``preflight``, ``smoke`` and ``run`` at a time.

    All of them use the GPU, so they would stop each other. The lock ends with the
    process, however it ends.
    """
    STATE.mkdir(exist_ok=True)
    with open(STATE / "lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise NotReadyError(
                "Another preflight, smoke or run is active. See: status"
            ) from error
        yield


# ── What the checks were made for ────────────────────────────────────────────


def current_code() -> str:
    """Return one digest over all code that takes part in a run or a check."""
    files = [REPO_ROOT / "requirements.txt"]
    for name in ("benchmark", "shared", "models", "tools", "third_party"):
        files += [
            path
            for path in (REPO_ROOT / name).rglob("*")
            if path.is_file()
            and "__pycache__" not in path.parts
            and path.suffix not in (".md", ".pyc")
        ]
    return sha256_json(
        [[p.relative_to(REPO_ROOT).as_posix(), sha256_file(p)] for p in sorted(files)]
    )


def image_id(name: str) -> str:
    """Return the ID of the image of a model or of the official SimpleNet code."""
    if name != OFFICIAL_IMAGE:
        return docker_image_id(REPO_ROOT, name)
    command = ["docker", "image", "inspect", "-f", "{{.Id}}", name]
    return _run(command, REPO_ROOT)


def current_images() -> Dict[str, Optional[str]]:
    """Return the image IDs, ``None`` for a missing image."""
    images: Dict[str, Optional[str]] = {}
    for name in (*MODELS, OFFICIAL_IMAGE):
        try:
            images[name] = image_id(name)
        except ProvenanceError:
            images[name] = None
    return images


def store_outcome(name: str, checks: List[Check], **values: Any) -> bool:
    """Store the outcome of ``preflight`` or ``smoke``; return whether it passed."""
    passed = not any(c.status == ERROR and c.scope is None for c in checks)
    record = {
        "passed": passed,
        "timestamp": now(),
        "code_sha256": current_code(),
        "images": current_images(),
        **values,
        "checks": [asdict(check) for check in checks],
    }
    write_state(name, record)
    return passed


def require(name: str) -> Dict[str, Any]:
    """Return the record of a passed command, or raise :class:`NotReadyError`."""
    record = read_state(name)
    command = f"python tools/brno.py {name}"
    if record is None:
        raise NotReadyError(f"{name} has not been run. Start: {command}")
    if not record["passed"]:
        raise NotReadyError(f"{name} has not passed. Solve its errors, then: {command}")
    if record["code_sha256"] != current_code():
        raise NotReadyError(f"The code changed since {name}. Repeat: {command}")
    images = current_images()
    changed = [i for i in images if images[i] != record["images"].get(i)]
    if changed:
        raise NotReadyError(
            f"Docker images changed since {name}: {', '.join(changed)}. "
            f"Repeat: {command}"
        )
    return record


def scoped_errors(*records: Dict[str, Any]) -> Dict[str, str]:
    """Return ``{dataset or "simplenet": reason}`` of errors that block only a part."""
    return {
        check["scope"]: f"{check['name']}: {check['detail']}"
        for record in records
        for check in record["checks"]
        if check["status"] == ERROR and check["scope"]
    }


# ── Runs ─────────────────────────────────────────────────────────────────────


def make_settings(display_limit_mb: float, **changes: Any) -> Settings:
    settings = Settings(
        repo_root=REPO_ROOT,
        splits_root=CONFIG["paths"]["splits_root"],
        experiments_root=MAIN_ROOT,
        display_limit_mb=display_limit_mb,
        run_interval_s=CONFIG["gpu"]["run_interval_s"],
        profile_interval_s=CONFIG["gpu"]["profile_interval_s"],
        warmup_iterations=CONFIG["profiling"]["warmup_iterations"],
        measured_iterations=CONFIG["profiling"]["measured_iterations"],
        reference_data_required=tuple(CONFIG["reference_data_required"]),
    )
    return replace(settings, **changes)


def make_spec(model: str, dataset: str, n_train: int, seed: int) -> RunSpec:
    """Return a run with the configuration of the main benchmark."""
    return RunSpec(
        model_name=model,
        dataset_id=dataset,
        seed=seed,
        n_train=n_train,
        preprocessing_mode=CONFIG["preprocessing_mode"],
        threshold_strategy=CONFIG["threshold_strategy"],
        threshold_quantile_p=CONFIG["threshold_quantile_p"],
    )


def main_size(dataset: str) -> int:
    return DATASET_CONFIGS[dataset].main_train_ok


def is_alive(pid: int) -> bool:
    """Return whether ``pid`` is a running tools/brno.py."""
    try:
        return b"brno" in Path(f"/proc/{int(pid)}/cmdline").read_bytes()
    except (OSError, ValueError):
        return False


def owner_is_current_user(path: Path) -> bool:
    return path.stat().st_uid == os.getuid()
