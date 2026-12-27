"""
Allow runs of SimpleNet only after the comparison with the official code.

``tools/simplenet_check.py compare`` stores its decision in
``reference_check/summary.json``. The orchestrator asks here before it plans a run, so
the condition holds for every command that starts a benchmark run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from benchmark.files import read_json
from shared.fingerprint import sha256_file, sha256_json

MODEL = "simplenet"
CHECK_DIR = "reference_check"


class SimpleNetGateError(RuntimeError):
    """SimpleNet must not be run."""


def model_digest(repo_root: Path) -> str:
    """Return one digest over the source files of the implementation."""
    files = sorted((repo_root / "models" / MODEL / "src").glob("*.py"))
    return sha256_json([[path.name, sha256_file(path)] for path in files])


def summary_path(repo_root: Path) -> Path:
    """Return the file with the outcome of the comparison."""
    return repo_root / CHECK_DIR / "summary.json"


def gate_problem(repo_root: Path) -> Optional[str]:
    """Return why the benchmark runs must not start, or ``None``."""
    path = summary_path(repo_root)
    if not path.exists():
        return "the comparison with the official code has not been done"
    summary = read_json(path)
    if summary.get("passed") is not True:
        return "the comparison with the official code has not met the criterion"
    if summary.get("model_sha256") != model_digest(repo_root):
        return "the implementation changed since the comparison"
    return None


def check_gate(repo_root: Path) -> None:
    """Raise :class:`SimpleNetGateError` unless the comparison has passed."""
    problem = gate_problem(repo_root)
    if problem:
        raise SimpleNetGateError(
            f"SimpleNet is not run: {problem}. See tools/simplenet_check.py."
        )
