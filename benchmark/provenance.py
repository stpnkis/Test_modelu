"""
Determine on the host which code a run uses.

Model containers have no access to git, so the commit, a dirty flag, a hash of
the code and the Docker image ID are collected here and passed to them.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List

from shared.fingerprint import sha256_file, sha256_json

# Paths whose content can influence a run. Outputs and documentation are not
# included, so finished runs do not make the working tree "dirty".
CODE_PATHS = ("benchmark", "shared", "models", "requirements.txt")


class ProvenanceError(RuntimeError):
    """The origin of the code cannot be determined."""


def _run(command: List[str], cwd: Path) -> str:
    try:
        result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    except FileNotFoundError as error:
        raise ProvenanceError(f"{command[0]} is not installed") from error
    if result.returncode != 0:
        raise ProvenanceError(f"{' '.join(command)}: {result.stderr.strip()}")
    return result.stdout.strip()


def git_state(repo_root: Path) -> Dict[str, Any]:
    """Return the commit and whether code differs from it."""
    status = ["git", "status", "--porcelain", "--untracked-files=all", "--"]
    return {
        "git_sha": _run(["git", "rev-parse", "HEAD"], repo_root),
        "git_dirty": bool(_run([*status, *CODE_PATHS], repo_root)),
    }


def code_files(repo_root: Path, model_name: str) -> List[Path]:
    """List all files that define a run of one model.

    Includes ``benchmark/config.yaml`` and the Dockerfile, requirements and
    compose file of the model.
    """
    model_dir = repo_root / "models" / model_name
    files = [repo_root / "requirements.txt"]
    for directory in (repo_root / "benchmark", repo_root / "shared", model_dir):
        for path in directory.rglob("*"):
            relative = path.relative_to(directory)
            hidden = any(
                p.startswith(".") or p == "__pycache__" for p in relative.parts
            )
            if path.is_file() and not hidden and path.suffix not in (".md", ".pyc"):
                files.append(path)
    return sorted(files)


def code_fingerprint(repo_root: Path, model_name: str) -> str:
    """Return one digest over the content of all files that define a run."""
    return sha256_json(
        [
            [path.relative_to(repo_root).as_posix(), sha256_file(path)]
            for path in code_files(repo_root, model_name)
        ]
    )


def docker_image_id(repo_root: Path, model_name: str) -> str:
    """Return the ID of the image a model runs in."""
    compose = ["docker", "compose", "-f", f"models/{model_name}/docker-compose.yml"]
    name = _run([*compose, "config", "--images"], repo_root)
    try:
        return _run(["docker", "image", "inspect", "-f", "{{.Id}}", name], repo_root)
    except ProvenanceError as error:
        raise ProvenanceError(
            f"Docker image {name} not found. Build it with: {' '.join(compose)} build"
        ) from error
