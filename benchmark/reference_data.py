"""
Allow runs of selected datasets only with the images of the original benchmark.

``tools/check_reference_data.py`` compares the local data with the original checkout
and stores the outcome in ``reference_check/data/<dataset>.json``. The functions here
refuse a run unless that check has passed for exactly the current images and splits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from shared.dataset_registry import get_dataset_config
from shared.fingerprint import dataset_fingerprint


class ReferenceDataError(RuntimeError):
    """The data are not confirmed to be those of the original benchmark."""


def record_path(repo_root: Path, dataset_id: str) -> Path:
    """Return the file that contains the outcome of the check."""
    return repo_root / "reference_check" / "data" / f"{dataset_id}.json"


def split_name(n_train: int, seed: int) -> str:
    return f"seed{seed}/n{n_train}"


def confirm_dataset(repo_root: Path, dataset_id: str) -> Dict[str, str]:
    """Return the digests of the confirmed splits, or raise ReferenceDataError."""
    path = record_path(repo_root, dataset_id)
    if not path.exists():
        raise ReferenceDataError(
            f"{dataset_id} has not been compared with the data of the original "
            f"benchmark. Run tools/check_reference_data.py first."
        )
    record = json.loads(path.read_text(encoding="utf-8"))
    if not record["passed"]:
        raise ReferenceDataError(
            f"{dataset_id} does not agree with the original benchmark: "
            f"{record['problems'][0]} (all problems: {path.relative_to(repo_root)})"
        )
    subdir = get_dataset_config(dataset_id).data_subdir
    images = repo_root / "datasets" / dataset_id / subdir
    if dataset_fingerprint(images) != record["dataset_sha256"]:
        raise ReferenceDataError(
            f"The images of {dataset_id} changed since they were compared with the "
            f"original benchmark. Repeat tools/check_reference_data.py."
        )
    return record["splits"]


def confirm_split(confirmed: Dict[str, str], manifest: Dict[str, Any]) -> None:
    """Raise ReferenceDataError unless the split is one of the confirmed ones."""
    name = split_name(manifest["n_train"], manifest["seed"])
    if confirmed.get(name) != manifest["split_sha256"]:
        reason = "differs from" if name in confirmed else "is not part of"
        raise ReferenceDataError(
            f"The split {manifest['dataset_id']}/{name} {reason} the confirmed splits "
            f"of the original benchmark."
        )
