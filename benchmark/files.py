"""Read stored JSON files with an error message that names a damaged file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


class DamagedFileError(ValueError):
    """A stored JSON file cannot be read, e.g. after a power failure."""


def read_json(path: Path) -> Dict[str, Any]:
    """Return the object stored in a JSON file."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:  # also covers undecodable bytes
        raise DamagedFileError(f"{path} is damaged: {error}") from error
    if not isinstance(value, dict):
        raise DamagedFileError(f"{path} is damaged: it does not contain an object")
    return value
