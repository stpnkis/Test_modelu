"""
Fingerprints that tie a result to its images, split, configuration and code.

All digests are SHA-256. Paths enter a digest relative to the dataset, so the
same data gives the same fingerprint on every machine.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

from shared.dataset_schema import IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)

# Directories that hold benchmark images: flat layout and MVTec AD 2 layout.
DATASET_SUBDIRS = (
    "ok",
    "nok",
    "masks",
    "train/good",
    "validation/good",
    "test_public/good",
    "test_public/bad",
    "test_public/ground_truth/bad",
)

# Splits of several seeds share images; hash each unchanged file only once.
_image_cache: Dict[Tuple[str, int, int], Dict[str, Any]] = {}


def sha256_file(path: Path) -> str:
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Return the SHA-256 of a JSON value, independent of key order."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _image_size(path: Path) -> Tuple[int | None, int | None]:
    from PIL import Image

    try:
        with Image.open(path) as img:
            return img.size
    except OSError:
        logger.warning("Cannot read image dimensions: %s", path)
        return None, None


def describe_image(path: Path) -> Dict[str, Any]:
    """Return ``sha256``, ``width`` and ``height`` of an image file."""
    real = path.resolve()
    stat = real.stat()
    key = (str(real), stat.st_size, stat.st_mtime_ns)
    if key not in _image_cache:
        width, height = _image_size(real)
        _image_cache[key] = {
            "sha256": sha256_file(real),
            "width": width,
            "height": height,
        }
    return dict(_image_cache[key])


def image_records(
    sources: Iterable[Path], names: Iterable[str], dataset_dir: Path
) -> List[Dict[str, Any]]:
    """Describe split images in the given order.

    ``name`` is the file name used in the split, ``source`` the original path
    relative to the dataset.
    """
    return [
        {
            "name": name,
            "source": source.relative_to(dataset_dir).as_posix(),
            **describe_image(source),
        }
        for source, name in zip(sources, names)
    ]


def dataset_fingerprint(dataset_dir: Path) -> str:
    """Return one digest over all images and masks of a dataset.

    It covers the whole dataset, not only the images of one split, so it is the
    same for every seed and training size.
    """
    entries = []
    for subdir in DATASET_SUBDIRS:
        directory = dataset_dir / subdir
        if not directory.is_dir():
            continue
        for path in directory.iterdir():
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                entries.append(
                    [f"{subdir}/{path.name}", describe_image(path)["sha256"]]
                )
    return sha256_json(sorted(entries))


def split_fingerprint(images: Dict[str, List[Dict[str, Any]]]) -> str:
    """Return one digest over the ordered images of every split subset."""
    return sha256_json(
        {
            role: [[r["name"], r["sha256"]] for r in rows]
            for role, rows in images.items()
        }
    )


def run_fingerprint(
    config: Dict[str, Any], manifest: Dict[str, Any], code_sha256: str
) -> Dict[str, str]:
    """Combine configuration, data and code into the fingerprint of a run."""
    parts = {
        "config_sha256": sha256_json(config),
        "dataset_sha256": manifest["dataset_sha256"],
        "split_sha256": manifest["split_sha256"],
        "code_sha256": code_sha256,
    }
    return {"run_sha256": sha256_json(parts), **parts}
