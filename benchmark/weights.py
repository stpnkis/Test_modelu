"""
Pretrained backbone weights in a persistent cache.

The containers have no network and see ``container_cache/`` read-only, so every run
uses exactly the files whose digests are listed here, and the fit time contains no
download. ``tools/model_weights.py`` fills the cache once.

The digests are those of the files that the original runs downloaded: none of them has
changed since 2023 (see THIRD_PARTY_NOTICES.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

from shared.fingerprint import sha256_file, sha256_json

CACHE_DIR = "container_cache"
TORCH_CACHE = f"{CACHE_DIR}/torch"  # TORCH_HOME in the containers
HUGGINGFACE_CACHE = f"{CACHE_DIR}/huggingface"  # HF_HOME in the containers


class WeightsError(RuntimeError):
    """Weights are missing or are not the expected ones."""


@dataclass(frozen=True)
class Weights:
    """Weights of one backbone; ``pattern`` is relative to the cache directory."""

    name: str
    pattern: str
    sha256: str
    code: Optional[str] = None  # directory with model code from torch.hub


WIDE_RESNET = Weights(
    name="torchvision wide_resnet50_2 IMAGENET1K_V1",
    pattern="torch/hub/checkpoints/wide_resnet50_2-95faca4d.pth",
    sha256="95faca4d11227dddf8633dbb5ff6c8a9003c1aa5b8945c73834b8007b10950b8",
)
WEIGHTS = {
    "patchcore": Weights(
        name="timm/resnet50.a1_in1k",
        pattern="huggingface/hub/models--timm--resnet50.a1_in1k/snapshots/*/"
        "model.safetensors",
        sha256="773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb",
    ),
    "rd_plus_plus": WIDE_RESNET,
    "simplenet": WIDE_RESNET,
    "anomalydino": Weights(
        name="facebookresearch/dinov2 dinov2_vits14",
        pattern="torch/hub/checkpoints/dinov2_vits14_pretrain.pth",
        sha256="b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9",
        code="torch/hub/facebookresearch_dinov2_main",
    ),
}

_digests: Dict[Tuple[str, int, int], str] = {}


def create_cache(repo_root: Path) -> None:
    """Create the mounted directories; Docker would create them as root."""
    for directory in (TORCH_CACHE, HUGGINGFACE_CACHE):
        (repo_root / directory).mkdir(parents=True, exist_ok=True)


def _digest(path: Path) -> str:
    """Hash a file, but every unchanged file only once per process."""
    real = path.resolve()
    stat = real.stat()
    key = (str(real), stat.st_size, stat.st_mtime_ns)
    if key not in _digests:
        _digests[key] = sha256_file(real)
    return _digests[key]


def code_digest(directory: Path) -> str:
    """Return one digest over the Python files of a torch.hub repository."""
    return sha256_json(
        sorted(
            [path.relative_to(directory).as_posix(), _digest(path)]
            for path in directory.rglob("*.py")
        )
    )


def check_weights(repo_root: Path, model_name: str) -> Dict[str, str]:
    """Return name and digest of the cached weights, or raise WeightsError."""
    expected = WEIGHTS[model_name]
    cache = repo_root / CACHE_DIR
    files = [path for path in cache.glob(expected.pattern) if path.exists()]
    advice = "Run tools/model_weights.py."
    if not files:
        raise WeightsError(f"{expected.name} is not in {CACHE_DIR}/. {advice}")
    for path in files:
        if _digest(path) != expected.sha256:
            raise WeightsError(
                f"{path.relative_to(repo_root)} is not the expected file. Move "
                f"{CACHE_DIR}/ away. {advice}"
            )
    record = {"name": expected.name, "sha256": expected.sha256}
    if expected.code:
        code = cache / expected.code
        if not (code / "hubconf.py").exists():
            raise WeightsError(f"The code of {expected.name} is not cached. {advice}")
        record["code_sha256"] = code_digest(code)
    return record
