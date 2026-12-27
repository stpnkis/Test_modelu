"""
AnomalyDINO: DINOv2 feature extractor and memory bank.

Based on AnomalyDINO (Damm et al., WACV 2025). A frozen DINOv2 ViT extracts patch
features of the training images; together they form the memory bank. A test image
is scored by the cosine distances of its patches to the nearest stored patches.

The benchmark (``run_benchmark.py``) uses only ``DINOv2FeatureExtractor`` and
``BACKBONE_CONFIG``. The remaining functions are a standalone tool that stores a
memory bank as a checkpoint ``{"memory_bank": Tensor, "config": dict}``::

    python src/train.py --split-dir splits_v2/bottle/seed42/n159 --output-dir out
"""

from __future__ import annotations

import gc
import logging
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

__all__ = [
    "BACKBONE_CONFIG",
    "DEFAULT_BACKBONE",
    "DEFAULT_IMAGE_SIZE",
    "IMAGE_EXTENSIONS",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "DINOv2FeatureExtractor",
    "build_memory_bank",
    "train_anomalydino",
]

logger = logging.getLogger(__name__)

# ── Constants ────────────────────────────────────────────────────────────────

IMAGE_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}
"""File extensions recognised as images (lower-cased before comparison)."""

IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

BACKBONE_CONFIG: Dict[str, dict] = {
    "dinov2_vits14": {"hub_name": "dinov2_vits14", "feat_dim": 384, "patch_size": 14},
    "dinov2_vitb14": {"hub_name": "dinov2_vitb14", "feat_dim": 768, "patch_size": 14},
}
"""Mapping of backbone name → torch.hub model id, feature dimension, patch size."""

DEFAULT_BACKBONE: str = "dinov2_vits14"
"""Default backbone — ViT-S/14 (frozen final config for benchmark)."""

DEFAULT_IMAGE_SIZE: int = 448
"""Default input image size (448 / 14 = 32 patches per side = 1 024 per image)."""


# ── DINOv2 Feature Extractor ────────────────────────────────────────────────


class DINOv2FeatureExtractor(torch.nn.Module):
    """Extract dense patch features with a frozen DINOv2 ViT.

    The number of patches is (image size / 14)²: 256 for the 224 px baseline.
    Weights and model code come from torch.hub and are cached.
    """

    def __init__(
        self, backbone: str = DEFAULT_BACKBONE, layers: list | None = None
    ) -> None:
        super().__init__()
        if backbone not in BACKBONE_CONFIG:
            raise ValueError(
                f"Unknown backbone '{backbone}'.  Supported: {sorted(BACKBONE_CONFIG)}"
            )
        self.cfg = BACKBONE_CONFIG[backbone]
        self.feat_dim: int = self.cfg["feat_dim"]
        self.patch_size: int = self.cfg["patch_size"]
        self.layers = layers  # block indices, None = last block
        self.output_dim: int = self.feat_dim * len(layers) if layers else self.feat_dim

        logger.info(
            "Loading DINOv2 backbone: %s  (dim=%d, layers=%s, output_dim=%d)",
            backbone,
            self.feat_dim,
            layers or "last",
            self.output_dim,
        )
        self.model = torch.hub.load(
            "facebookresearch/dinov2",
            self.cfg["hub_name"],
            pretrained=True,
        )
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return patch features ``[B, h, w, D]`` for images ``[B, 3, H, W]``.

        With several layers their features are concatenated.
        """
        B, _C, H, W = x.shape
        h = H // self.patch_size
        w = W // self.patch_size

        if self.layers:
            outputs = self.model.get_intermediate_layers(
                x,
                n=self.layers,
                norm=True,
            )
            concat = torch.cat(outputs, dim=-1)  # [B, N, D*len(layers)]
            return concat.reshape(B, h, w, self.output_dim)

        tokens = self.model.forward_features(x)["x_norm_patchtokens"]  # [B, N, D]
        return tokens.reshape(B, h, w, self.feat_dim)


# ── Helpers ──────────────────────────────────────────────────────────────────


def _get_image_paths(directory: Path) -> List[Path]:
    """Return the images of a directory in sorted order."""
    return sorted(
        f
        for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


def _make_transform(image_size: int) -> transforms.Compose:
    """Use the shared transform if one has this size, else a plain resize."""
    try:
        from shared.preprocessing import build_transforms, PREPROCESSING_MODES

        for mode, cfg in PREPROCESSING_MODES.items():
            if cfg["image_size"] == image_size:
                return build_transforms(mode)
    except ImportError:
        pass
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


# ── Memory-Bank Builder ─────────────────────────────────────────────────────


@torch.no_grad()
def build_memory_bank(
    train_dir: str | Path,
    extractor: DINOv2FeatureExtractor,
    device: torch.device,
    image_size: int = DEFAULT_IMAGE_SIZE,
    transform=None,
) -> Tuple[torch.Tensor, int, int]:
    """Extract the patch features of all training images.

    Unreadable images are skipped with a warning.

    Args:
        train_dir:  Directory with training images.
        extractor:  Feature extractor on *device*.
        device:     Device for the extraction.
        image_size: Image size, divisible by the patch size.
        transform:  Overrides the default transform.

    Returns:
        ``(memory_bank, feat_h, feat_w)``; the memory bank
        ``[n_images × feat_h × feat_w, D]`` is on the CPU.

    Raises:
        FileNotFoundError: If no image can be loaded.
    """
    train_dir = Path(train_dir)
    if transform is None:
        transform = _make_transform(image_size)
    image_paths = _get_image_paths(train_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found in {train_dir}")

    logger.info("Building memory bank from %d reference images …", len(image_paths))

    all_features: List[torch.Tensor] = []
    feat_h = feat_w = 0
    skipped = 0

    for img_path in image_paths:
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            logger.warning("Skipping corrupt / unreadable image: %s", img_path)
            skipped += 1
            continue

        tensor = transform(img).unsqueeze(0).to(device)  # [1, 3, H, W]
        patch_feats = extractor(tensor)  # [1, h, w, D]
        _, feat_h, feat_w, D = patch_feats.shape
        all_features.append(patch_feats.reshape(-1, D).cpu())  # [h*w, D]

    if not all_features:
        raise FileNotFoundError(
            f"All images in {train_dir} failed to load ({skipped} skipped)."
        )

    memory_bank = torch.cat(all_features, dim=0)  # [k*h*w, D]

    logger.info(
        "Memory bank: %d patches × %d-dim  (%d images, %d×%d grid%s)",
        memory_bank.shape[0],
        memory_bank.shape[1],
        len(all_features),
        feat_h,
        feat_w,
        f", {skipped} skipped" if skipped else "",
    )
    return memory_bank, feat_h, feat_w


# ── Train (build + save) ────────────────────────────────────────────────────


def train_anomalydino(
    split_dir: str,
    output_dir: str,
    image_size: int = DEFAULT_IMAGE_SIZE,
    backbone: str = DEFAULT_BACKBONE,
) -> str:
    """Build a memory bank, store it as ``model_best.pth`` and return the path.

    Args:
        split_dir:   Split directory with ``train/ok/`` (or ``train/good/``).
        output_dir:  Directory for the checkpoint.
        image_size:  Image size, divisible by 14.
        backbone:    ``"dinov2_vits14"`` or ``"dinov2_vitb14"``.
    """
    split_dir = Path(split_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(
        "Training AnomalyDINO  |  split=%s  backbone=%s  device=%s",
        split_dir,
        backbone,
        device,
    )

    cfg = BACKBONE_CONFIG[backbone]
    if image_size % cfg["patch_size"] != 0:
        raise ValueError(
            f"image_size ({image_size}) must be divisible by "
            f"patch_size ({cfg['patch_size']})"
        )

    extractor = DINOv2FeatureExtractor(backbone).to(device)

    t0 = time.perf_counter()
    _train_dir = split_dir / "train" / "ok"
    if not _train_dir.is_dir():
        _train_dir = split_dir / "train" / "good"
    memory_bank, feat_h, feat_w = build_memory_bank(
        train_dir=_train_dir,
        extractor=extractor,
        device=device,
        image_size=image_size,
    )
    build_time = time.perf_counter() - t0
    logger.info("Build time: %.2f s", build_time)

    n_images = memory_bank.shape[0] // (feat_h * feat_w)
    checkpoint = {
        "memory_bank": memory_bank,
        "config": {
            "backbone": backbone,
            "image_size": image_size,
            "feat_dim": cfg["feat_dim"],
            "patch_size": cfg["patch_size"],
            "feat_h": feat_h,
            "feat_w": feat_w,
            "n_reference_images": n_images,
            "build_time_s": round(build_time, 4),
        },
    }
    ckpt_path = output_dir / "model_best.pth"
    torch.save(checkpoint, ckpt_path)
    logger.info("Checkpoint saved → %s", ckpt_path)

    del extractor
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return str(ckpt_path)


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Build AnomalyDINO memory bank from reference images.",
    )
    parser.add_argument(
        "--split-dir",
        required=True,
        help="Path to the dataset split (must contain train/good/)",
    )
    parser.add_argument(
        "--output-dir",
        default="experiments/train_output",
        help="Where to save model_best.pth  (default: experiments/train_output)",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=DEFAULT_IMAGE_SIZE,
        help=f"Input image size, must be divisible by 14  (default: {DEFAULT_IMAGE_SIZE})",
    )
    parser.add_argument(
        "--backbone",
        default=DEFAULT_BACKBONE,
        choices=sorted(BACKBONE_CONFIG),
        help=f"DINOv2 backbone variant  (default: {DEFAULT_BACKBONE})",
    )
    args = parser.parse_args()

    path = train_anomalydino(
        split_dir=args.split_dir,
        output_dir=args.output_dir,
        image_size=args.image_size,
        backbone=args.backbone,
    )
    print(f"\nCheckpoint: {path}")
