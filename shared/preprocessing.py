"""
Image and mask transforms, identical for all models.

Modes:
    ``baseline``       Resize(256) → CenterCrop(224) → Normalize (default)
    ``high_accuracy``  Resize(448×448) → Normalize
    ``edge_safe``      Resize the longest edge to 224 and pad → Normalize

Masks get the same geometry with nearest-neighbour interpolation.
"""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF

# ── ImageNet constants ───────────────────────────────────────────────────────

IMAGENET_MEAN: List[float] = [0.485, 0.456, 0.406]
IMAGENET_STD: List[float] = [0.229, 0.224, 0.225]

# ── Mode configurations ─────────────────────────────────────────────────────

PREPROCESSING_MODES = {
    "baseline": {
        "resize_shortest_edge": 256,
        "center_crop": 224,
        "image_size": 224,
    },
    "high_accuracy": {
        "resize_square": 448,
        "center_crop": None,
        "image_size": 448,
    },
    "edge_safe": {
        "keep_aspect_ratio": True,
        "pad_to_square": True,
        "target_size": 224,
        "center_crop": None,
        "image_size": 224,
    },
}


def get_image_size(mode: str = "baseline") -> int:
    """Return the final image size for the given mode."""
    if mode not in PREPROCESSING_MODES:
        raise ValueError(
            f"Unknown preprocessing mode '{mode}'. "
            f"Available: {sorted(PREPROCESSING_MODES)}"
        )
    return PREPROCESSING_MODES[mode]["image_size"]


# ── Edge-safe helpers ────────────────────────────────────────────────────────


class ResizeKeepAspectAndPad:
    """Resize the longest edge to *target_size*, then pad to a square."""

    def __init__(self, target_size: int, fill: int = 0):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img: torch.Tensor | "PIL.Image.Image"):
        from PIL import Image

        if isinstance(img, Image.Image):
            w, h = img.size
            scale = self.target_size / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            img = TF.resize(img, [new_h, new_w])
            pad_w = self.target_size - new_w
            pad_h = self.target_size - new_h
            padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
            img = TF.pad(img, padding, fill=self.fill)
            return img
        _, h, w = img.shape
        scale = self.target_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = TF.resize(img, [new_h, new_w])
        pad_w = self.target_size - new_w
        pad_h = self.target_size - new_h
        padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
        img = TF.pad(img, padding, fill=self.fill)
        return img


class MaskResizeKeepAspectAndPad:
    """Same geometry as ``ResizeKeepAspectAndPad`` but nearest interpolation."""

    def __init__(self, target_size: int, fill: int = 0):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img):
        from PIL import Image

        if isinstance(img, Image.Image):
            w, h = img.size
            scale = self.target_size / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            img = img.resize((new_w, new_h), Image.NEAREST)
            pad_w = self.target_size - new_w
            pad_h = self.target_size - new_h
            padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
            img = TF.pad(img, padding, fill=self.fill)
            return img
        _, h, w = img.shape
        scale = self.target_size / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        img = TF.resize(img, [new_h, new_w], interpolation=T.InterpolationMode.NEAREST)
        pad_w = self.target_size - new_w
        pad_h = self.target_size - new_h
        padding = [pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2]
        img = TF.pad(img, padding, fill=self.fill)
        return img


def _ensure_pil_rgb(img):
    """Convert a PIL image, tensor or array to an RGB PIL image."""
    from PIL import Image
    import numpy as np

    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, torch.Tensor):
        if img.ndim == 3:
            arr = img.permute(1, 2, 0).cpu().numpy()
        else:
            arr = img.cpu().numpy()
        if arr.dtype != np.uint8:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    if isinstance(img, np.ndarray):
        if img.dtype != np.uint8:
            img = (img * 255).clip(0, 255).astype(np.uint8)
        return Image.fromarray(img).convert("RGB")
    raise TypeError(f"Unexpected image type: {type(img)}")


# ── Public API ───────────────────────────────────────────────────────────────


def build_transforms(mode: str = "baseline") -> T.Compose:
    """Build the deterministic image transform of a preprocessing mode.

    Args:
        mode: One of ``"baseline"``, ``"high_accuracy"``, ``"edge_safe"``.
    """
    if mode not in PREPROCESSING_MODES:
        raise ValueError(
            f"Unknown preprocessing mode '{mode}'. "
            f"Available: {sorted(PREPROCESSING_MODES)}"
        )

    steps: list = [T.Lambda(_ensure_pil_rgb)]

    if mode == "baseline":
        steps.append(T.Resize(256, interpolation=T.InterpolationMode.BILINEAR))
        steps.append(T.CenterCrop(224))
    elif mode == "high_accuracy":
        steps.append(T.Resize((448, 448), interpolation=T.InterpolationMode.BILINEAR))
    elif mode == "edge_safe":
        steps.append(ResizeKeepAspectAndPad(224))

    steps.append(T.ToTensor())
    steps.append(T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))

    return T.Compose(steps)


def build_mask_transforms(mode: str = "baseline") -> T.Compose:
    """Build the mask transform with the geometry of the image transform."""
    if mode not in PREPROCESSING_MODES:
        raise ValueError(
            f"Unknown preprocessing mode '{mode}'. "
            f"Available: {sorted(PREPROCESSING_MODES)}"
        )

    steps: list = [T.Grayscale(num_output_channels=1)]

    if mode == "baseline":
        steps.append(T.Resize(256, interpolation=T.InterpolationMode.NEAREST))
        steps.append(T.CenterCrop(224))
    elif mode == "high_accuracy":
        steps.append(T.Resize((448, 448), interpolation=T.InterpolationMode.NEAREST))
    elif mode == "edge_safe":
        steps.append(MaskResizeKeepAspectAndPad(224))

    steps.append(T.ToTensor())
    return T.Compose(steps)


# ── Pipeline validation ──────────────────────────────────────────────────────


def validate_transform_pipeline(pipeline: T.Compose) -> None:
    """Raise ``RuntimeError`` if an image would be preprocessed twice.

    Checks that Normalize, Resize and CenterCrop appear at most once.
    """
    counts = {"Normalize": 0, "Resize": 0, "CenterCrop": 0}

    for t in pipeline.transforms:
        cls_name = type(t).__name__
        if cls_name in counts:
            counts[cls_name] += 1
        if isinstance(t, T.Compose):
            for inner in t.transforms:
                inner_name = type(inner).__name__
                if inner_name in counts:
                    counts[inner_name] += 1

    duplicates = {k: v for k, v in counts.items() if v > 1}
    if duplicates:
        raise RuntimeError(
            f"Benchmark pipeline validation failed: duplicate transforms "
            f"detected: {duplicates}. This indicates double preprocessing. "
            f"All models must use shared/preprocessing.build_transforms() "
            f"as the single source of truth."
        )


def log_transform_pipeline(pipeline: T.Compose, model_name: str) -> None:
    """Log the transforms that a model uses."""
    import logging

    _logger = logging.getLogger(__name__)
    steps = [f"  {i}: {t}" for i, t in enumerate(pipeline.transforms)]
    _logger.info(
        "Effective transform pipeline for %s:\n%s", model_name, "\n".join(steps)
    )


def build_geometric_transforms(mode: str = "baseline") -> T.Compose:
    """Build only the geometric part, without ToTensor and Normalize.

    RD++ adds noise between the geometric transform and the normalization.
    """
    if mode not in PREPROCESSING_MODES:
        raise ValueError(
            f"Unknown preprocessing mode '{mode}'. "
            f"Available: {sorted(PREPROCESSING_MODES)}"
        )

    steps: list = [T.Lambda(lambda img: img.convert("RGB"))]

    if mode == "baseline":
        steps.append(T.Resize(256, interpolation=T.InterpolationMode.BILINEAR))
        steps.append(T.CenterCrop(224))
    elif mode == "high_accuracy":
        steps.append(T.Resize((448, 448), interpolation=T.InterpolationMode.BILINEAR))
    elif mode == "edge_safe":
        steps.append(ResizeKeepAspectAndPad(224))

    return T.Compose(steps)
