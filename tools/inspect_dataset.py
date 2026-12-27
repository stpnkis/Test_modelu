#!/usr/bin/env python3
"""
Report image dimensions, mask values and the alignment of a dataset.

    python tools/inspect_dataset.py --dataset pcb1
    python tools/inspect_dataset.py --dataset pcb1 --other /path/to/original/pcb1
    python tools/inspect_dataset.py --dataset pcb1 --mean-image /tmp/pcb1_mean.png

Alignment is estimated from the shift between every OK image and five of them
(phase correlation on a reduced copy). Shifts near zero mean that the parts are
always at the same place. Rotated or scaled parts give large, meaningless shifts.
Look at the mean image as well: aligned data give a sharp picture, unaligned data
a blurred one. The script only reads the dataset.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from shared.dataset_registry import get_dataset_config
from shared.dataset_schema import IMAGE_EXTENSIONS
from shared.fingerprint import DATASET_SUBDIRS

WORK_SIZE = 256  # images are compared at this width and height
N_REFERENCES = 5


def image_files(directory: Path) -> List[Path]:
    return sorted(
        p for p in directory.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def dimensions(paths: List[Path]) -> Counter:
    """Count image dimensions without decoding the images."""
    counts: Counter = Counter()
    for path in paths:
        with Image.open(path) as img:
            counts[img.size] += 1
    return counts


def _load(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        gray = img.convert("L").resize((WORK_SIZE, WORK_SIZE), Image.BILINEAR)
    return np.asarray(gray, dtype=np.float64)


def _spectrum(image: np.ndarray) -> np.ndarray:
    # The window suppresses the image border, which would otherwise dominate.
    window = np.outer(np.hanning(WORK_SIZE), np.hanning(WORK_SIZE))
    return np.fft.fft2((image - image.mean()) * window)


def estimate_shift(image: np.ndarray, reference: np.ndarray) -> Tuple[int, int]:
    """Return the shift (x, y) between two spectra in pixels of the reduced copy."""
    cross = image * np.conj(reference)
    correlation = np.fft.ifft2(cross / np.maximum(np.abs(cross), 1e-12)).real
    y, x = np.unravel_index(int(correlation.argmax()), correlation.shape)
    return tuple(int(v - WORK_SIZE if v > WORK_SIZE // 2 else v) for v in (x, y))


def alignment(paths: List[Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Return the shift of every image in % of the image size and the mean image.

    The shift of an image is the median of its distances from the reference
    images, so a single unusual reference does not matter.
    """
    selected = np.linspace(0, len(paths) - 1, min(N_REFERENCES, len(paths)))
    references = {int(i): _spectrum(_load(paths[int(i)])) for i in selected}
    mean = np.zeros((WORK_SIZE, WORK_SIZE))
    distances = []
    for i, path in enumerate(paths):
        image = _load(path)
        mean += image / len(paths)
        spectrum = _spectrum(image)
        shifts = [
            np.hypot(*estimate_shift(spectrum, reference))
            for j, reference in references.items()
            if j != i
        ]
        distances.append(np.median(shifts) if shifts else 0.0)
    return 100 * np.array(distances) / WORK_SIZE, mean


def describe_sizes(counts: Counter) -> str:
    """List the most frequent image dimensions."""
    listed = [f"{w}x{h}: {n}" for (w, h), n in counts.most_common(5)]
    more = f", {len(counts) - 5} other sizes" if len(counts) > 5 else ""
    return ", ".join(listed) + more


def report_dimensions(root: Path) -> Dict[str, Counter]:
    """Print the image dimensions of every directory of a dataset."""
    sizes = {}
    for name in DATASET_SUBDIRS:
        if (root / name).is_dir():
            sizes[name] = dimensions(image_files(root / name))
            total = sum(sizes[name].values())
            print(f"  {name:32s} {total:5d} images   {describe_sizes(sizes[name])}")
    return sizes


@dataclass
class Masks:
    """Properties of all masks of a dataset; the lists contain file names."""

    count: int = 0
    values: Counter = field(default_factory=Counter)
    coverage: List[float] = field(default_factory=list)  # % of the image
    empty: List[str] = field(default_factory=list)
    wrong_size: List[str] = field(default_factory=list)
    without_image: List[str] = field(default_factory=list)
    images_without_mask: List[str] = field(default_factory=list)


def read_masks(root: Path) -> Masks | None:
    """Read all masks and compare them with their images; ``None`` without masks."""
    for images, masks in (
        ("nok", "masks"),
        ("test_public/bad", "test_public/ground_truth/bad"),
    ):
        if not (root / masks).is_dir():
            continue
        result = Masks()
        defects = {p.stem: p for p in image_files(root / images)}
        for path in image_files(root / masks):
            with Image.open(path) as img:
                mask, size = np.asarray(img), img.size
            result.count += 1
            result.values.update(np.unique(mask).tolist())
            result.coverage.append(100 * float((mask > 0).mean()))
            if not mask.any():
                result.empty.append(path.name)
            image = defects.pop(path.stem.removesuffix("_mask"), None)
            if image is None:
                result.without_image.append(path.name)
                continue
            with Image.open(image) as img:
                if img.size != size:
                    result.wrong_size.append(path.name)
        result.images_without_mask = sorted(p.name for p in defects.values())
        return result
    return None


def report_masks(root: Path) -> None:
    """Print mask values and masks whose size differs from their image."""
    masks = read_masks(root)
    if masks is None:
        return
    values = sorted(masks.values)
    print(f"  mask values: {values[:10]} ({len(values)} different)")
    print(
        f"  empty masks: {len(masks.empty)}, size different from the image: "
        f"{len(masks.wrong_size)}"
    )
    if masks.coverage:
        print(f"  defect area: median {np.median(masks.coverage):.2f} % of the image")


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect a dataset")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--other", type=Path, help="second copy to compare with")
    parser.add_argument("--mean-image", type=Path, help="store the mean OK image")
    args = parser.parse_args(argv)

    config = get_dataset_config(args.dataset)
    root = REPO_ROOT / "datasets" / args.dataset / config.data_subdir
    print(f"{args.dataset}: image dimensions (width x height)")
    sizes = report_dimensions(root)
    if not sizes:
        print(f"No images found in {root}")
        return 2
    report_masks(root)

    ok_dir = root / ("train/good" if (root / "train/good").is_dir() else "ok")
    distance, mean = alignment(image_files(ok_dir))
    print("\nShift between the OK images, in % of the image size:")
    print(
        f"  median {np.median(distance):.2f}, 95th percentile "
        f"{np.percentile(distance, 95):.2f}, maximum {distance.max():.2f}"
    )
    if args.mean_image:
        Image.fromarray(mean.astype(np.uint8)).save(args.mean_image)
        print(f"  mean image: {args.mean_image}")

    if args.other:
        print(f"\nOther copy: {args.other}")
        other = report_dimensions(args.other)
        same = sizes == other
        print("  same dimensions" if same else "  DIFFERENT dimensions")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
