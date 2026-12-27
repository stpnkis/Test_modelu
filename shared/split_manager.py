"""
Deterministic split manager: the only source of train/val/test splits.

Every split is a directory tree with a JSON manifest that all models consume:

    train/ok/      normal images for training
    val/ok/        normal images for threshold calibration
    test/ok/       normal images for evaluation
    test/nok/      defective images for evaluation

Split policies (see ``shared/dataset_registry.py``):

  ``official_test`` (MVTec AD):
      The published test set is kept as is; val/ok is taken from the published
      training images.

  ``positional_holdout`` (VisA PCB1):
      Same procedure, but the test images are simply the last ones in sorted
      order. This is NOT the published VisA split.

  ``custom_holdout`` (Kaggle Casting):
      test/ok and val/ok are drawn from the OK pool with the seed.

  ``fixed_official`` (MVTec AD 2):
      Published train, validation and public test sets are used unchanged.

For a fixed ``(dataset_id, seed)`` val and test do not depend on ``n_train``,
and the training subsets are nested.

An existing split is never replaced silently, see ``create_split``.
"""

from __future__ import annotations

import json
import logging
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from shared.dataset_schema import IMAGE_EXTENSIONS
from shared.dataset_registry import get_dataset_config, DatasetConfig
from shared.fingerprint import (
    dataset_fingerprint,
    describe_image,
    image_records,
    split_fingerprint,
)

logger = logging.getLogger(__name__)


class SplitExistsError(RuntimeError):
    """An existing split differs from the requested one and is kept."""


def _list_images(directory: Path) -> List[Path]:
    """Return sorted image files from *directory*."""
    return sorted(
        f
        for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


# ── Link helpers ─────────────────────────────────────────────────────────────


def _create_link(src: Path, dst: Path, mode: str) -> None:
    """Create a link from *src* to *dst* using *mode* with auto-fallback."""
    try:
        if mode == "symlink":
            # Use relative symlinks so they resolve correctly both on the
            # host and inside Docker containers (where mount points differ).
            rel = os.path.relpath(src, dst.parent)
            dst.symlink_to(rel)
        elif mode == "hardlink":
            os.link(src, dst)
        elif mode == "copy":
            shutil.copy2(src, dst)
        else:
            raise ValueError(f"Unknown link_mode: {mode}")
    except OSError:
        # Fallback chain: symlink → hardlink → copy
        if mode == "symlink":
            try:
                os.link(src, dst)
            except OSError:
                shutil.copy2(src, dst)
        elif mode == "hardlink":
            shutil.copy2(src, dst)


# ── Manifest I/O ─────────────────────────────────────────────────────────────


def save_manifest(manifest: Dict[str, Any], path: Path) -> None:
    """Save split manifest as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Split manifest saved → %s", path)


def load_manifest(path: Path) -> Dict[str, Any]:
    """Load and return a split manifest."""
    with open(path) as f:
        return json.load(f)


# ── Main API ─────────────────────────────────────────────────────────────────


def create_split(
    dataset_dir: str | Path,
    splits_root: str | Path,
    dataset_id: str,
    n_train: int,
    seed: int = 42,
    link_mode: str = "symlink",
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Create a deterministic train/val/test split and write a JSON manifest.

    If the split already exists with the same images, it is kept and its manifest
    is returned. If it differs, the call fails unless ``overwrite`` is set.

    Dispatches to the correct split policy based on the dataset registry.

    The few-shot invariant is guaranteed: for a fixed ``(dataset_id, seed)``,
    the val and test pools are determined first and remain constant.
    Only ``train/ok`` varies with ``n_train``.

    Few-shot subsets are nested: k=10 ⊂ k=25 ⊂ k=50 ⊂ ... ⊂ k=full.

    Args:
        dataset_dir:  Root of the dataset (contains ``ok/``, ``nok/``).
        splits_root:  Root directory for all splits.
        dataset_id:   Unique name for this dataset.
        n_train:      Number of OK images for the training set.
        seed:         Random seed for reproducibility.
        link_mode:    ``"symlink"`` | ``"hardlink"`` | ``"copy"`` with
                      automatic fallback.
        overwrite:    Replace an existing split that differs.

    Returns:
        The manifest dictionary (also saved to disk).

    Raises:
        ValueError:  If there are not enough OK images.
        KeyError:    If dataset_id is not in the registry.
        SplitExistsError: If a different split already exists.
    """
    cfg = get_dataset_config(dataset_id)

    # Resolve data_subdir (e.g. datasets/can/can/ for MVTec AD 2)
    if cfg.data_subdir:
        dataset_dir = str(Path(dataset_dir) / cfg.data_subdir)

    if cfg.split_policy in ("official_test", "positional_holdout"):
        return _create_split_official_test(
            dataset_dir,
            splits_root,
            dataset_id,
            n_train,
            seed,
            link_mode,
            cfg,
            overwrite,
        )
    elif cfg.split_policy == "custom_holdout":
        return _create_split_custom_holdout(
            dataset_dir,
            splits_root,
            dataset_id,
            n_train,
            seed,
            link_mode,
            cfg,
            overwrite,
        )
    elif cfg.split_policy == "fixed_official":
        return _create_split_fixed_official(
            dataset_dir,
            splits_root,
            dataset_id,
            n_train,
            seed,
            link_mode,
            cfg,
            overwrite,
        )
    else:
        raise ValueError(f"Unknown split policy: {cfg.split_policy}")


def _create_split_official_test(
    dataset_dir: str | Path,
    splits_root: str | Path,
    dataset_id: str,
    n_train: int,
    seed: int,
    link_mode: str,
    cfg: DatasetConfig,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Split for ``official_test`` and ``positional_holdout`` datasets.

    The test images do not depend on the seed. val/ok and train/ok are taken
    from the remaining OK images only:

      1. Separate test and training images by filename prefix, or by position
         in sorted order if the files have no prefix.
      2. Shuffle the training images with the seed.
      3. val/ok = first ``val_ok_count`` images.
      4. train/ok = next ``n_train`` images, so smaller subsets are nested.
      5. test/nok = all NOK images.
    """
    dataset_dir = Path(dataset_dir).resolve()
    splits_root = Path(splits_root)

    if n_train < 1:
        raise ValueError(f"n_train must be >= 1, got {n_train}.")

    ok_images = _list_images(dataset_dir / "ok")
    nok_images = _list_images(dataset_dir / "nok")

    # ── Verify total OK count against registry ───────────────────────
    total_ok = len(ok_images)
    expected_ok = cfg.official_train_ok + cfg.official_test_ok
    if total_ok != expected_ok:
        raise ValueError(
            f"Dataset '{dataset_id}': expected {expected_ok} OK images "
            f"({cfg.official_train_ok} train + {cfg.official_test_ok} test), "
            f"found {total_ok}. Check dataset or update registry."
        )

    # ── Separate training and test images ────────────────────────────
    # MVTec files are named train_*.png and test_*.png. The prefix has to decide,
    # because "test_" sorts before "train_" and slicing by position would mix the
    # two groups. Datasets without prefixes use the last images as the test set.
    test_prefix_ok = [f for f in ok_images if f.name.startswith("test_")]
    train_prefix_ok = [f for f in ok_images if f.name.startswith("train_")]
    all_covered_by_prefix = len(test_prefix_ok) + len(train_prefix_ok) == total_ok

    if all_covered_by_prefix and test_prefix_ok and train_prefix_ok:
        official_test_ok = test_prefix_ok
        official_train_pool = train_prefix_ok
        logger.info(
            "Official split [%s]: prefix detection — train_*=%d  test_*=%d",
            dataset_id,
            len(official_train_pool),
            len(official_test_ok),
        )
    else:
        official_train_pool = ok_images[: cfg.official_train_ok]
        official_test_ok = ok_images[cfg.official_train_ok :]
        logger.warning(
            "Positional split [%s]: no test_/train_ prefix found, the last images "
            "in sorted order are the test set (train=%d, test=%d).",
            dataset_id,
            len(official_train_pool),
            len(official_test_ok),
        )

    # ── Validate pool sizes against registry ─────────────────────────
    if len(official_test_ok) != cfg.official_test_ok:
        raise ValueError(
            f"Dataset '{dataset_id}': official test_ok size mismatch — "
            f"detected {len(official_test_ok)} files, registry expects "
            f"{cfg.official_test_ok}. Check dataset filenames or registry."
        )
    if len(official_train_pool) != cfg.official_train_ok:
        raise ValueError(
            f"Dataset '{dataset_id}': official train_ok pool size mismatch — "
            f"detected {len(official_train_pool)} files, registry expects "
            f"{cfg.official_train_ok}. Check dataset filenames or registry."
        )

    logger.info(
        "Test images [%s]: %d OK + %d NOK (independent of the seed)",
        cfg.split_policy,
        len(official_test_ok),
        len(nok_images),
    )

    # ── Deterministic shuffle of train pool only ─────────────────────
    rng = random.Random(seed)
    shuffled_train = official_train_pool.copy()
    rng.shuffle(shuffled_train)

    # ── Pool allocation (few-shot invariant) ─────────────────────────
    val_ok_count = cfg.val_ok_count
    needed = val_ok_count + n_train
    if needed > len(shuffled_train):
        raise ValueError(
            f"Not enough train/ok images: need val={val_ok_count} + "
            f"train={n_train} = {needed}, have {len(shuffled_train)} "
            f"in the official train pool for '{dataset_id}'."
        )

    val_ok = shuffled_train[:val_ok_count]
    train_ok = shuffled_train[val_ok_count : val_ok_count + n_train]

    _validate_official_test_provenance(
        dataset_id=dataset_id,
        train_ok=train_ok,
        val_ok=val_ok,
        test_ok=official_test_ok,
    )

    return _write_split(
        dataset_dir=dataset_dir,
        splits_root=splits_root,
        dataset_id=dataset_id,
        n_train=n_train,
        seed=seed,
        link_mode=link_mode,
        train_ok=train_ok,
        val_ok=val_ok,
        test_ok=official_test_ok,
        nok_images=nok_images,
        split_policy=cfg.split_policy,
        overwrite=overwrite,
    )


def _validate_official_test_provenance(
    *,
    dataset_id: str,
    train_ok: List[Path],
    val_ok: List[Path],
    test_ok: List[Path],
) -> None:
    """Raise ValueError if training and test images are mixed.

    Checks that no ``train_*`` file is in test/ok, no ``test_*`` file is in
    train/ok or val/ok, and that the three sets are disjoint.
    """
    test_names = {p.name for p in test_ok}
    train_names = {p.name for p in train_ok}
    val_names = {p.name for p in val_ok}

    bad = [p.name for p in test_ok if p.name.startswith("train_")]
    if bad:
        raise ValueError(
            f"Dataset '{dataset_id}': {len(bad)} train_* file(s) found in "
            f"test_ok — official test pool is contaminated: {bad[:5]}"
        )
    bad = [p.name for p in train_ok if p.name.startswith("test_")]
    if bad:
        raise ValueError(
            f"Dataset '{dataset_id}': {len(bad)} test_* file(s) found in "
            f"train_ok — official test images leaked into training: {bad[:5]}"
        )
    bad = [p.name for p in val_ok if p.name.startswith("test_")]
    if bad:
        raise ValueError(
            f"Dataset '{dataset_id}': {len(bad)} test_* file(s) found in "
            f"val_ok — official test images leaked into validation: {bad[:5]}"
        )

    tv = train_names & val_names
    if tv:
        raise ValueError(
            f"Dataset '{dataset_id}': train_ok and val_ok overlap "
            f"({len(tv)} file(s)): {sorted(tv)[:5]}"
        )
    tt = train_names & test_names
    if tt:
        raise ValueError(
            f"Dataset '{dataset_id}': train_ok and test_ok overlap "
            f"({len(tt)} file(s)): {sorted(tt)[:5]}"
        )
    vt = val_names & test_names
    if vt:
        raise ValueError(
            f"Dataset '{dataset_id}': val_ok and test_ok overlap "
            f"({len(vt)} file(s)): {sorted(vt)[:5]}"
        )


def _create_split_custom_holdout(
    dataset_dir: str | Path,
    splits_root: str | Path,
    dataset_id: str,
    n_train: int,
    seed: int,
    link_mode: str,
    cfg: DatasetConfig,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Split for datasets without a published test set (Kaggle Casting).

    All OK images are shuffled with the seed and divided into test/ok, val/ok and
    train/ok. The test set therefore differs between seeds, but not between
    ``n_train`` values. test/nok = all NOK images.
    """
    dataset_dir = Path(dataset_dir).resolve()
    splits_root = Path(splits_root)

    if n_train < 1:
        raise ValueError(f"n_train must be >= 1, got {n_train}.")

    ok_images = _list_images(dataset_dir / "ok")
    nok_images = _list_images(dataset_dir / "nok")

    # ── Deterministic shuffle ────────────────────────────────────────
    rng = random.Random(seed)
    shuffled = ok_images.copy()
    rng.shuffle(shuffled)

    # ── Pool allocation (few-shot invariant) ─────────────────────────
    test_ok_count = cfg.custom_test_ok_count
    val_ok_count = cfg.val_ok_count
    needed = test_ok_count + val_ok_count + n_train
    if needed > len(shuffled):
        raise ValueError(
            f"Not enough OK images for '{dataset_id}': need "
            f"test={test_ok_count} + val={val_ok_count} + train={n_train} "
            f"= {needed}, have {len(shuffled)}."
        )

    test_ok = shuffled[:test_ok_count]
    val_ok = shuffled[test_ok_count : test_ok_count + val_ok_count]
    train_ok = shuffled[
        test_ok_count + val_ok_count : test_ok_count + val_ok_count + n_train
    ]

    return _write_split(
        dataset_dir=dataset_dir,
        splits_root=splits_root,
        dataset_id=dataset_id,
        n_train=n_train,
        seed=seed,
        link_mode=link_mode,
        train_ok=train_ok,
        val_ok=val_ok,
        test_ok=test_ok,
        nok_images=nok_images,
        split_policy="custom_holdout",
        overwrite=overwrite,
    )


def _create_split_fixed_official(
    dataset_dir: str | Path,
    splits_root: str | Path,
    dataset_id: str,
    n_train: int,
    seed: int,
    link_mode: str,
    cfg: DatasetConfig,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Split for datasets with published train/val/test sets (MVTec AD 2).

    Validation and test images are identical for all seeds. The seed only selects
    the training subset when ``n_train`` is smaller than the full training set, so
    with full training data all seeds use the same images.

    Expected layout::

        <dataset_dir>/train/good/
        <dataset_dir>/validation/good/
        <dataset_dir>/test_public/good/
        <dataset_dir>/test_public/bad/
        <dataset_dir>/test_public/ground_truth/bad/   (masks, optional)
    """
    dataset_dir = Path(dataset_dir).resolve()
    splits_root = Path(splits_root)

    if n_train < 1:
        raise ValueError(f"n_train must be >= 1, got {n_train}.")

    # ── Read from MVTec AD 2 structure ───────────────────────────────
    train_all = _list_images(dataset_dir / "train" / "good")
    val_ok = _list_images(dataset_dir / "validation" / "good")
    test_ok = _list_images(dataset_dir / "test_public" / "good")
    nok_images = _list_images(dataset_dir / "test_public" / "bad")

    # ── Validate counts against registry ─────────────────────────────
    if len(train_all) != cfg.official_train_ok:
        raise ValueError(
            f"Dataset '{dataset_id}': expected {cfg.official_train_ok} train/good "
            f"images, found {len(train_all)}."
        )
    if len(val_ok) != cfg.val_ok_count:
        raise ValueError(
            f"Dataset '{dataset_id}': expected {cfg.val_ok_count} validation/good "
            f"images, found {len(val_ok)}."
        )
    if len(test_ok) != cfg.official_test_ok:
        raise ValueError(
            f"Dataset '{dataset_id}': expected {cfg.official_test_ok} test_public/good "
            f"images, found {len(test_ok)}."
        )
    if len(nok_images) != cfg.total_nok:
        raise ValueError(
            f"Dataset '{dataset_id}': expected {cfg.total_nok} test_public/bad "
            f"images, found {len(nok_images)}."
        )

    # ── Select training subset ───────────────────────────────────────
    if n_train > len(train_all):
        raise ValueError(
            f"Not enough train images for '{dataset_id}': "
            f"requested {n_train}, have {len(train_all)}."
        )

    if n_train < len(train_all):
        rng = random.Random(seed)
        shuffled = train_all.copy()
        rng.shuffle(shuffled)
        train_ok = sorted(shuffled[:n_train])
    else:
        train_ok = train_all

    logger.info(
        "Fixed official split [%s]: train=%d/%d  val=%d  test_ok=%d  test_nok=%d",
        dataset_id,
        len(train_ok),
        len(train_all),
        len(val_ok),
        len(test_ok),
        len(nok_images),
    )

    # ── Masks: MVTec AD 2 stores them with _mask suffix ──────────────
    masks_dir = dataset_dir / "test_public" / "ground_truth" / "bad"
    mask_stem_transform = None
    if masks_dir.is_dir():

        def _strip_mask_suffix(stem: str) -> str:
            if stem.endswith("_mask"):
                return stem[:-5]
            return stem

        mask_stem_transform = _strip_mask_suffix

    return _write_split(
        dataset_dir=dataset_dir,
        splits_root=splits_root,
        dataset_id=dataset_id,
        n_train=n_train,
        seed=seed,
        link_mode=link_mode,
        train_ok=train_ok,
        val_ok=val_ok,
        test_ok=test_ok,
        nok_images=nok_images,
        split_policy="fixed_official",
        masks_dir=masks_dir,
        mask_stem_transform=mask_stem_transform,
        overwrite=overwrite,
    )


def _write_split(
    *,
    dataset_dir: Path,
    splits_root: Path,
    dataset_id: str,
    n_train: int,
    seed: int,
    link_mode: str,
    train_ok: List[Path],
    val_ok: List[Path],
    test_ok: List[Path],
    nok_images: List[Path],
    split_policy: str,
    masks_dir: Optional[Path] = None,
    mask_stem_transform: Optional[Any] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Build the split directory tree, link the files and write the manifest.

    Args:
        masks_dir: Override default mask source (dataset_dir/masks).
        mask_stem_transform: Callable to transform mask stems to match NOK
            stems (e.g. strip ``_mask`` suffix for MVTec AD 2).
    """
    split_dir = splits_root / dataset_id / f"seed{seed}" / f"n{n_train}"

    # Build next to the final location: an existing split stays untouched until
    # the new one is complete, and relative symlinks survive the rename.
    staging_dir = split_dir.with_name(f".{split_dir.name}.staging")
    if staging_dir.exists():
        shutil.rmtree(staging_dir)

    dirs = {
        "train_ok": staging_dir / "train" / "ok",
        "val_ok": staging_dir / "val" / "ok",
        "test_ok": staging_dir / "test" / "ok",
        "test_nok": staging_dir / "test" / "nok",
    }
    for d in dirs.values():
        d.mkdir(parents=True)

    # Masks (optional)
    masks_src = masks_dir if masks_dir is not None else dataset_dir / "masks"
    has_masks = masks_src.is_dir() and any(masks_src.iterdir())
    if has_masks:
        test_masks_dir = staging_dir / "test" / "masks"
        test_masks_dir.mkdir(parents=True)

    # ── Link files ───────────────────────────────────────────────────
    def _link_files(file_list: List[Path], dest_dir: Path) -> List[str]:
        names = []
        for f in file_list:
            # Normalize extension to lowercase so anomalib recognises files
            # whose originals use uppercase extensions (e.g. .JPG → .jpg).
            norm_name = f.stem + f.suffix.lower()
            _create_link(f, dest_dir / norm_name, link_mode)
            names.append(norm_name)
        return names

    train_names = _link_files(train_ok, dirs["train_ok"])
    val_names = _link_files(val_ok, dirs["val_ok"])
    test_ok_names = _link_files(test_ok, dirs["test_ok"])
    test_nok_names = _link_files(nok_images, dirs["test_nok"])

    # Link masks for NOK test images
    if has_masks:
        nok_stems = {p.stem for p in nok_images}
        for mask_path in sorted(masks_src.iterdir()):
            if not mask_path.is_file():
                continue
            mask_stem = mask_path.stem
            if mask_stem_transform:
                mask_stem = mask_stem_transform(mask_stem)
            if mask_stem in nok_stems:
                norm_mask = mask_stem + mask_path.suffix.lower()
                _create_link(mask_path, test_masks_dir / norm_mask, link_mode)

    # ── Manifest ─────────────────────────────────────────────────────
    images = {
        "train_ok": image_records(train_ok, train_names, dataset_dir),
        "val_ok": image_records(val_ok, val_names, dataset_dir),
        "test_ok": image_records(test_ok, test_ok_names, dataset_dir),
        "test_nok": image_records(nok_images, test_nok_names, dataset_dir),
    }
    manifest = {
        "dataset_id": dataset_id,
        "seed": seed,
        "n_train": n_train,
        "link_mode": link_mode,
        "split_policy": split_policy,
        "split_dir": str(split_dir),
        "has_masks": has_masks,
        "counts": {
            "train_ok": len(train_names),
            "val_ok": len(val_names),
            "test_ok": len(test_ok_names),
            "test_nok": len(test_nok_names),
            "test_total": len(test_ok_names) + len(test_nok_names),
        },
        "files": {
            "train_ok": train_names,
            "val_ok": val_names,
            "test_ok": test_ok_names,
            "test_nok": test_nok_names,
        },
        "dataset_sha256": dataset_fingerprint(dataset_dir),
        "split_sha256": split_fingerprint(images),
        "images": images,
    }

    save_manifest(manifest, staging_dir / "manifest.json")
    manifest = _publish_split(staging_dir, split_dir, manifest, overwrite)

    logger.info(
        "Split ready [%s]: train=%d  val=%d  test_ok=%d  test_nok=%d",
        split_policy,
        len(train_names),
        len(val_names),
        len(test_ok_names),
        len(test_nok_names),
    )
    return manifest


# Fields that may differ between two splits with the same content.
_LOCATION_FIELDS = ("split_dir", "link_mode")


def _split_content(split_dir: Path) -> Dict[str, str]:
    """Map every file of a split, except the manifest, to its SHA-256."""
    return {
        path.relative_to(split_dir).as_posix(): (
            describe_image(path)["sha256"] if path.exists() else "missing"
        )
        for path in split_dir.rglob("*")
        if path.is_symlink() or path.is_file()
        if path.name != "manifest.json"
    }


def _same_split(existing_dir: Path, new_dir: Path, new: Dict[str, Any]) -> bool:
    """Compare an existing split with a new one, manifest and files."""
    manifest_path = existing_dir / "manifest.json"
    if not manifest_path.exists():
        return False
    existing = load_manifest(manifest_path)
    for field in _LOCATION_FIELDS:
        existing.pop(field, None)
    expected = {k: v for k, v in new.items() if k not in _LOCATION_FIELDS}
    return existing == expected and _split_content(existing_dir) == _split_content(
        new_dir
    )


def _publish_split(
    staging_dir: Path, split_dir: Path, manifest: Dict[str, Any], overwrite: bool
) -> Dict[str, Any]:
    """Move a finished split into place without replacing a different one."""
    if split_dir.exists():
        if _same_split(split_dir, staging_dir, manifest):
            shutil.rmtree(staging_dir)
            logger.info("Existing split is identical, keeping %s", split_dir)
            return load_manifest(split_dir / "manifest.json")
        if not overwrite:
            shutil.rmtree(staging_dir)
            raise SplitExistsError(
                f"Split {split_dir} already exists and differs from the requested "
                f"one (changed dataset, changed files or incomplete split). "
                f"Nothing was changed. Use --overwrite-splits to replace it."
            )
        logger.warning("Replacing existing split %s", split_dir)
        shutil.rmtree(split_dir)
    staging_dir.rename(split_dir)
    return manifest


def get_split_dir(
    splits_root: str | Path,
    dataset_id: str,
    seed: int,
    n_train: int,
) -> Path:
    """Return the expected split directory path."""
    return Path(splits_root) / dataset_id / f"seed{seed}" / f"n{n_train}"


def load_split_manifest(
    splits_root: str | Path,
    dataset_id: str,
    seed: int,
    n_train: int,
) -> Dict[str, Any]:
    """Load a previously created split manifest."""
    split_dir = get_split_dir(splits_root, dataset_id, seed, n_train)
    return load_manifest(split_dir / "manifest.json")


def validate_split_invariance(
    splits_root: str | Path,
    dataset_id: str,
    seed: int,
    n_train_values: List[int],
) -> None:
    """Validate the few-shot invariant: for a fixed (dataset_id, seed),
    val and test must be identical across all n_train values.

    Raises:
        RuntimeError: If val or test files differ across n_train values.
    """
    if len(n_train_values) < 2:
        return

    ref_n = n_train_values[0]
    ref_manifest = load_split_manifest(splits_root, dataset_id, seed, ref_n)
    ref_val = sorted(ref_manifest["files"]["val_ok"])
    ref_test_ok = sorted(ref_manifest["files"]["test_ok"])
    ref_test_nok = sorted(ref_manifest["files"]["test_nok"])

    for n in n_train_values[1:]:
        m = load_split_manifest(splits_root, dataset_id, seed, n)
        val = sorted(m["files"]["val_ok"])
        test_ok = sorted(m["files"]["test_ok"])
        test_nok = sorted(m["files"]["test_nok"])

        if val != ref_val:
            raise RuntimeError(
                f"Split invariance violated: val/ok differs between "
                f"n_train={ref_n} and n_train={n} for "
                f"dataset={dataset_id}, seed={seed}."
            )
        if test_ok != ref_test_ok:
            raise RuntimeError(
                f"Split invariance violated: test/ok differs between "
                f"n_train={ref_n} and n_train={n} for "
                f"dataset={dataset_id}, seed={seed}."
            )
        if test_nok != ref_test_nok:
            raise RuntimeError(
                f"Split invariance violated: test/nok differs between "
                f"n_train={ref_n} and n_train={n} for "
                f"dataset={dataset_id}, seed={seed}."
            )

    logger.info(
        "Split invariance validated: dataset=%s seed=%d n_train_values=%s",
        dataset_id,
        seed,
        n_train_values,
    )
