#!/usr/bin/env python3
"""
Check that the datasets and their splits are those of the original benchmark.

    python tools/check_reference_data.py --original /path/to/original/checkout
    python tools/check_reference_data.py --original ... --dataset pcb1

The original checkout has to contain ``datasets/``, ``splits/`` and ``experiments/``.
It is only read. Compared are

- number, names, dimensions and content (SHA-256) of all images and masks,
- every split used by the reference results: images of train, val and test, their
  order, and the content behind the links of the original split,
- the test images listed in the original predictions.csv files.

The outcome is stored in ``reference_check/data/<dataset>.json``. Datasets listed under
``reference_data_required`` in benchmark/config.yaml are not run until the check has
passed; a problem blocks only its own dataset.

If an original split no longer exists, the test images are compared with the original
predictions.csv instead. When they agree, the split passes with a warning. PCB1 is
stricter: without the original split it does not pass.

Exit code: 0 everything agrees, 1 at least one problem, 2 nothing compared.

What the check cannot see: whether the images in the original checkout were replaced
after the original runs. A note is printed if they are newer than the results.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any, Dict, Iterable, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.orchestrator import check_dataset_location
from benchmark.reference_data import record_path, split_name
from shared.dataset_registry import DATASET_CONFIGS
from shared.dataset_schema import DatasetValidationError, validate_dataset
from shared.fingerprint import DATASET_SUBDIRS, describe_image
from shared.split_manager import SplitExistsError, create_split, get_split_dir
from tools.compare_results import find_runs
from tools.inspect_dataset import describe_sizes, image_files

CONFIG = yaml.safe_load((REPO_ROOT / "benchmark" / "config.yaml").read_text())
SPLITS_ROOT = CONFIG["paths"]["splits_root"]
# The split of PCB1 is not the published one, so only the original split proves it.
ORIGINAL_SPLIT_REQUIRED = ("pcb1",)
SUBSETS = {
    "train_ok": "train/ok",
    "val_ok": "val/ok",
    "test_ok": "test/ok",
    "test_nok": "test/nok",
}


NO_SPLIT = "the original split does not exist"


def _examples(names: Iterable[str]) -> str:
    listed = sorted(names)
    return ", ".join(listed[:3]) + (", ..." if len(listed) > 3 else "")


def _names(directory: Path) -> List[str]:
    return sorted(p.name for p in directory.iterdir()) if directory.is_dir() else []


def compare_images(original: Path, current: Path) -> List[str]:
    """Compare all images and masks of two copies of a dataset."""
    problems, total = [], 0
    print(f"  {'':<28}{'original':>9}{'current':>9}   dimensions (current)")
    for subdir in DATASET_SUBDIRS:
        old, new = (
            {p.name: describe_image(p) for p in image_files(root / subdir)}
            if (root / subdir).is_dir()
            else {}
            for root in (original, current)
        )
        if not old and not new:
            continue
        total += len(old)
        sizes = Counter((image["width"], image["height"]) for image in new.values())
        print(f"  {subdir:<28}{len(old):>9}{len(new):>9}   {describe_sizes(sizes)}")
        if len(old) != len(new):
            problems.append(f"{subdir}: {len(old)} images originally, {len(new)} now")
        for names, text in (
            (old.keys() - new.keys(), "missing"),
            (new.keys() - old.keys(), "not in the original"),
        ):
            if names:
                problems.append(f"{subdir}: {len(names)} {text} ({_examples(names)})")
        both = old.keys() & new.keys()
        unreadable = {n for n in both if None in (old[n]["width"], new[n]["width"])}
        resized = {
            n
            for n in both - unreadable
            if any(old[n][side] != new[n][side] for side in ("width", "height"))
        }
        changed = {n for n in both if old[n]["sha256"] != new[n]["sha256"]}
        for names, text in (
            (unreadable, "cannot be read as images"),
            (resized, "with other dimensions"),
            (changed - resized, "with other content"),
        ):
            if names:
                problems.append(f"{subdir}: {len(names)} {text} ({_examples(names)})")
    if not total:
        problems.append("the original checkout contains no images of this dataset")
    return problems


def compare_split(original: Path, current: Path, manifest: Dict[str, Any]) -> List[str]:
    """Compare an original split with the current one, including the image order."""
    if not (original / "manifest.json").exists():
        return [NO_SPLIT]
    files = json.loads((original / "manifest.json").read_text())["files"]
    problems = []
    for subset, subdir in SUBSETS.items():
        old, new = files[subset], manifest["files"][subset]
        if sorted(old) != sorted(new):
            other = set(old) ^ set(new)
            problems.append(
                f"{subdir}: other images, {len(old)} originally and {len(new)} now "
                f"({_examples(other)})"
            )
        elif old != new:
            problems.append(f"{subdir}: same images in another order")
        if _names(original / subdir) != sorted(old):
            problems.append(f"{subdir}: original files differ from their manifest")
        changed = []
        for image in manifest["images"][subset]:
            path = original / subdir / image["name"]
            if path.is_symlink() and not path.exists():
                changed.append(image["name"])
            elif path.exists() and describe_image(path)["sha256"] != image["sha256"]:
                changed.append(image["name"])
        if changed:
            problems.append(
                f"{subdir}: {len(changed)} with other content or a broken link "
                f"({_examples(changed)})"
            )
    if _names(original / "test/masks") != _names(current / "test/masks"):
        problems.append("test/masks: other masks")
    return problems


def compare_predictions(
    paths: Iterable[Path], manifest: Dict[str, Any]
) -> Tuple[int, List[str]]:
    """Compare the test images with those listed in the original predictions."""
    expected = sorted(
        f"{subset.split('_')[1]}/{name}"
        for subset in ("test_ok", "test_nok")
        for name in manifest["files"][subset]
    )
    count, problems = 0, []
    for path in paths:
        with open(path, newline="") as f:
            images = [PurePosixPath(r["image_path"]) for r in csv.DictReader(f)]
        count += 1
        if sorted("/".join(image.parts[-2:]) for image in images) != expected:
            problems.append(f"other test images in the predictions of {path.parts[-5]}")
    return count, problems


def _note_on_age(original: Path, results: Iterable[Path]) -> str | None:
    """Return a note if images are newer than the first reference result."""
    newest = max(
        path.stat().st_mtime
        for subdir in DATASET_SUBDIRS
        if (original / subdir).is_dir()
        for path in image_files(original / subdir)
    )
    first = min(json.loads(path.read_text())["timestamp"] for path in results)
    modified = datetime.fromtimestamp(newest)
    if modified <= datetime.fromisoformat(first):
        return None
    return (
        f"the newest original image was modified on {modified:%Y-%m-%d}, after the "
        f"first reference result ({first[:10]}). It may have been copied or replaced."
    )


def check(original: Path, dataset_id: str) -> Dict[str, Any]:
    """Compare a dataset with the original checkout and return the record."""
    subdir = DATASET_CONFIGS[dataset_id].data_subdir
    old_images = original / "datasets" / dataset_id / subdir
    current = REPO_ROOT / "datasets" / dataset_id
    record: Dict[str, Any] = {
        "dataset_id": dataset_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "passed": False,
        "problems": [],
        "warnings": [],
        "notes": [],
        "dataset_sha256": None,
        "splits": {},
        "prediction_files": 0,
    }
    problems = record["problems"]
    try:
        check_dataset_location(REPO_ROOT, dataset_id)
        validate_dataset(current, dataset_id)
    except (DatasetValidationError, ValueError) as error:
        problems.append(str(error))
        return record

    print(f"{dataset_id}: images and masks")
    problems += compare_images(old_images, current / subdir)
    if problems:
        # A split of other images would only be in the way later.
        problems.append("the splits were not compared, because the images differ")
        return record

    runs = {
        key: path
        for key, path in find_runs(REPO_ROOT / "experiments").items()
        if key[0] == dataset_id
    }
    if not runs:
        problems.append("there are no reference results of this dataset")
        return record
    note = _note_on_age(old_images, runs.values())
    if note:
        record["notes"].append(note)

    print("\nSplits of the reference results")
    for n_train, seed in sorted({(key[3], key[4]) for key in runs}):
        name = split_name(n_train, seed)
        try:
            manifest = create_split(
                current, REPO_ROOT / SPLITS_ROOT, dataset_id, n_train, seed
            )
        except (SplitExistsError, ValueError) as error:
            problems.append(f"{name}: {error}")
            continue
        old_split, new_split = (
            get_split_dir(root, dataset_id, seed, n_train)
            for root in (original / "splits", REPO_ROOT / SPLITS_ROOT)
        )
        found = compare_split(old_split, new_split, manifest)
        predictions = (original / "experiments" / dataset_id).glob(
            f"*/mode=*/n_train={n_train}/seed={seed}/predictions.csv"
        )
        count, different = compare_predictions(sorted(predictions), manifest)
        found += different
        replaced = found == [NO_SPLIT] and count > 0
        if replaced and dataset_id not in ORIGINAL_SPLIT_REQUIRED:
            record["warnings"].append(
                f"{name}: {NO_SPLIT}; its test images agree with {count} original "
                f"prediction files"
            )
            found = []
        record["prediction_files"] += count
        record["dataset_sha256"] = manifest["dataset_sha256"]
        if not found:
            record["splits"][name] = manifest["split_sha256"]
        problems += [f"{name}: {problem}" for problem in found]
        counts = manifest["counts"]
        print(
            f"  {name:<16} train {counts['train_ok']}, val {counts['val_ok']}, test "
            f"{counts['test_ok']} + {counts['test_nok']}, {count} prediction files: "
            f"{'DIFFERENT' if found else 'same'}"
        )
    if not record["prediction_files"]:
        record["notes"].append(
            "no original predictions.csv found, the test images were compared with the "
            "original splits only"
        )
    record["passed"] = not problems
    return record


def check_and_store(original: Path, dataset_id: str) -> Dict[str, Any]:
    """Check one dataset, store the record that allows its runs and print it."""
    record = check(original, dataset_id)
    path = record_path(REPO_ROOT, dataset_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print()
    for title, key in (("NOTE", "notes"), ("WARNING", "warnings")):
        for text in record[key]:
            print(f"  {title} {text}")
    for problem in record["problems"]:
        print(f"  PROBLEM {problem}")
    decision = "the same data" if record["passed"] else "NOT CONFIRMED"
    print(f"{dataset_id}: {decision}. Saved: {path.relative_to(REPO_ROOT)}")
    if not record["passed"] and dataset_id in CONFIG["reference_data_required"]:
        print(f"Runs of {dataset_id} are refused; other datasets are not affected.")
    print()
    return record


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare a dataset and its splits with the original benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--original", type=Path, required=True)
    names = list(DATASET_CONFIGS)
    parser.add_argument("--dataset", nargs="+", choices=names, default=names)
    args = parser.parse_args(argv)

    original = args.original.expanduser().resolve()
    if not original.is_dir() or original == REPO_ROOT.resolve():
        print("--original has to be another existing checkout", file=sys.stderr)
        return 2
    passed = [check_and_store(original, dataset)["passed"] for dataset in args.dataset]
    return 0 if all(passed) else 1


if __name__ == "__main__":
    sys.exit(main())
