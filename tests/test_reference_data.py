"""Tests of the comparison with the images and splits of the original benchmark.

The original checkout is created with the unchanged original split code.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from benchmark.reference_data import (
    ReferenceDataError,
    confirm_dataset,
    record_path,
)
from shared.dataset_registry import DATASET_CONFIGS
from tests.test_split_reference import load_reference
from tools import check_reference_data as tool

RUNS = [(4, 42), (4, 1337), (2, 42)]  # n_train, seed
SMALL = {"official_train_ok": 6, "official_test_ok": 3, "total_nok": 2}
SMALL |= {"val_ok_count": 2, "main_train_ok": 4, "few_shot_levels": [2, 4]}


def _image(path, value, size=(8, 6)):
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((size[1], size[0], 3), value % 251, dtype=np.uint8)
    pixels[0, 0] = value // 251
    Image.fromarray(pixels).save(path)


def _create(root, reference, runs, counts):
    """Create the original checkout: images, splits and predictions."""
    dataset = root / "datasets" / "pcb1"
    for name, count in counts.items():
        for i in range(count):
            digits = 4 if name == "ok" else 3
            _image(dataset / name / f"{i:0{digits}d}.png", i + 7 * len(name))
    for n_train, seed in runs:
        reference["split_manager"].create_split(
            dataset, root / "splits", "pcb1", n_train, seed
        )
        split = root / "splits" / "pcb1" / f"seed{seed}" / f"n{n_train}"
        run = f"experiments/pcb1/patchcore/mode=baseline/n_train={n_train}/seed={seed}"
        (root / run).mkdir(parents=True)
        with open(root / run / "predictions.csv", "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["image_path", "score", "label", "prediction"])
            for path in sorted((split / "test").glob("*ok/*")):
                writer.writerow([path.relative_to(root), 0.5, 0, 0])


def _use_repository(monkeypatch, root, runs):
    """Let the tool work in ``root``, which contains the results of ``runs``."""
    for n_train, seed in runs:
        run = f"experiments/pcb1/patchcore/mode=baseline/n_train={n_train}/seed={seed}"
        (root / run).mkdir(parents=True)
        result = {"timestamp": "2100-01-01T00:00:00"}
        (root / run / "results.json").write_text(json.dumps(result))
    monkeypatch.setattr(tool, "REPO_ROOT", root)


@pytest.fixture
def checkouts(tmp_path, monkeypatch):
    """Return a small original checkout and a new one with the same images."""
    reference = load_reference()
    for configs in (DATASET_CONFIGS, reference["dataset_registry"].DATASET_CONFIGS):
        monkeypatch.setitem(configs, "pcb1", replace(configs["pcb1"], **SMALL))
    original, new = tmp_path / "original", tmp_path / "new"
    _create(original, reference, RUNS, {"ok": 9, "nok": 2, "masks": 2})
    shutil.copytree(original / "datasets", new / "datasets")
    _use_repository(monkeypatch, new, RUNS)
    return original, new


def _check(original):
    return tool.main(["--original", str(original), "--dataset", "pcb1"])


def test_complete_pcb1_agrees(tmp_path, monkeypatch, capsys):
    """Real image counts and all splits of PCB1 that the reference results use."""
    reference_runs = tool.find_runs(tool.REPO_ROOT / "experiments")
    runs = sorted({key[3:] for key in reference_runs if key[0] == "pcb1"})
    assert len(runs) == 8  # 804 images with three seeds, five smaller sizes with one
    original, new = tmp_path / "original", tmp_path / "new"
    counts = {"ok": 1004, "nok": 100, "masks": 100}
    _create(original, load_reference(), runs, counts)
    shutil.copytree(original / "datasets", new / "datasets")
    _use_repository(monkeypatch, new, runs)

    assert _check(original) == 0
    output = capsys.readouterr().out
    assert "8x6: 1004" in output and "train 804, val 100, test 100 + 100" in output
    record = json.loads(record_path(new, "pcb1").read_text())
    assert len(record["splits"]) == record["prediction_files"] == 8
    assert not record["notes"] and str(tmp_path) not in json.dumps(record)
    assert confirm_dataset(new, "pcb1") == record["splits"]


def _swap_in_split(original):
    """Exchange one training and one validation image of an original split."""
    split = original / "splits/pcb1/seed42/n4"
    manifest = json.loads((split / "manifest.json").read_text())
    train, val = (manifest["files"][name] for name in ("train_ok", "val_ok"))
    for old, new, subset in ((train, val, "train/ok"), (val, train, "val/ok")):
        (split / subset / old[0]).unlink()
        (split / subset / new[0]).symlink_to(
            f"../../../../../../datasets/pcb1/ok/{new[0]}"
        )
    train[0], val[0] = val[0], train[0]
    (split / "manifest.json").write_text(json.dumps(manifest))


def _reorder(original):
    path = original / "splits/pcb1/seed42/n4/manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"]["train_ok"].reverse()
    path.write_text(json.dumps(manifest))


def _relink(original):
    """Let one name of the original split point to another image."""
    link = next((original / "splits/pcb1/seed42/n4/train/ok").iterdir())
    link.unlink()
    link.symlink_to("../../../../../../datasets/pcb1/nok/000.png")


def _edit_predictions(original):
    run = "experiments/pcb1/patchcore/mode=baseline/n_train=4/seed=42/predictions.csv"
    path = original / run
    path.write_text(path.read_text().replace("ok/0008.png", "ok/0001.png"))


DIFFERENCES = {
    "count": (
        lambda old, new: (new / "ok/0003.png").unlink(),
        ["ok: 9 images originally, 8 now", "ok: 1 missing (0003.png)"],
    ),
    "name": (
        lambda old, new: (new / "ok/0003.png").rename(new / "ok/0009.png"),
        ["ok: 1 missing (0003.png)", "ok: 1 not in the original (0009.png)"],
    ),
    "dimensions": (
        lambda old, new: _image(new / "nok/001.png", 1, size=(8, 7)),
        ["nok: 1 with other dimensions (001.png)"],
    ),
    "content": (
        lambda old, new: _image(new / "ok/0002.png", 77),
        ["ok: 1 with other content (0002.png)"],
    ),
    "mask": (
        lambda old, new: _image(new / "masks/001.png", 77),
        ["masks: 1 with other content (001.png)"],
    ),
    "unreadable": (
        lambda old, new: [
            (root / "ok/0002.png").write_text("text")
            for root in (old / "datasets/pcb1", new)
        ],
        ["ok: 1 cannot be read as images (0002.png)"],
    ),
    "no dataset": (lambda old, new: shutil.rmtree(new), ["does not exist"]),
    "no original dataset": (
        lambda old, new: shutil.rmtree(old / "datasets"),
        ["the original checkout contains no images of this dataset"],
    ),
    "split": (
        lambda old, new: _swap_in_split(old),
        ["seed42/n4: train/ok: other images", "seed42/n4: val/ok: other images"],
    ),
    "order": (
        lambda old, new: _reorder(old),
        ["seed42/n4: train/ok: same images in another order"],
    ),
    "link": (
        lambda old, new: _relink(old),
        ["seed42/n4: train/ok: 1 with other content or a broken link"],
    ),
    "split file": (
        lambda old, new: (old / "splits/pcb1/seed42/n2/val/ok/x.png").touch(),
        ["seed42/n2: val/ok: original files differ from their manifest"],
    ),
    "split mask": (
        lambda old, new: (old / "splits/pcb1/seed42/n2/test/masks/000.png").unlink(),
        ["seed42/n2: test/masks: other masks"],
    ),
    "no split": (
        lambda old, new: shutil.rmtree(old / "splits/pcb1/seed1337"),
        ["seed1337/n4: the original split does not exist"],
    ),
    "predictions": (
        lambda old, new: _edit_predictions(old),
        ["seed42/n4: other test images in the predictions of patchcore"],
    ),
}


@pytest.mark.parametrize("name", DIFFERENCES)
def test_every_difference_blocks_the_runs(checkouts, name, capsys):
    original, new = checkouts
    change, expected = DIFFERENCES[name]
    change(original, new / "datasets" / "pcb1")
    assert _check(original) == 1
    record = json.loads(record_path(new, "pcb1").read_text())
    for text in expected:
        assert any(text in problem for problem in record["problems"]), record
    assert "Runs of pcb1 are refused" in capsys.readouterr().out
    with pytest.raises(ReferenceDataError, match="does not agree"):
        confirm_dataset(new, "pcb1")


def test_missing_split_is_a_warning_except_for_pcb1(checkouts, monkeypatch, capsys):
    """Other datasets pass if the original predictions contain the same test images."""
    original, new = checkouts
    shutil.rmtree(original / "splits/pcb1/seed1337")
    assert _check(original) == 1
    monkeypatch.setattr(tool, "ORIGINAL_SPLIT_REQUIRED", ())  # like another dataset
    assert _check(original) == 0
    record = json.loads(record_path(new, "pcb1").read_text())
    (warning,) = record["warnings"]
    assert "seed1337/n4: the original split does not exist" in warning
    assert "agree with 1 original prediction files" in warning
    assert "WARNING seed1337/n4" in capsys.readouterr().out
    assert len(confirm_dataset(new, "pcb1")) == len(RUNS)

    # Without predictions or with other test images, nothing proves the split.
    run = "experiments/pcb1/patchcore/mode=baseline/n_train=4/seed=1337/predictions.csv"
    text = (original / run).read_text()
    (original / run).write_text(text.replace("ok/0008.png", "ok/0001.png"))
    assert _check(original) == 1
    (original / run).unlink()
    assert _check(original) == 1


def test_all_datasets_are_checked_by_default(checkouts, monkeypatch):
    original, _ = checkouts
    checked = []
    monkeypatch.setattr(
        tool,
        "check_and_store",
        lambda _, dataset: checked.append(dataset) or {"passed": dataset != "wood"},
    )
    assert tool.main(["--original", str(original)]) == 1
    assert checked == ["bottle", "wood", "pcb1", "casting", "can", "vial"]


def test_check_can_be_repeated_after_a_correction(checkouts):
    original, new = checkouts
    image = new / "datasets/pcb1/ok/0003.png"
    image.rename(new / "0003.png")
    assert _check(original) == 1
    (new / "0003.png").rename(image)
    assert _check(original) == 0
    assert len(confirm_dataset(new, "pcb1")) == len(RUNS)


def test_original_checkout_is_not_changed(checkouts):
    original, _ = checkouts

    def state():
        return {p: p.lstat().st_mtime_ns for p in original.rglob("*")}

    before = state()
    assert _check(original) == 0
    assert state() == before


def test_notes_do_not_block(checkouts, capsys):
    """Newer images and missing predictions are reported."""
    original, new = checkouts
    shutil.rmtree(original / "experiments")
    for path in (new / "experiments").rglob("results.json"):
        path.write_text(json.dumps({"timestamp": "2026-04-18T00:00:00"}))
    assert _check(original) == 0
    output = capsys.readouterr().out
    assert "after the first reference result (2026-04-18)" in output
    assert "no original predictions.csv found" in output


def test_checkout_is_not_compared_with_itself(checkouts, capsys):
    _, new = checkouts
    assert _check(new) == 2
    assert _check(new / "missing") == 2
    assert not record_path(new, "pcb1").exists()
