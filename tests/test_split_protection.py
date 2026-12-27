"""An existing split must never be replaced without an explicit request."""

from __future__ import annotations

import os

import pytest
from PIL import Image

from shared.dataset_registry import DATASET_CONFIGS, DatasetConfig
from shared.split_manager import SplitExistsError, create_split

CONFIG = DatasetConfig(
    dataset_id="tiny",
    split_policy="custom_holdout",
    official_train_ok=0,
    official_test_ok=0,
    total_nok=2,
    val_ok_count=2,
    main_train_ok=4,
    custom_test_ok_count=2,
    few_shot_levels=[4],
)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setitem(DATASET_CONFIGS, "tiny", CONFIG)
    root = tmp_path / "data" / "tiny"
    for name, count in (("ok", 8), ("nok", 2)):
        (root / name).mkdir(parents=True)
        for i in range(count):
            Image.new("L", (4, 4), color=i).save(root / name / f"{i}.png")
    return root


@pytest.fixture
def split(dataset, tmp_path):
    create_split(dataset, tmp_path / "splits", "tiny", 4)
    return tmp_path / "splits" / "tiny" / "seed42" / "n4"


def _snapshot(directory):
    """Record every path with its modification time, inode and content."""
    return {
        str(p.relative_to(directory)): (
            p.lstat().st_mtime_ns,
            p.lstat().st_ino,
            os.readlink(p) if p.is_symlink() else p.is_file() and p.read_bytes(),
        )
        for p in directory.rglob("*")
    }


def _create(dataset, split, **kwargs):
    return create_split(dataset, split.parents[2], "tiny", 4, **kwargs)


def test_identical_split_is_kept(dataset, split):
    before = _snapshot(split)
    manifest = _create(dataset, split)
    assert _snapshot(split) == before
    assert manifest["counts"]["train_ok"] == 4


def test_split_with_other_link_mode_is_kept(dataset, split):
    before = _snapshot(split)
    assert _create(dataset, split, link_mode="copy")["link_mode"] == "symlink"
    assert _snapshot(split) == before


def _change_dataset(dataset, split):
    Image.new("L", (4, 4), color=99).save(dataset / "ok" / "0.png")


def _add_file(dataset, split):
    (split / "train" / "ok" / "notes.txt").write_text("mine")


def _remove_link(dataset, split):
    next((split / "val" / "ok").iterdir()).unlink()


def _remove_manifest(dataset, split):
    (split / "manifest.json").unlink()


def _original_manifest(dataset, split):
    """Splits of the original code have no fingerprints."""
    path = split / "manifest.json"
    path.write_text(path.read_text().replace('"dataset_sha256"', '"other"'))


CHANGES = [
    _change_dataset,
    _add_file,
    _remove_link,
    _remove_manifest,
    _original_manifest,
]


@pytest.mark.parametrize("change", CHANGES)
def test_different_split_is_not_replaced(dataset, split, change):
    change(dataset, split)
    before = _snapshot(split)
    with pytest.raises(SplitExistsError, match="--overwrite-splits"):
        _create(dataset, split)
    assert _snapshot(split) == before
    assert [p.name for p in split.parent.iterdir()] == ["n4"]


@pytest.mark.parametrize("change", CHANGES)
def test_different_split_is_replaced_on_request(dataset, split, change):
    change(dataset, split)
    manifest = _create(dataset, split, overwrite=True)
    assert not (split / "train" / "ok" / "notes.txt").exists()
    assert len(list((split / "val" / "ok").iterdir())) == 2
    assert _create(dataset, split) == manifest


def test_failed_creation_leaves_existing_split_untouched(dataset, split, monkeypatch):
    before = _snapshot(split)

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("shared.split_manager.dataset_fingerprint", fail)
    with pytest.raises(OSError, match="disk full"):
        _create(dataset, split, overwrite=True)
    assert _snapshot(split) == before


def test_interrupted_creation_does_not_block_the_next_run(dataset, split):
    stale = split.with_name(".n4.staging") / "train" / "ok"
    stale.mkdir(parents=True)
    _create(dataset, split)
    assert [p.name for p in split.parent.iterdir()] == ["n4"]
