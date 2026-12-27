"""Tests for image, dataset, split and run fingerprints."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil

import pytest
from PIL import Image

from shared.dataset_registry import DATASET_CONFIGS, DatasetConfig
from shared.fingerprint import (
    dataset_fingerprint,
    describe_image,
    run_fingerprint,
    sha256_json,
)
from shared.split_manager import create_split, load_split_manifest

CONFIG = DatasetConfig(
    dataset_id="tiny",
    split_policy="custom_holdout",
    official_train_ok=0,
    official_test_ok=0,
    total_nok=3,
    val_ok_count=2,
    main_train_ok=5,
    custom_test_ok_count=3,
    few_shot_levels=[2, 5],
)


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setitem(DATASET_CONFIGS, "tiny", CONFIG)
    root = tmp_path / "data" / "tiny"
    for name, count in (("ok", 10), ("nok", 3)):
        (root / name).mkdir(parents=True)
        for i in range(count):
            size = (8 + i, 4)
            Image.new("L", size, color=i * 10).save(root / name / f"{name}_{i:02d}.PNG")
    return root


def test_describe_image(dataset):
    path = dataset / "ok" / "ok_03.PNG"
    assert describe_image(path) == {
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "width": 11,
        "height": 4,
    }


def test_describe_image_notices_changed_content(dataset):
    path = dataset / "ok" / "ok_03.PNG"
    before = describe_image(path)
    Image.new("L", (20, 30)).save(path)
    after = describe_image(path)
    assert after["sha256"] != before["sha256"]
    assert (after["width"], after["height"]) == (20, 30)


def test_unreadable_image_is_reported(dataset, caplog):
    path = dataset / "ok" / "ok_00.PNG"
    path.write_bytes(b"not an image")
    with caplog.at_level(logging.WARNING):
        record = describe_image(path)
    assert record["width"] is None and record["height"] is None
    assert record["sha256"] == hashlib.sha256(b"not an image").hexdigest()
    assert "Cannot read image dimensions" in caplog.text


def test_manifest_describes_every_image_in_order(dataset, tmp_path):
    manifest = create_split(dataset, tmp_path / "splits", "tiny", 5, seed=42)
    for role, names in manifest["files"].items():
        records = manifest["images"][role]
        assert [r["name"] for r in records] == names
        for record in records:
            source = dataset / record["source"]
            assert record["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
            with Image.open(source) as img:
                assert (record["width"], record["height"]) == img.size
    stored = load_split_manifest(tmp_path / "splits", "tiny", 42, 5)
    assert stored == json.loads(json.dumps(manifest))


def test_dataset_fingerprint_ignores_location_seed_and_n_train(dataset, tmp_path):
    copy = tmp_path / "elsewhere" / "tiny"
    shutil.copytree(dataset, copy)
    digests = {
        create_split(source, tmp_path / root, "tiny", n, seed=seed)["dataset_sha256"]
        for root, source in (("a", dataset), ("b", copy))
        for n in (2, 5)
        for seed in (1, 2)
    }
    assert digests == {dataset_fingerprint(dataset)}


@pytest.mark.parametrize("change", ["content", "rename", "remove", "add"])
def test_dataset_fingerprint_detects_changes(dataset, change):
    before = dataset_fingerprint(dataset)
    path = dataset / "nok" / "nok_01.PNG"
    if change == "content":
        path.write_bytes(path.read_bytes() + b"\0")
    elif change == "rename":
        path.rename(path.with_name("nok_99.PNG"))
    elif change == "remove":
        path.unlink()
    else:
        shutil.copy(path, path.with_name("nok_77.PNG"))
    assert dataset_fingerprint(dataset) != before


def test_split_fingerprint_depends_on_seed_and_n_train(dataset, tmp_path):
    digests = [
        create_split(dataset, tmp_path / "s", "tiny", n, seed=seed)["split_sha256"]
        for n, seed in ((5, 1), (5, 2), (2, 1))
    ]
    assert len(set(digests)) == 3


def test_run_fingerprint_changes_with_every_input():
    config = {"image_size": 256, "threshold": {"quantile": 0.98}}
    manifest = {"dataset_sha256": "d", "split_sha256": "s"}
    base = run_fingerprint(config, manifest, "c")
    variants = [
        run_fingerprint({**config, "threshold": {"quantile": 0.99}}, manifest, "c"),
        run_fingerprint(config, {**manifest, "dataset_sha256": "x"}, "c"),
        run_fingerprint(config, {**manifest, "split_sha256": "x"}, "c"),
        run_fingerprint(config, manifest, "x"),
    ]
    assert len({base["run_sha256"], *(v["run_sha256"] for v in variants)}) == 5
    reordered = dict(reversed(list(config.items())))
    assert run_fingerprint(reordered, manifest, "c") == base


def test_sha256_json_is_stable():
    # Pinned: a change of the serialisation would invalidate finished runs.
    assert sha256_json({"b": [1, "č"], "a": None}) == (
        hashlib.sha256(b'{"a":null,"b":[1,"\\u010d"]}').hexdigest()
    )
