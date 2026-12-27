"""The splits must be identical to those of the original benchmark code.

The original modules are kept unchanged in ``tests/reference/shared``. Both
versions run on synthetic datasets with the real image counts and naming styles
of all registered datasets.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

from shared.dataset_registry import DATASET_CONFIGS
from shared.split_manager import create_split

REFERENCE_DIR = Path(__file__).parent / "reference" / "shared"
REFERENCE_SHA256 = {
    "dataset_registry": "dbff33e2a20b8c33e2498b62c0f2bdde46d3e256a7511817d0124360b97e1fa4",
    "dataset_schema": "9d0f31eddefad0bcbcd2b6ce9d6e9343475acf404eb3f9d23debb41ea5c6785d",
    "split_manager": "bcb3199d0695c323d562027a5fdcd5591977173e1e15f4be1f44ddc7c73fb0c1",
}
SEEDS = (42, 1337, 2026)


def _prefixed(cfg) -> list[str]:
    train = [f"ok/train_{i:03d}.png" for i in range(cfg.official_train_ok)]
    return train + [f"ok/test_{i:03d}.png" for i in range(cfg.official_test_ok)]


def _mvtec_ad2(cfg) -> list[str]:
    counts = {
        "train": cfg.official_train_ok,
        "validation": cfg.val_ok_count,
        "test_public": cfg.official_test_ok,
    }
    return [
        f"{d}/good/{i:03d}_regular.png" for d, n in counts.items() for i in range(n)
    ]


# File names follow the real datasets, because the sort order and the
# test_/train_ prefixes decide which images end up in the test set.
OK_NAMES = {
    "bottle": _prefixed,
    "wood": _prefixed,
    "pcb1": lambda cfg: [f"ok/{i:04d}.png" for i in range(1004)],
    "casting": lambda cfg: [f"ok/cast_ok_0_{i}.jpeg" for i in range(519)],
    "can": _mvtec_ad2,
    "vial": _mvtec_ad2,
}


def _nok_names(cfg) -> tuple[list[str], list[str]]:
    if cfg.split_policy == "fixed_official":
        nok = [f"test_public/bad/{i:03d}_regular.png" for i in range(cfg.total_nok)]
        masks = [
            f"test_public/ground_truth/bad/{i:03d}_regular_mask.png"
            for i in range(cfg.total_nok)
        ]
        return nok, masks
    # Mixed-case extensions check the normalisation of link names.
    nok = [
        f"nok/defect_{i}{'.PNG' if i % 7 == 0 else '.png'}"
        for i in range(cfg.total_nok)
    ]
    masks = (
        [f"masks/defect_{i}.png" for i in range(cfg.total_nok)] if cfg.has_masks else []
    )
    return nok, masks


def load_reference() -> dict:
    """Load the original modules without replacing the current ones."""
    names = [f"shared.{name}" for name in REFERENCE_SHA256]
    saved = {name: sys.modules.get(name) for name in names}
    loaded = {}
    try:
        for short, full in zip(REFERENCE_SHA256, names):
            spec = importlib.util.spec_from_file_location(
                full, REFERENCE_DIR / f"{short}.py"
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
            loaded[short] = module
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module
    return loaded


@pytest.fixture(scope="module")
def reference():
    return load_reference()


@pytest.fixture(scope="module")
def datasets(tmp_path_factory):
    """Create one synthetic dataset per registry entry."""
    root = tmp_path_factory.mktemp("datasets")
    template = root / "template.png"
    Image.new("L", (3, 2)).save(template)
    png = template.read_bytes()
    for dataset_id, cfg in DATASET_CONFIGS.items():
        base = root / dataset_id / cfg.data_subdir
        nok, masks = _nok_names(cfg)
        for name in [*OK_NAMES[dataset_id](cfg), *nok, *masks]:
            path = base / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png + f"{dataset_id}/{name}".encode())
    return root


def _links(split_dir: Path) -> dict[str, str]:
    """Map every link of a split to the dataset file it points to."""
    return {
        path.relative_to(split_dir).as_posix(): os.path.realpath(path)
        for path in split_dir.rglob("*")
        if path.is_symlink()
    }


def _cases() -> list[tuple[str, int, int]]:
    cases = []
    for dataset_id, cfg in DATASET_CONFIGS.items():
        for seed in SEEDS:
            levels = cfg.few_shot_levels
            for n_train in levels if seed == SEEDS[0] else (levels[0], levels[-1]):
                cases.append((dataset_id, seed, n_train))
    return cases


@pytest.mark.parametrize("name", list(REFERENCE_SHA256))
def test_reference_modules_are_unmodified(name):
    content = (REFERENCE_DIR / f"{name}.py").read_bytes()
    assert hashlib.sha256(content).hexdigest() == REFERENCE_SHA256[name]


def test_reference_fixture_uses_the_original_code(reference):
    configs = reference["dataset_registry"].DATASET_CONFIGS
    assert configs["pcb1"].split_policy == "official_test"
    assert reference["split_manager"].create_split is not create_split
    assert reference["split_manager"].get_dataset_config("pcb1") is configs["pcb1"]


@pytest.mark.parametrize(("dataset_id", "seed", "n_train"), _cases())
def test_split_matches_the_original_code(
    dataset_id, seed, n_train, datasets, reference, tmp_path
):
    source = datasets / dataset_id
    old = reference["split_manager"].create_split(
        source, tmp_path / "old", dataset_id, n_train, seed
    )
    new = create_split(source, tmp_path / "new", dataset_id, n_train, seed)

    # Lists, not sets: the order of the images matters for training.
    assert new["files"] == old["files"]
    assert new["counts"] == old["counts"]
    assert new["has_masks"] == old["has_masks"]
    assert _links(Path(new["split_dir"])) == _links(Path(old["split_dir"]))

    changed = {key for key in old if new[key] != old[key]}
    assert changed <= {"split_dir", "split_policy"}
    assert set(new) - set(old) == {"dataset_sha256", "split_sha256", "images"}


def test_only_pcb1_has_a_new_policy_label(reference):
    old = reference["dataset_registry"].DATASET_CONFIGS
    assert list(old) == list(DATASET_CONFIGS)
    for dataset_id, cfg in DATASET_CONFIGS.items():
        changed = {
            name
            for name in vars(cfg)
            if getattr(cfg, name) != getattr(old[dataset_id], name)
        }
        assert changed == ({"split_policy"} if dataset_id == "pcb1" else set())
    assert DATASET_CONFIGS["pcb1"].split_policy == "positional_holdout"
