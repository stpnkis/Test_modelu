"""Compare the model adapters with the original ones and profile their detectors.

Nothing is trained; see ``adapter_harness.py``. PatchCore needs anomalib 1.2.0
and is skipped if it is not installed.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from shared.dataset_registry import DATASET_CONFIGS, DatasetConfig
from shared.split_manager import create_split
from tests.adapter_harness import N_TRAIN, SEED, TINY
from tools.ast_check import REFERENCE_COMMIT

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS = REPO_ROOT / "tests" / "adapter_harness.py"
MODELS = ["patchcore", "rd_plus_plus", "simplenet", "anomalydino"]
FINGERPRINT = {"run_sha256": "0" * 64}
PROVENANCE = {"git_sha": "a" * 40, "git_dirty": False, "fingerprint": FINGERPRINT}


def _harness(action: str, model: str, root: Path, work: Path, output: Path) -> None:
    env = {
        **os.environ,
        "BENCHMARK_PROVENANCE": json.dumps(PROVENANCE),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    result = subprocess.run(
        [sys.executable, str(HARNESS), action, model, str(root), "splits", str(output)],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]


@pytest.fixture(scope="module")
def reference_code(tmp_path_factory) -> Path:
    """Extract the original code from the reference commit."""
    root = tmp_path_factory.mktemp("reference")
    archive = root / "code.tar"
    result = subprocess.run(
        ["git", "archive", "-o", str(archive), REFERENCE_COMMIT, "shared", "models"],
        cwd=REPO_ROOT,
        capture_output=True,
    )
    if result.returncode != 0:
        pytest.skip("reference commit is not available in this clone")
    shutil.unpack_archive(archive, root)
    return root


@pytest.fixture(scope="module", params=MODELS)
def runs(request, reference_code, tmp_path_factory):
    """Run the original and the current adapter on the same split."""
    model = request.param
    if model == "patchcore" and importlib.util.find_spec("anomalib") is None:
        pytest.skip("anomalib is not installed")
    work = tmp_path_factory.mktemp(model)
    rng = np.random.default_rng(0)
    for name, count in (("ok", 8), ("nok", 3)):
        directory = work / "datasets" / "tiny" / name
        directory.mkdir(parents=True)
        for i in range(count):
            pixels = rng.integers(0, 256, (70, 90, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(directory / f"{name}_{i}.png")
    DATASET_CONFIGS["tiny"] = DatasetConfig(**TINY)
    try:
        create_split(work / "datasets" / "tiny", work / "splits", "tiny", N_TRAIN, SEED)
    finally:
        del DATASET_CONFIGS["tiny"]
    _harness("run", model, reference_code, work, Path("old"))
    _harness("run", model, REPO_ROOT, work, Path("new"))
    relative = Path(
        "tiny", model, "mode=baseline", f"n_train={N_TRAIN}", f"seed={SEED}"
    )
    yield model, work, work / "old" / relative, work / "new" / relative
    shutil.rmtree(work)  # up to 1.8 GB of model files


def test_detection_results_are_identical(runs):
    _, _, old_dir, new_dir = runs
    assert (new_dir / "predictions.csv").read_bytes() == (
        old_dir / "predictions.csv"
    ).read_bytes()
    old = json.loads((old_dir / "results.json").read_text())
    new = json.loads((new_dir / "results.json").read_text())
    assert new["metrics"] == old["metrics"]
    assert new["config"] == old["config"]
    assert set(new["runtime"]) == set(old["runtime"])
    assert set(new) - set(old) == {"fingerprint"}
    assert set(new["environment"]) - set(old["environment"]) == {
        "git_dirty",
        "docker_image_id",
    }
    assert new["environment"]["git_sha"] == PROVENANCE["git_sha"]
    assert new["environment"]["git_dirty"] is False
    assert new["fingerprint"] == FINGERPRINT


def test_predictions_contain_only_relative_paths(runs):
    _, _, _, new_dir = runs
    with open(new_dir / "predictions.csv", newline="") as f:
        paths = [row["image_path"] for row in csv.DictReader(f)]
    assert len(paths) == 6
    assert all(path.startswith("splits/tiny/") for path in paths)


def test_saved_detector_reproduces_the_scores(runs):
    model, work, _, new_dir = runs
    _harness("profile", model, REPO_ROOT, work, Path("new"))
    profile = json.loads((new_dir / "profile.json").read_text())
    info = json.loads((new_dir / "detector.json").read_text())
    with open(new_dir / "predictions.csv", newline="") as f:
        scores = {row["image_path"]: row["score"] for row in csv.DictReader(f)}
    for batch in info["reference"]["batches"]:
        for path, score in zip(batch["image_paths"], batch["scores"]):
            assert f"{score:.6f}" == scores[path]
    assert profile["score_check"]["n_images"] == 6
    assert profile["score_check"]["max_rel_difference"] <= 1e-6
    assert profile["fingerprint"] == FINGERPRINT
    assert profile["memory"] == {"idle": None, "peak": None}  # no GPU
    assert set(profile["latency"]) >= {"mean_ms", "std_ms", "median_ms", "p95_ms"}
    assert not list(new_dir.glob("*.partial"))
