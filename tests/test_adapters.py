"""Compare the model adapters with the original ones and profile their detectors.

Nothing is trained; see ``adapter_harness.py``. PatchCore needs anomalib 1.2.0
and is skipped if it is not installed. SimpleNet is not included, because its
implementation was replaced; see ``test_simplenet_benchmark.py``.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tests.adapter_harness import (
    FINGERPRINT,
    PROVENANCE,
    create_tiny_split,
    finish,
    run_dir,
    start,
)
from tools.ast_check import REFERENCE_COMMIT

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS = ["patchcore", "rd_plus_plus", "anomalydino"]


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
    create_tiny_split(model, work)
    finish(start("run", model, reference_code, work, "old"))
    finish(start("run", model, REPO_ROOT, work, "new"))
    yield model, work, run_dir(work / "old", model), run_dir(work / "new", model)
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
    finish(start("profile", model, REPO_ROOT, work, "new"))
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
