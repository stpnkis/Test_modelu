"""
Run SimpleNet through ``run_benchmark.py`` on a tiny artificial data set.

Real training on the CPU with random backbone weights: two epochs with ten images,
i.e. one full batch and one with two images. See ``adapter_harness.py``.
"""

from __future__ import annotations

import csv
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from shared.metrics import compute_image_metrics
from shared.results_io import save_predictions_csv
from shared.thresholding import compute_threshold
from tests.adapter_harness import (
    FINGERPRINT,
    PROVENANCE,
    create_tiny_split,
    finish,
    run_dir,
    start,
)
from tests.simplenet_official import load_current

REPO_ROOT = Path(__file__).resolve().parent.parent
MODEL = "simplenet"


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """Run the same seed twice and return both directories and the log."""
    work = tmp_path_factory.mktemp(MODEL)
    create_tiny_split(MODEL, work)
    processes = [start("run", MODEL, REPO_ROOT, work, name) for name in ("a", "b")]
    logs = [finish(process) for process in processes]
    yield work, run_dir(work / "a", MODEL), run_dir(work / "b", MODEL), logs[0]
    shutil.rmtree(work)  # about 400 MB of detectors


def _read(path: Path):
    return json.loads(path.read_text())


def _rows(path: Path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_results_describe_the_implementation(runs):
    _, first, _, _ = runs
    results = _read(first / "results.json")
    current = load_current().model
    expected = json.loads(json.dumps(asdict(current.SimpleNetConfig())))
    config = results["config"]
    assert expected["epochs"] == 160
    assert {key: config[key] for key in expected} == {**expected, "epochs": 2}
    assert config["implementation"] == current.IMPLEMENTATION
    assert config["official_commit"] == current.OFFICIAL_COMMIT
    assert config["model_selection"] == "last epoch"
    assert (config["n_train"], config["image_size"]) == (10, 224)
    assert results["fingerprint"] == FINGERPRINT
    assert results["environment"]["git_sha"] == PROVENANCE["git_sha"]


def test_results_have_the_fields_of_the_reference(runs):
    _, first, _, _ = runs
    results = _read(first / "results.json")
    pattern = "bottle/simplenet/mode=baseline/n_train=159/seed=42/results.json"
    reference = _read(REPO_ROOT / "experiments" / pattern)
    assert set(results) == set(reference) | {"fingerprint"}
    for block in ("metrics", "runtime"):
        assert set(results[block]) == set(reference[block])
    assert set(reference["config"]) <= set(results["config"])
    assert results["runtime"]["fit_time_s"] > 0


def test_missing_aupro_is_explained_correctly(runs):
    metrics = _read(runs[1] / "results.json")["metrics"]
    assert metrics["aupro"] == "N/A"
    assert metrics["aupro_reason"].startswith("Not evaluated: the method provides")


def test_every_epoch_is_logged(runs):
    _, first, _, log = runs
    assert "Training images: 10, batches: 2, epochs: 2" in log
    rows = _rows(first / "training_log.csv")
    assert [row["epoch"] for row in rows] == ["1", "2"]
    for row in rows:
        assert float(row["loss"]) > 0
        assert 0 <= float(row["p_true"]) <= 1 and 0 <= float(row["p_fake"]) <= 1


def test_predictions_follow_from_scores_and_threshold(runs):
    _, first, _, _ = runs
    metrics = _read(first / "results.json")["metrics"]
    rows = _rows(first / "predictions.csv")
    assert [row["label"] for row in rows] == ["0"] * 3 + ["1"] * 3
    for row in rows:
        assert row["image_path"].startswith("splits/tiny/")
        expected = float(row["score"]) >= metrics["threshold"]
        assert int(row["prediction"]) == int(expected)


def test_same_seed_gives_identical_results(runs):
    _, first, second, _ = runs
    for name in ("predictions.csv", "training_log.csv"):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    a, b = (_read(path / "detector.json")["reference"] for path in (first, second))
    assert a == b  # scores in full precision
    a, b = (_read(path / "results.json")["metrics"] for path in (first, second))
    assert a == b


def test_saved_detector_gives_the_same_scores_in_a_new_process(runs):
    work, first, _, _ = runs
    finish(start("profile", MODEL, REPO_ROOT, work, "a"))
    profile = _read(first / "profile.json")
    difference = profile["score_check"]["max_abs_difference"]
    print(f"\n[measured] scores after loading, absolute: {difference:.3g}")
    assert profile["score_check"]["n_images"] == 6
    assert difference <= 1e-6
    stored = _read(first / "detector.json")["reference"]["batches"]
    rows = {row["image_path"]: row["score"] for row in _rows(first / "predictions.csv")}
    for batch in stored:
        for path, score in zip(batch["image_paths"], batch["scores"]):
            assert f"{score:.6f}" == rows[path]


def test_negative_scores_are_handled(tmp_path):
    """Threshold, metrics and CSV work with scores around zero."""
    rng = np.random.default_rng(0)
    val = (rng.normal(-0.6, 0.1, 60)).tolist()
    scores = [-0.9, -0.55, -0.7, -0.05, 0.3, -0.2]
    labels = [0, 0, 0, 1, 1, 1]
    threshold = compute_threshold(val, quantile_p=0.98)
    assert threshold == pytest.approx(np.quantile(val, 0.98)) and threshold < 0
    metrics = compute_image_metrics(labels, scores, threshold)
    # A shift does not change any decision or ranking.
    shifted = compute_image_metrics(labels, [s + 10 for s in scores], threshold + 10)
    names = ("auroc", "average_precision", "precision", "recall", "f1")
    assert [metrics[n] for n in names] == [shifted[n] for n in names] == [1.0] * 5
    path = save_predictions_csv(
        tmp_path, "d", MODEL, 1, list("abcdef"), scores, labels, [0, 0, 0, 1, 1, 1]
    )
    assert [float(row["score"]) for row in _rows(path)] == scores
