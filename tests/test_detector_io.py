"""Tests for saving, loading and profiling a detector (no real model needed)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch
from PIL import Image

from shared import profile_detector
from shared.detector_io import (
    _reference_batches,
    load_info,
    load_state,
    save_detector,
)
from shared.results_io import DETECTOR_INFO_FILE, DETECTOR_WEIGHTS_FILE

CPU = torch.device("cpu")


def _load(config, state, device):
    weight = state["layer"]["weight"].to(device)

    def score(images):
        return ((images * weight).sum(dim=(1, 2, 3)) * config["scale"]).tolist()

    return score


@pytest.fixture
def saved(tmp_path):
    """Save a small linear detector together with the scores of ten images."""
    from shared.preprocessing import build_transforms

    rng = np.random.default_rng(0)
    paths = []
    for i in range(10):
        path = tmp_path / f"{i}.png"
        pixels = rng.integers(0, 256, (40, 50, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(path)
        paths.append(str(path))
    transform = build_transforms("baseline")
    images = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths])
    state = {"layer": {"weight": torch.rand(3, 224, 224)}}
    config = {"scale": 0.5}
    scores = _load(config, state, CPU)(images)
    save_detector(
        tmp_path / "experiments",
        "tiny",
        "linear",
        42,
        config,
        state,
        paths,
        scores,
        batch_size=1,
        n_train=5,
    )
    run_dir = tmp_path / "experiments/tiny/linear/mode=baseline/n_train=5/seed=42"
    return run_dir, state, paths, scores


def test_round_trip(saved):
    run_dir, state, paths, scores = saved
    info = load_info(run_dir)
    loaded = load_state(run_dir, info)
    assert torch.equal(loaded["layer"]["weight"], state["layer"]["weight"])
    assert info["config"] == {"scale": 0.5}
    batches = info["reference"]["batches"]
    assert [b["image_paths"][0] for b in batches] == paths[:4] + paths[-4:]
    # Full precision: the JSON round trip must not change a score.
    assert [b["scores"][0] for b in batches] == scores[:4] + scores[-4:]


def test_only_the_used_part_of_a_storage_is_saved(tmp_path):
    big = torch.rand(1000, 1000)
    path = save_detector(
        tmp_path, "tiny", "m", 1, {}, {"part": big[:2]}, ["a"], [0.0], batch_size=1
    )
    assert path.stat().st_size < 20_000


@pytest.mark.parametrize(
    ("n_images", "batch_size", "starts"),
    [
        (100, 1, [0, 1, 2, 3, 96, 97, 98, 99]),
        (83, 32, [0, 64]),
        (20, 32, [0]),
        (5, 1, [0, 1, 2, 3, 4]),
    ],
)
def test_reference_batches_keep_the_original_composition(n_images, batch_size, starts):
    paths = [str(i) for i in range(n_images)]
    batches = _reference_batches(paths, [float(i) for i in range(n_images)], batch_size)
    assert [int(b["image_paths"][0]) for b in batches] == starts
    for start, batch in zip(starts, batches):
        assert batch["image_paths"] == paths[start : start + batch_size]


def test_number_of_scores_must_match(tmp_path):
    with pytest.raises(ValueError, match="2 images but 1 scores"):
        save_detector(tmp_path, "d", "m", 1, {}, {}, ["a", "b"], [0.1], batch_size=1)


def test_damaged_weights_are_rejected(saved):
    run_dir = saved[0]
    with open(run_dir / DETECTOR_WEIGHTS_FILE, "ab") as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="does not match the digest"):
        load_state(run_dir, load_info(run_dir))


def test_profile_contents(saved):
    run_dir = saved[0]
    profile_detector.profile_run(run_dir, _load, CPU, warmup=2, iterations=20)
    profile = json.loads((run_dir / "profile.json").read_text())
    assert profile["batch_size"] == 1
    assert profile["input_shape"] == [1, 3, 224, 224]
    assert (profile["warmup_iterations"], profile["measured_iterations"]) == (2, 20)
    latency = profile["latency"]
    assert 0 < latency["min_ms"] <= latency["median_ms"] <= latency["p95_ms"]
    assert latency["p95_ms"] <= latency["max_ms"]
    assert profile["score_check"]["n_images"] == 8
    with pytest.raises(FileExistsError):
        profile_detector.profile_run(run_dir, _load, CPU, warmup=1, iterations=2)


@pytest.mark.parametrize("wrong", [1.001, float("nan")])
def test_no_profile_if_the_scores_differ(saved, wrong):
    run_dir = saved[0]
    info = load_info(run_dir)
    info["config"]["scale"] *= wrong
    (run_dir / DETECTOR_INFO_FILE).write_text(json.dumps(info))
    with pytest.raises(profile_detector.ScoreMismatchError):
        profile_detector.profile_run(run_dir, _load, CPU, warmup=1, iterations=2)
    assert not (run_dir / "profile.json").exists()


def _check_scores(expected, actual):
    batches = [{"image_paths": [str(i)], "scores": [e]} for i, e in enumerate(expected)]
    scores = iter(actual)
    return profile_detector.check_scores(
        lambda images: [next(scores)],
        lambda path: torch.zeros(1),
        {"batch_size": 1, "batches": batches},
        CPU,
        tolerance=1e-4,
    )


def test_scores_around_zero_are_compared_with_the_largest_one():
    """SimpleNet: rounding of a score close to zero is not a mismatch."""
    result = _check_scores([-0.5, 1e-6, 0.4], [-0.5, 2e-6, 0.4])
    assert result["max_rel_difference"] == pytest.approx(2e-6)
    with pytest.raises(profile_detector.ScoreMismatchError):
        _check_scores([-0.5, 1e-6, 0.4], [-0.5, 1e-3, 0.4])


def test_positive_scores_are_compared_one_by_one():
    with pytest.raises(profile_detector.ScoreMismatchError):
        _check_scores([0.5, 1e-6, 0.4], [0.5, 2e-6, 0.4])


def test_latency_statistics():
    summary = profile_detector.summarize_latency([1.0, 2.0, 3.0, 4.0, 10.0])
    assert summary["mean_ms"] == 4.0
    assert summary["median_ms"] == 3.0
    assert summary["std_ms"] == pytest.approx(3.5355, abs=1e-4)
    assert summary["p95_ms"] == pytest.approx(8.8)


def test_defaults_measure_more_than_the_original_protocol():
    assert profile_detector.WARMUP == 10
    assert profile_detector.ITERATIONS > 30
