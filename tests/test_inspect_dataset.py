"""Tests of the dataset inspection on synthetic images."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from tools import inspect_dataset


def _board(shift=(0, 0), size=(320, 240)):
    """Draw a board with components at a given shift in pixels."""
    rng = np.random.default_rng(0)
    pixels = np.full((size[1], size[0]), 30, dtype=np.uint8)
    for _ in range(25):
        x, y = rng.integers(60, size[0] - 80), rng.integers(50, size[1] - 70)
        value = rng.integers(80, 255)
        pixels[y + shift[1] : y + shift[1] + 14, x + shift[0] : x + shift[0] + 18] = (
            value
        )
    return pixels


@pytest.mark.parametrize("shift", [(0, 0), (10, 0), (-15, 15)])
def test_shift_is_estimated(shift, tmp_path):
    for name, offset in (("a.png", (0, 0)), ("b.png", shift)):
        Image.fromarray(_board(offset)).save(tmp_path / name)
    reference, image = (
        inspect_dataset._spectrum(inspect_dataset._load(tmp_path / name))
        for name in ("a.png", "b.png")
    )
    x, y = inspect_dataset.estimate_shift(image, reference)
    scale = inspect_dataset.WORK_SIZE
    assert abs(x - shift[0] * scale / 320) <= 1
    assert abs(y - shift[1] * scale / 240) <= 1


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(inspect_dataset, "REPO_ROOT", tmp_path)

    def create(root, shifts, size=(320, 240)):
        for name in ("ok", "nok", "masks"):
            (root / name).mkdir(parents=True)
        for i, shift in enumerate(shifts):
            Image.fromarray(_board(shift, size)).save(root / "ok" / f"{i}.png")
        Image.fromarray(_board((0, 0), size)).save(root / "nok" / "0.png")
        mask = np.zeros((size[1], size[0]), dtype=np.uint8)
        mask[:24] = 255
        Image.fromarray(mask).save(root / "masks" / "0.png")
        return root

    return tmp_path, create


def test_aligned_and_unaligned_data_differ(dataset, capsys):
    root, create = dataset
    create(root / "datasets" / "pcb1", [(0, 0)] * 6)
    assert inspect_dataset.main(["--dataset", "pcb1"]) == 0
    output = capsys.readouterr().out
    assert "320x240: 6" in output
    assert "mask values: [0, 255]" in output
    assert "defect area: median 10.00 %" in output
    assert "maximum 0.00" in output


def test_other_copy_with_different_dimensions(dataset, capsys):
    root, create = dataset
    create(root / "datasets" / "pcb1", [(0, 0), (20, 0), (0, 20), (-20, 10)])
    other = create(root / "other", [(0, 0)] * 3, size=(400, 300))
    mean = root / "mean.png"
    arguments = ["--dataset", "pcb1", "--other", str(other), "--mean-image", str(mean)]
    assert inspect_dataset.main(arguments) == 1
    output = capsys.readouterr().out
    assert "DIFFERENT dimensions" in output
    median = float(output.split("median ")[-1].split(",")[0])
    assert median > 3
    assert mean.exists()
