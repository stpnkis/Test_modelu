"""Tests of the SimpleNet reference check; no container and no GPU needed."""

from __future__ import annotations

import json
import shlex
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torchvision
from PIL import Image

from tests.simplenet_official import (
    OFFICIAL_DIR,
    load_container_tool,
    load_official,
    official_model,
)
from tools import simplenet_check as check

SIZE = 64


def _images(directory, count, seed, level=128):
    directory.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    for i in range(count):
        pixels = np.clip(rng.normal(level, 50, (90, 110, 3)), 0, 255).astype(np.uint8)
        Image.fromarray(pixels).save(directory / f"{i:03d}.png")


# ── Training with tests ──────────────────────────────────────────────────────


def test_new_run_repeats_the_official_run(monkeypatch, tmp_path):
    """``mvtec`` gives the AUROC series of the original ``train()``.

    This includes the random numbers the original code uses while it tests, so both
    runs in Brno see the same images and the same noise.
    """
    _images(tmp_path / "screw/train/good", 11, 0)
    _images(tmp_path / "screw/test/good", 5, 1)
    _images(tmp_path / "screw/test/bent", 6, 2, level=135)
    masks = tmp_path / "screw/ground_truth/bent"
    masks.mkdir(parents=True)
    for i in range(6):
        mask = np.zeros((90, 110), dtype=np.uint8)
        mask[30:50, 40:60] = 255
        Image.fromarray(mask).save(masks / f"{i:03d}_mask.png")
    create = torchvision.models.wide_resnet50_2
    monkeypatch.setattr(
        torchvision.models, "wide_resnet50_2", lambda weights=None: create(weights=None)
    )
    cpu = torch.device("cpu")

    official = load_official()
    # Needs an old pandas version; has no influence on the image AUROC.
    monkeypatch.setattr(
        official.simplenet.metrics, "compute_pro", lambda *a: -1, raising=False
    )
    loaders = [
        torch.utils.data.DataLoader(
            official.mvtec.MVTecDataset(
                str(tmp_path), "screw", resize=80, imagesize=SIZE, split=split
            ),
            batch_size=8,
            shuffle=split is official.mvtec.DatasetSplit.TRAIN,
            num_workers=2,
        )
        for split in (
            official.mvtec.DatasetSplit.TRAIN,
            official.mvtec.DatasetSplit.TEST,
        )
    ]
    official.utils.fix_seeds(0, cpu)
    theirs = official_model(official, create(), SIZE, cpu, tmp_path / "log")
    theirs.meta_epochs = 3
    theirs.train(*loaders)
    expected = theirs.logger.logger.values["i-auroc"]

    tool = load_container_tool()
    output = tmp_path / "result.json"
    arguments = "mvtec --category screw --seed 0 --resize 80 --epochs 12"
    arguments += f" --image-size {SIZE} --data {tmp_path} --output {output}"
    tool.main(arguments.split())
    result = json.loads(output.read_text())
    print(f"\n[measured] AUROC official {expected}, new {result['auroc']}")
    assert result["epoch"] == [4, 8, 12]
    assert result["auroc"] == pytest.approx(expected, abs=1e-12)
    assert len(set(result["auroc"])) > 1  # the comparison is not trivial


def test_curve_does_not_change_the_training():
    """Testing with a generator of its own leaves the random stream alone."""
    data = torch.utils.data.TensorDataset(torch.zeros(4, 1))
    own = torch.Generator().manual_seed(0)
    states = []
    for generator in (own, None):
        torch.manual_seed(1)
        before = torch.random.get_rng_state()
        list(torch.utils.data.DataLoader(data, generator=generator))
        states.append(torch.equal(before, torch.random.get_rng_state()))
    assert states == [True, False]


# ── Commands ─────────────────────────────────────────────────────────────────


def test_official_arguments_equal_run_sh():
    """Only GPU, output directory, categories and data path differ."""
    script = (OFFICIAL_DIR / "run.sh").read_text()
    script = script.replace("python3 main.py", "printf '%s\\n' python3 main.py")
    printed = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
    original = printed.stdout.splitlines()
    actual = check.official_arguments("wood")
    start = original.index("-d")
    assert original[start:-2].count("-d") == 15
    assert original[-2:] == ["mvtec", "/data4/MVTec_ad"]
    assert actual[-4:] == ["-d", "wood", "mvtec", "/data"]
    changes = [
        (old, new) for old, new in zip(original[:start], actual[:-4]) if old != new
    ]
    assert len(original[:start]) == len(actual[:-4])
    assert changes == [("4", "0"), ("results", "/results")]


def test_commands_mount_sources_read_only(tmp_path):
    command = shlex.join(check.official_command(tmp_path, "wood", tmp_path / "out"))
    assert f"{OFFICIAL_DIR}:/official:ro" in command
    assert f"{tmp_path}:/data:ro" in command
    command = shlex.join(check.container_command(["time"], tmp_path))
    assert "tools:/app/tools:ro" in command and f"{tmp_path}:/data:ro" in command
    assert "experiments" not in command


def test_missing_data_are_named(tmp_path, capsys):
    (tmp_path / "wood/train/good").mkdir(parents=True)
    assert check.main(["official", "--data", str(tmp_path)]) == 2
    output = capsys.readouterr().out
    assert "wood/ground_truth" in output and "screw/train/good" in output
    assert "wood/train/good" not in output


def test_official_log_is_parsed():
    bar = "Inferring...: 100%|####| 20/20 [00:01<00:00, 12.0it/s]"
    text = "".join(
        f"{bar}----- {i} I-AUROC:{a}(MAX:0.99)  P-AUROC0.9(MAX:0.9) -----\n"
        for i, a in enumerate((0.9, 0.9512, 1.0))
    )
    assert check.parse_official_log(text) == [0.9, 0.9512, 1.0]
    with pytest.raises(ValueError):
        check.parse_official_log(text.replace("----- 1 ", "----- 7 "))
    with pytest.raises(ValueError):
        check.parse_official_log("Traceback")


# ── Criterion and start of the runs ──────────────────────────────────────────


@pytest.fixture
def results(monkeypatch, tmp_path):
    """Write artificial results of both implementations."""
    monkeypatch.setattr(check, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(check, "CHECK_DIR", tmp_path / "reference_check")

    def write(new_last=0.955, count=40, **changes):
        for kind, last in (("official", 0.95), ("new", new_last)):
            for category in check.CATEGORIES:
                value = {"seed": 0, "resize": 329, "image_size": 288}
                value["auroc"] = [0.99] * (count - 1) + [last]
                if kind == "new":
                    value.update({"model_sha256": check.model_digest(), **changes})
                path = check.CHECK_DIR / kind / category / "result.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(value))

    return write


def test_criterion_uses_the_last_epoch(results, capsys):
    results(new_last=0.96)
    assert check.main(["compare"]) == 0
    assert check.gate_problem() is None
    summary = json.loads((check.CHECK_DIR / "summary.json").read_text())
    assert summary["categories"]["wood"]["official_maximum"] == 0.99
    assert "PASSED" in capsys.readouterr().out


@pytest.mark.parametrize(
    "change",
    [
        {"new_last": 0.9601},
        {"new_last": 0.9399},
        {"new_last": float("nan")},
        {"count": 39},
        {"seed": 1},
        {"image_size": 224},
        {"model_sha256": "other"},
    ],
)
def test_criterion_not_met(results, capsys, change):
    results(**change)
    assert check.main(["compare"]) == 1
    assert "NOT MET" in capsys.readouterr().out
    assert "not met the criterion" in check.gate_problem()


def test_missing_category_is_a_failure(results):
    results()
    (check.CHECK_DIR / "official" / "pill" / "result.json").unlink()
    assert check.main(["compare"]) == 1


def test_runs_need_a_passed_check_of_the_current_code(monkeypatch, results, capsys):
    monkeypatch.setattr(check, "planned_runs", lambda: {("wood", 10): [42]})
    started = []
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda command, **_: started.append(command) or SimpleNamespace(returncode=0),
    )
    assert check.main(["run"]) == 2 and not started
    results(new_last=0.5)
    check.main(["compare"])
    assert check.main(["run"]) == 2 and not started
    results()
    check.main(["compare"])
    assert check.main(["run", "--dry-run"]) == 0 and not started
    monkeypatch.setattr(check, "model_digest", lambda: "changed")
    assert check.main(["run"]) == 2 and not started
    monkeypatch.undo()


def test_runs_are_started_after_a_passed_check(monkeypatch, results):
    monkeypatch.setattr(check, "planned_runs", lambda: {("wood", 10): [42, 1337]})
    started = []
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda command, **_: started.append(command) or SimpleNamespace(returncode=0),
    )
    results()
    check.main(["compare"])
    assert check.main(["run"]) == 0
    assert shlex.join(started[0][1:]) == (
        "benchmark/run.py --dataset wood --model simplenet --n-train-ok 10 "
        "--seeds 42 1337"
    )


@pytest.mark.parametrize("record", [True, False])
def test_other_datasets_are_run_without_pcb1(monkeypatch, results, capsys, record):
    """PCB1 is left out if its data are not confirmed, before or at its start."""
    plan = {(name, 10): [42] for name in ("bottle", "pcb1", "wood")}
    plan[("pcb1", 25)] = [42]
    monkeypatch.setattr(check, "planned_runs", lambda: plan)
    if record:  # the check has passed, but benchmark/run.py refuses the dataset
        monkeypatch.setattr(check, "confirm_dataset", lambda *_: {})
    started = []

    def start(command, **_):
        started.append(command[3])
        return SimpleNamespace(returncode=3 if command[3] == "pcb1" else 0)

    monkeypatch.setattr(check.subprocess, "run", start)
    results()
    check.main(["compare"])
    assert check.main(["run"]) == 3
    assert started == ["bottle", *(["pcb1"] if record else []), "wood"]
    assert "NOT RUN: pcb1" in capsys.readouterr().out


def test_other_errors_stop_the_runs(monkeypatch, results):
    monkeypatch.setattr(
        check, "planned_runs", lambda: {("bottle", 10): [42], ("wood", 10): [42]}
    )
    started = []
    monkeypatch.setattr(
        check.subprocess,
        "run",
        lambda command, **_: started.append(command) or SimpleNamespace(returncode=2),
    )
    results()
    check.main(["compare"])
    assert check.main(["run"]) == 2 and len(started) == 1


def test_estimate_and_curves_leave_out_refused_datasets(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(check, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(check, "CHECK_DIR", tmp_path / "reference_check")
    monkeypatch.setattr(
        check, "planned_runs", lambda: {("pcb1", 804): [42], ("wood", 197): [42]}
    )
    monkeypatch.setattr(check, "_split_arguments", lambda *_: [])
    started = []

    def execute(command, log):
        started.append(log.stem)
        value = {"epoch_s": 22.5, "n_train": 197, "epochs": 160, "auroc": [0.9]}
        log.parent.mkdir(parents=True, exist_ok=True)
        log.with_suffix(".json").write_text(json.dumps(value))

    monkeypatch.setattr(check, "execute", execute)
    assert check.main(["estimate"]) == 0
    assert started == ["wood"]
    output = capsys.readouterr().out
    assert "All 1 runs: 1.0 h" in output and "Without pcb1" in output

    run = tmp_path / "experiments_v2/wood/simplenet/mode=baseline/n_train=197/seed=42"
    run.mkdir(parents=True)
    (run / "results.json").write_text('{"metrics": {"auroc": 0.9}}')
    assert check.main(["curve"]) == 0
    assert started == ["wood", "wood"]


# ── Planned runs ─────────────────────────────────────────────────────────────


def test_planned_runs_repeat_all_reference_results():
    runs = check.planned_runs()
    sizes = {
        name: config.main_train_ok for name, config in check.DATASET_CONFIGS.items()
    }
    main = {key: seeds for key, seeds in runs.items() if key[1] == sizes[key[0]]}
    ad2 = {key: seeds for key, seeds in main.items() if key[0] in ("can", "vial")}
    assert sum(map(len, runs.values())) == 42
    assert sum(map(len, main.values())) == 18
    assert sum(map(len, ad2.values())) == 6
    assert list(runs)[: len(main)] == list(main)
    assert runs[("bottle", 10)] == [42, 1337, 2026]


def test_estimate_grows_with_images_and_seeds(monkeypatch):
    plan = {("wood", 200): [1, 2, 3], ("wood", 100): [1]}
    monkeypatch.setattr(check, "planned_runs", lambda: plan)
    times = {"wood": {"epoch_s": 22.5, "n_train": 200, "epochs": 160}}
    assert check.total_hours(times) == {"wood": pytest.approx(3.5)}


def test_curves_wait_for_all_runs(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(check, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(check, "planned_runs", lambda: {("wood", 197): [42]})
    assert check.main(["curve"]) == 2
    assert "1 benchmark runs are not finished" in capsys.readouterr().out
