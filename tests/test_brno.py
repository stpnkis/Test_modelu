"""Tests of tools/brno.py with fake ``docker`` and ``nvidia-smi`` commands.

The commands run as separate processes in a clone of the repository with synthetic
datasets, see brno_simulation.py. Fake containers repeat the reference metrics.
"""

from __future__ import annotations

import io
import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import pytest
from PIL import Image

from benchmark.gpu_guard import GpuBusyError
from tests.brno_simulation import Simulation, create_template, fake_weights
from tools.compare_results import find_runs
from tools.unattended import plan
from tools.unattended.common import MODELS, SEEDS, main_size

REPO_ROOT = Path(__file__).resolve().parent.parent
OTHERS = ["patchcore", "anomalydino", "rd_plus_plus"]
BOTTLE = {"datasets": ["bottle"], "seeds": [42, 1337], "models": ["patchcore"]}
FIRST, SECOND = (f"patchcore bottle n_train=159 seed={seed}" for seed in (42, 1337))
FIRST_DIR = "experiments_v2/bottle/patchcore/mode=baseline/n_train=159/seed=42"


# ── Environment ──────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def fresh(tmp_path_factory):
    """The state before the first command."""
    root = tmp_path_factory.mktemp("brno") / "fresh"
    create_template(root)
    return root


@pytest.fixture(scope="session")
def ready(fresh, tmp_path_factory):
    """The state after preflight and smoke, with their outputs."""
    simulation = _copy(fresh, tmp_path_factory.mktemp("brno") / "ready")
    outputs = {}
    (simulation.state / "old_numpy").touch()  # only a warning
    for name, command in (
        ("preflight", simulation.preflight),
        ("smoke", lambda: simulation.call("smoke")),
    ):
        code, outputs[name] = command()
        assert code == 0, outputs[name]
    (simulation.state / "runs.log").unlink()
    return simulation.root, outputs


def _copy(source: Path, target: Path, only_runs=False, **options) -> Simulation:
    """Copy a simulation; the images are links to the same files to save space.

    With ``only_runs``, everything is left out that ``run`` creates again or that the
    tests do not need after preflight.
    """
    paths = [*source.iterdir(), *(source / "repo").iterdir()]
    paths += (source / "repo" / "datasets").iterdir()
    left_out = {"repo", "repo/datasets"}
    if only_runs:
        left_out |= {"original", "mvtec", "repo/splits_v2"}
        left_out |= {
            f"repo/datasets/{name}" for name in ("wood", "pcb1", "can", "vial")
        }
    (target / "repo" / "datasets").mkdir(parents=True)
    for path in paths:
        name = path.relative_to(source).as_posix()
        if name in left_out:
            continue
        shared = name.startswith(("repo/datasets", "original", "mvtec"))
        option = "-al" if shared else "-a"
        subprocess.run(["cp", option, str(path), str(target / name)], check=True)
    return Simulation(target, **options)


def _replace(path: Path, content: bytes) -> None:
    """Change an image without changing the other copies of the simulation."""
    path.unlink()
    path.write_bytes(content)


@pytest.fixture
def simulate(ready, tmp_path):
    """Return a function that prepares a simulation of Bottle and Casting."""
    created = []

    def create(**options) -> Simulation:
        target = tmp_path / "simulation"
        created.append(_copy(ready[0], target, only_runs=True, **options))
        return created[-1]

    yield create
    for simulation in created:  # nothing may be left running after a failed test
        for process in simulation.started:
            if process.poll() is None:
                process.kill()
                process.communicate()
        for path in (simulation.state / "containers").glob("*"):
            pid = path.read_text()
            if _is_fake_container(pid):
                os.kill(int(pid), signal.SIGKILL)


def _is_fake_container(pid: str) -> bool:
    try:
        return b"fake_docker" in Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return False


def _wait_for(condition, seconds=40):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return
        time.sleep(0.05)
    pytest.fail("Condition not reached")


def _status(simulation) -> dict:
    path = simulation.repo / "brno_state" / "status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def _running(simulation) -> list:
    """Return the names of the fake containers that are alive."""
    paths = (simulation.state / "containers").glob("*")
    return [path.name for path in paths if _is_fake_container(path.read_text())]


def _run_is_active(simulation) -> bool:
    """Return whether the first run has written its first files."""
    active = any("-run-" in name for name in _running(simulation))
    return active and (simulation.repo / FIRST_DIR / "results.json").exists()


def _finish(process) -> tuple:
    output, _ = process.communicate(timeout=120)
    return process.returncode, output


def _states(simulation) -> dict:
    return {name: entry["state"] for name, entry in simulation.items().items()}


def _snapshot(directory: Path) -> dict:
    return {
        path.relative_to(directory).as_posix(): (path.stat().st_mtime_ns)
        for path in directory.rglob("*")
        if path.is_file()
    }


# ── preflight and smoke ──────────────────────────────────────────────────────


def test_preflight_checks_everything(ready):
    output = ready[1]["preflight"]
    assert "0 ERROR" in output and "READY. Next" in output
    pattern = r"WARNING  container patchcore: versions +numpy 1.0 instead of 1.26.0\n"
    assert re.search(pattern, output)
    for name in (
        *("commit", "computation code", "docker", "containers", "nvidia-smi"),
        *("GPU free", "disk space", "existing results", "pytest for SimpleNet"),
        *(f"image {model}" for model in (*MODELS, "simplenet-official")),
        *(f"weights {model}" for model in MODELS),
        *(
            f"container {image}: {kind}"
            for image in (*MODELS, "simplenet-official")
            for kind in ("versions", "GPU", "files")
        ),
        *(
            f"{kind} {dataset}"
            for kind in ("data", "masks")
            for dataset in ("bottle", "wood", "pcb1", "casting", "can", "vial")
        ),
        *(f"MVTec AD {category}" for category in ("wood", "screw", "pill")),
    ):
        assert f"{name} " in output, name


def test_preflight_reports_all_problems_at_once(fresh, tmp_path):
    simulation = _copy(fresh, tmp_path / "simulation", free_gb=59)
    repo, state = simulation.repo, simulation.state
    (state / "missing_rd_plus_plus-rd_plus_plus").touch()
    (state / "foreign").touch()
    (state / "offline").touch()
    # The DINOv2 files come from the volume of the original benchmark.
    path, content = fake_weights("anomalydino")
    volume = state / "volume"
    (volume / "checkpoints").mkdir(parents=True)
    (volume / "checkpoints" / path.name).write_bytes(content)
    (volume / "facebookresearch_dinov2_main").mkdir()
    (volume / "facebookresearch_dinov2_main" / "hubconf.py").write_text("")
    (state / "containers").mkdir()
    (state / "containers" / "benchmark-old-run-1").write_text(str(os.getpid()))
    with open(repo / "benchmark" / "run.py", "a") as f:
        f.write("# changed\n")
    image = next((repo / "datasets/wood/ok").iterdir())
    _replace(image, image.read_bytes() + b"changed")
    buffer = io.BytesIO()
    Image.new("L", (3, 2)).save(buffer, "PNG")
    for root in (repo, simulation.root / "original"):  # empty in both
        _replace(root / "datasets/bottle/masks/defect_1.png", buffer.getvalue())
    next((simulation.root / "mvtec/pill/train/good").iterdir()).unlink()

    code, output = simulation.preflight()
    assert code == 1 and "NOT READY" in output
    lines = [line.split(maxsplit=1) for line in output.splitlines() if line]
    errors = "\n".join(line[1] for line in lines if line[0] == "ERROR")
    for text in (
        "with uncommitted changes",
        "image rd_plus_plus",
        "still running: benchmark-old-run-1",
        "the GPU is not free: foreign compute process: ",
        "python (PID 1, type C, 5796 MiB)",
        "59 GB free, 60 GB needed",
        "weights patchcore",
        "Temporary failure in name resolution",
        "data wood",
        "1 with other content",
        "train 266, test 26 + 141, masks 141; expected (267, 26, 141)",
    ):
        assert text in errors, text
    assert "/home/" not in output.replace(str(simulation.root), "")
    warnings = "\n".join(line[1] for line in lines if line[0] == "WARNING")
    assert "masks bottle" in warnings and "1 empty (e.g. defect_1.png)" in warnings
    assert "Blocks only: wood" in output and "Blocks only: simplenet" in output
    assert "same images and 8 splits" in output  # the other datasets were checked
    assert any(" ".join(line).startswith("OK weights anomalydino") for line in lines)
    assert "docker kill benchmark-old-run-1" in output


def test_preflight_without_docker_and_gpu(fresh, tmp_path):
    simulation = _copy(fresh, tmp_path / "simulation", only_runs=True)
    (simulation.state / "docker_stopped").touch()
    (simulation.state / "no_gpu").touch()
    code, output = simulation.call(
        "preflight", "--original", str(simulation.root), "--mvtec", "/nowhere"
    )
    assert code == 1 and "NOT READY" in output and "Traceback" not in output
    table = output.splitlines()[output.splitlines().index("") + 1 :]
    errors = [i for i, line in enumerate(table) if line.startswith("ERROR")]
    names = {table[i][9:].split("  ")[0] for i in errors}
    assert {"docker", "containers", "nvidia-smi", "weights patchcore"} <= names
    assert {"container simplenet-official", "MVTec AD pill", "original"} <= names
    for i in errors:  # every error is followed by advice
        assert "-> " in table[i + 1] + table[i + 2], table[i]


def test_smoke_compares_with_the_reference(ready, simulate):
    output = ready[1]["smoke"]
    for model in OTHERS:
        assert f"smoke {model}: measurement" in output
        assert f"smoke {model}: reference" in output
    assert "2 epochs" in output and "0 ERROR" in output

    simulation = simulate()
    assert not (simulation.repo / "experiments_v2/bottle").exists()
    smoke_dir = simulation.repo / "experiments_v2_smoke/bottle"
    assert sorted(path.name for path in smoke_dir.iterdir()) == sorted(OTHERS)
    simulation.rules(
        ("anomalydino run bottle", "outside", 1),
        ("rd_plus_plus run bottle", "outside", 1),
        ("patchcore profile bottle", "fail", 1),
    )
    code, output = simulation.call("smoke")
    assert code == 1 and "NOT READY" in output
    lines = {line[9:].split("  ")[0]: line[:8].strip() for line in output.splitlines()}
    assert lines["smoke anomalydino: reference"] == "ERROR"
    assert lines["smoke rd_plus_plus: reference"] == "WARNING"
    assert lines["smoke patchcore"] == "ERROR"
    assert lines["smoke simplenet"] == "OK"
    code, output = simulation.call("run")
    assert code == 2 and "smoke has not passed" in output


# ── Conditions for the start ─────────────────────────────────────────────────


def test_run_needs_preflight_and_smoke_of_the_current_code(simulate):
    simulation = simulate(**BOTTLE)
    state = simulation.repo / "brno_state"
    records = {name: state / f"{name}.json" for name in ("preflight", "smoke")}
    contents = {name: path.read_text() for name, path in records.items()}

    def refused(text):
        code, output = simulation.call("run")
        assert code == 2 and "NOT STARTED" in output and text in output, output

    for name, path in records.items():
        path.unlink()
        refused(f"{name} has not been run")
        path.write_text(contents[name].replace('"passed": true', '"passed": false', 1))
        refused(f"{name} has not passed")
        path.write_text(contents[name].replace("sha256:1234", "sha256:9999"))
        refused(f"Docker images changed since {name}")
        path.write_text(contents[name])
    source = simulation.repo / "models/patchcore/src/detector.py"
    original = source.read_text()
    source.write_text(original + "\n# changed\n")
    refused("The code changed since preflight")
    source.write_text(original)
    assert not (state / "status.json").exists() and not simulation.containers()
    assert simulation.call("run", "--until", "3")[0] == 0


def test_only_one_queue_at_a_time(simulate):
    simulation = simulate(**BOTTLE)
    simulation.rules(("patchcore run bottle 42", "slow", 1))
    process = simulation.start("run", "--until", "3")
    _wait_for(lambda: _run_is_active(simulation))
    for command in ("run", "smoke"):
        code, output = simulation.call(command)
        assert code == 2 and "Another preflight, smoke or run is active" in output
    code, output = simulation.call("status")
    assert code == 0 and f"now        phase 1: {FIRST}, since 0 min" in output
    process.send_signal(signal.SIGINT)
    assert _finish(process)[0] == 130


# ── Failed runs ──────────────────────────────────────────────────────────────


def test_failed_run_is_repeated_at_the_end(simulate):
    simulation = simulate(datasets=["bottle"], seeds=[42, 1337], models=OTHERS)
    simulation.rules(("patchcore run bottle 42", "fail", 1))
    code, output = simulation.call("run", "--until", "3")
    assert code == 0, output
    items = simulation.items()
    assert set(_states(simulation).values()) == {"done"} and len(items) == 6
    assert items[FIRST]["attempts"] == 2 and items[SECOND]["attempts"] == 1
    # All others were finished before the repetition.
    runs = [name for name in simulation.containers() if "-run-" in name]
    assert "patchcore" in runs[0] and " 42" in runs[0]
    assert "patchcore" in runs[-1] and " 42" in runs[-1] and len(runs) == 7
    assert "FAILED    " + FIRST in output and "repeated once" in output
    (aborted,) = (simulation.repo / "experiments_v2/_aborted").iterdir()
    record = json.loads((aborted / "aborted.json").read_text())
    assert record["reason"] == "RunFailedError: Container exited with code 3"
    path = simulation.repo / FIRST_DIR
    assert (path.parent / "summary.json").exists()


def test_run_that_always_fails_is_reported(simulate):
    simulation = simulate(**BOTTLE)
    simulation.rules(("patchcore profile bottle 42", "fail", 9))
    code, output = simulation.call("run", "--until", "3")
    assert code == 1
    items = simulation.items()
    assert items[FIRST]["state"] == "failed" and items[FIRST]["attempts"] == 2
    assert "exited with code 3" in items[FIRST]["reason"]
    assert items[SECOND]["state"] == "done"
    code, output = simulation.call("status")
    assert "queue      finished: 1 done, 1 failed" in output
    assert f"Failed:\n  {FIRST}\n    reason: RunFailedError" in output


# ── Occupied GPU, Docker, disk space ─────────────────────────────────────────


def test_queue_waits_for_an_occupied_gpu_before_the_start(simulate):
    simulation = simulate(**BOTTLE)
    (simulation.state / "foreign").touch()
    process = simulation.start("run", "--until", "3")
    _wait_for(lambda: _status(simulation).get("state") == "waiting")
    assert "foreign compute process" in _status(simulation)["message"]
    assert "WAITING, trying again every 5 minutes" in simulation.call("status")[1]
    assert not simulation.containers()
    (simulation.state / "foreign").unlink()
    code, output = _finish(process)
    assert code == 0 and output.count("WAITING") == 1
    assert _states(simulation) == {FIRST: "done", SECOND: "done"}


def test_interrupted_run_is_repeated_when_the_gpu_is_free(simulate):
    simulation = simulate(**BOTTLE)
    simulation.rules(("patchcore run bottle 42", "foreign", 1))
    process = simulation.start("run", "--until", "3")
    _wait_for(lambda: _status(simulation).get("state") == "waiting")
    assert not _running(simulation)
    (simulation.state / "foreign").unlink()
    code, output = _finish(process)
    assert code == 0, output
    assert _states(simulation) == {FIRST: "done", SECOND: "done"}
    runs = [name for name in simulation.containers() if "-run-" in name]
    assert [name.split()[-1] for name in runs] == ["42", "42", "1337"]
    (aborted,) = (simulation.repo / "experiments_v2/_aborted").iterdir()
    record = json.loads((aborted / "aborted.json").read_text())
    assert record["reason"].startswith(GpuBusyError.__name__)
    assert record["gpu_exclusivity"]["foreign_compute_process"] is True


def test_waiting_ends_after_the_limit_and_can_be_continued(simulate):
    simulation = simulate(max_wait_s=0.8, **BOTTLE)
    (simulation.state / "foreign").touch()
    code, output = simulation.call("run", "--until", "3")
    assert code == 2 and "Queue stopped: waited" in output
    assert "The same command continues" in output
    assert _status(simulation)["state"] == "stopped"
    (simulation.state / "foreign").unlink()
    assert simulation.call("run", "--until", "3")[0] == 0


def test_stopped_docker_is_not_a_failed_run(simulate):
    simulation = simulate(**BOTTLE)
    simulation.rules(("patchcore run bottle 42", "slow", 1))
    process = simulation.start("run", "--until", "3")
    _wait_for(lambda: _run_is_active(simulation))
    time.sleep(1.5)  # the monitor has to know the container before
    (simulation.state / "docker_stopped").touch()
    (name,) = _running(simulation)
    os.kill(int((simulation.state / "containers" / name).read_text()), signal.SIGKILL)
    _wait_for(lambda: _status(simulation)["state"] == "waiting")
    assert "Cannot connect to the Docker daemon" in _status(simulation)["message"]
    (simulation.state / "docker_stopped").unlink()
    code, output = _finish(process)
    assert code == 0 and "FAILED" not in output
    assert simulation.items()[FIRST]["attempts"] == 1


def test_queue_stops_if_the_code_changes(simulate):
    simulation = simulate(**BOTTLE)
    simulation.rules(("patchcore run bottle 42", "foreign", 1))
    process = simulation.start("run", "--until", "3")
    _wait_for(lambda: _status(simulation).get("state") == "waiting")
    source = simulation.repo / "models/patchcore/src/run_benchmark.py"
    original = source.read_text()
    source.write_text(original + "\n# changed\n")
    code, output = _finish(process)
    assert code == 2 and "the code changed while the queue was running" in output
    assert set(_states(simulation).values()) == {"waiting"}
    source.write_text(original)
    (simulation.state / "foreign").unlink()
    assert simulation.call("run", "--until", "3")[0] == 0


def test_queue_stops_without_disk_space(simulate):
    simulation = simulate(free_gb=9.9, **BOTTLE)
    code, output = simulation.call("run", "--until", "3")
    assert code == 2 and "only 9.9 GB of disk space left" in output
    assert not simulation.containers()


# ── Interruption ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("number", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_signal_leaves_no_container(simulate, number):
    simulation = simulate(**BOTTLE)
    simulation.rules(("patchcore run bottle 42", "slow", 1))
    process = simulation.start("run", "--until", "3")
    _wait_for(lambda: _run_is_active(simulation))
    process.send_signal(number)
    code, output = _finish(process)
    assert code == 130 and f"stopped by {number.name}" in output
    assert not _running(simulation) and _status(simulation)["state"] == "stopped"
    assert not (simulation.repo / FIRST_DIR).exists()  # moved to _aborted/
    assert simulation.call("run", "--until", "3")[0] == 0
    assert _states(simulation) == {FIRST: "done", SECOND: "done"}


def test_restart_after_a_hard_kill_with_a_running_container(simulate):
    simulation = simulate(**BOTTLE)
    simulation.rules(("patchcore run bottle 42", "slow", 1))
    process = simulation.start("run", "--until", "3")
    _wait_for(lambda: _run_is_active(simulation))
    process.kill()
    process.communicate(timeout=20)
    (orphan,) = _running(simulation)
    output = simulation.call("status")[1]
    assert "INTERRUPTED" in output and "python tools/brno.py run" in output

    code, output = simulation.call("run", "--until", "3")
    assert code == 0, output
    assert f"Stopping {orphan}" in output and not _running(simulation)
    assert f"Interrupted run of {FIRST} moved to _aborted/" in output
    assert _states(simulation) == {FIRST: "done", SECOND: "done"}
    (aborted,) = (simulation.repo / "experiments_v2/_aborted").iterdir()
    assert (aborted / "results/results.json").exists()


def test_container_of_somebody_else_is_not_touched(simulate):
    """An unfinished directory may belong to a container that is still running."""
    simulation = simulate(**BOTTLE)
    run_dir = simulation.repo / FIRST_DIR
    run_dir.mkdir(parents=True)
    (run_dir / "results.json").write_text("{")
    other = subprocess.Popen(["sleep", "60"])
    try:
        (simulation.state / "containers").mkdir(exist_ok=True)
        entry = simulation.state / "containers" / "benchmark-patchcore-run-1"
        entry.write_text(str(other.pid))
        process = simulation.start("run", "--until", "3")
        _wait_for(lambda: _status(simulation).get("state") == "waiting")
        time.sleep(1)
        assert (
            "Running already: benchmark-patchcore-run-1"
            in (_status(simulation)["message"])
        )
        assert other.poll() is None and (run_dir / "results.json").exists()
        entry.unlink()
        code, output = _finish(process)
    finally:
        other.kill()
        other.wait()
    assert code == 0 and "moved to _aborted/" in output


def test_finished_queue_repeats_nothing(simulate):
    simulation = simulate(datasets=["casting"], seeds=[42])
    code, output = simulation.call("run", "--until", "4")
    assert code == 0, output
    results = simulation.repo / "experiments_v2"
    checks = simulation.repo / "reference_check"
    before, containers = _snapshot(results), simulation.containers()
    checked = _snapshot(checks)
    assert len(containers) == 2 * (4 + 4)  # training and profile of every run
    code, output = simulation.call("run", "--until", "4")
    assert code == 0 and "DONE" not in output and "Queue finished: 16 done" in output
    assert simulation.containers() == containers and _snapshot(results) == before
    changed = {k for k, v in _snapshot(checks).items() if checked[k] != v}
    assert changed == {
        "comparison_with_reference.json",
        "repeatability_casting_42.json",
    }
    stored = json.loads((checks / "repeatability_casting_42.json").read_text())
    assert (stored["reference"], stored["new"]) == (
        "experiments_v2",
        "experiments_v2_repeat",
    )
    assert len(stored["runs"]) == 4
    # Everything that will be committed is free of personal paths.
    for path in (*checks.rglob("*.json"), *results.rglob("*.json")):
        assert str(simulation.root) not in path.read_text(), path

    damaged = results / "casting/rd_plus_plus/mode=baseline/n_train=365/seed=42"
    (damaged / "results.json").write_text('{"metrics": ')
    code, output = simulation.call("run", "--until", "4")
    assert code == 0 and output.count("DONE") == 1
    assert len(simulation.containers()) == len(containers) + 2


# ── Comparisons ──────────────────────────────────────────────────────────────


def test_deviation_of_patchcore_holds_only_its_dataset(simulate):
    options = {"datasets": ["bottle", "casting"], "seeds": [42, 1337]}
    simulation = simulate(models=OTHERS, **options)
    simulation.rules(
        ("patchcore run casting 42", "outside", 1),
        ("rd_plus_plus run bottle 42", "outside", 1),
    )
    code, output = simulation.call("run", "--until", "4")
    assert code == 1
    states = _states(simulation)
    first = "patchcore casting n_train=365 seed=42"
    assert states.pop(first) == "done"
    for name, state in states.items():
        assert state == ("postponed" if " casting " in name else "done"), name
    assert "ON HOLD   casting" in output and "ON HOLD   bottle" not in output
    reference = simulation.items()[first]["reference"]
    assert "outside the tolerance (AUROC)" in reference
    output = simulation.call("status")[1]
    assert "!!! CASTING IS ON HOLD: " + first in output
    assert "rd_plus_plus bottle n_train=159 seed=42: outside" in output

    # The decision comes from the stored results, so a restart does not change it.
    containers = simulation.containers()
    code, output = simulation.call("run", "--until", "4")
    assert code == 1 and "ON HOLD   casting" in output
    assert simulation.containers() == containers


def test_failed_comparison_of_simplenet_leaves_out_its_runs(simulate):
    simulation = simulate(datasets=["bottle"], seeds=[42])
    simulation.rules(("simplenet new wood", "auroc=0.9", 1))
    code, output = simulation.call("run", "--until", "3")
    assert code == 1
    states = _states(simulation)
    assert states.pop("simplenet compare") == "failed"
    assert states.pop("simplenet bottle n_train=159 seed=42") == "omitted"
    assert set(states.values()) == {"done"} and len(states) == 7 + 3
    assert "wood: difference -0.0900 is too large" in output
    summary = simulation.read("reference_check/summary.json")
    wood = summary["categories"]["wood"]
    assert summary["passed"] is False and wood["official_repeat_last_epoch"] == 0.99
    assert wood["official_repeat_difference"] == 0
    assert not (simulation.repo / "reference_check/official_repeat/screw").exists()
    assert not any("simplenet run" in c for c in simulation.containers())
    assert "Omitted:\n  simplenet bottle" in simulation.call("status")[1]


def test_simplenet_passes_within_the_spread_of_the_original(simulate):
    simulation = simulate(datasets=["bottle"], seeds=[42], models=["simplenet"])
    simulation.rules(
        ("simplenet new screw", "auroc=0.97", 1),
        ("simplenet official repeat screw", "auroc=0.96", 1),
    )
    code, output = simulation.call("run", "--until", "3")
    assert code == 0, output
    assert (
        "NOTE      SimpleNet screw: difference within the spread of the original"
        in output
    )
    screw = simulation.read("reference_check/summary.json")["categories"]["screw"]
    assert screw["passed"] and screw["official_repeat_last_epoch"] == 0.96


def test_problem_of_one_dataset_or_method_does_not_stop_the_others(simulate):
    """Errors of preflight that concern only a part of the plan."""
    simulation = simulate(datasets=["bottle", "casting"], seeds=[42])
    path = simulation.repo / "brno_state/preflight.json"
    record = json.loads(path.read_text())
    for name, scope in (("data casting", "casting"), ("MVTec AD wood", "simplenet")):
        (check,) = [c for c in record["checks"] if c["name"] == name]
        check.update({"status": "ERROR", "detail": "simulated", "scope": scope})
    path.write_text(json.dumps(record))
    code, output = simulation.call("run", "--until", "3")
    assert code == 1 and "WITHOUT casting: data casting: simulated" in output
    for name, entry in simulation.items().items():
        blocked = "casting" in name or "simplenet" in name
        assert entry["state"] == ("omitted" if blocked else "done"), name


# ── status, plan and durations ───────────────────────────────────────────────


def test_status_before_the_start_only_reads(simulate):
    simulation = simulate()
    before = _snapshot(simulation.repo)
    code, output = simulation.call("status")
    assert code == 0 and "The queue has not been started. Plan:" in output
    assert "smoke      passed" in output and "  All: " in output
    assert _snapshot(simulation.repo) == before


def test_plan_contains_exactly_the_requested_runs():
    items = plan.build_plan()
    runs = {p: [i for i in items if i.phase == p and not i.step] for p in plan.PHASES}
    assert {p: len(group) for p, group in runs.items()} == {
        **{1: 24, 2: 12, 3: 12, 4: 4, 5: 30, 6: 18}
    }
    assert [item.dataset for item in runs[3][:3]] == ["pcb1"] * 3
    assert {(i.dataset, i.seed, i.root) for i in runs[4]} == {
        ("casting", 42, "experiments_v2_repeat")
    }
    assert {i.model for i in runs[4]} == set(MODELS)
    keys = [
        (i.dataset, i.model, "baseline", i.n_train, i.seed)
        for phase, group in runs.items()
        if phase != 4
        for i in group
    ]
    reference = set(find_runs(REPO_ROOT / "experiments"))
    assert len(keys) == len(set(keys)) == 96 and set(keys) <= reference
    left_out = reference - set(keys)
    assert len(left_out) == 87
    assert not any(k[1] == "simplenet" for k in left_out)
    # Smaller training sets and another preprocessing of the other methods
    assert all(k[3] != main_size(k[0]) or k[2] != "baseline" for k in left_out)
    steps = [str(item) for item in items if item.step]
    assert steps[0] == "simplenet gpu-tests" and steps[-1] == "simplenet compare"
    assert len(steps) == 8
    assert plan.build_plan(3) == [item for item in items if item.phase <= 3]


def test_durations_prefer_measured_values():
    durations = plan.DurationModel()
    item = plan.Item(3, "rd_plus_plus", "bottle", 159, 42)
    seconds, origin = durations.expected(item)
    assert origin == "reference" and seconds > 1000
    durations.add(item, 600.0)
    other = plan.Item(3, "rd_plus_plus", "bottle", 159, SEEDS[1])
    assert durations.expected(other) == (600.0, "measured")

    simplenet = plan.Item(2, "simplenet", "bottle", 159, 42)
    guess = durations.expected(simplenet)
    assert guess == (159 * 160 / 80 + 90, "estimate")
    measured = plan.DurationModel({"epoch_s": 1.0, "n_train": 159})
    assert measured.expected(simplenet) == (160 + 90, "estimate")
    measured.add(simplenet, 90 + 320)  # two seconds per epoch
    larger = plan.Item(2, "simplenet", "casting", 318, 42)
    assert measured.expected(larger) == (640 + 90, "estimate")
    total = durations.total([item, simplenet])
    assert total == {"measured": 600.0, "reference": 0.0, "estimate": guess[0]}
    assert plan.format_hours(total) == "0.3 h (measured 0.2, estimate 0.1)"
