"""Tests of the run logic with fake ``docker`` and ``nvidia-smi`` commands."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from PIL import Image

from benchmark import orchestrator, provenance, run, simplenet_gate
from benchmark.files import DamagedFileError
from benchmark.gpu_guard import GpuBusyError
from benchmark.orchestrator import (
    IncompleteRunError,
    RunConflictError,
    Settings,
    run_benchmark,
)
from benchmark.reference_data import ReferenceDataError, record_path
from benchmark.simplenet_gate import SimpleNetGateError
from benchmark.weights import WEIGHTS, WeightsError, check_weights
from shared.dataset_registry import DATASET_CONFIGS, DatasetConfig
from shared.split_manager import SplitExistsError
from tests.smi import process, smi_xml

REPO_ROOT = Path(__file__).resolve().parent.parent
RUN = Path("tiny/patchcore/mode=baseline/n_train=2/seed=42")
FOREIGN = process(1, "C", "/home/somebody/bin/python", "5796 MiB")


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A small repository with a dataset, one model and reference results."""
    monkeypatch.setitem(
        DATASET_CONFIGS,
        "tiny",
        DatasetConfig(
            dataset_id="tiny",
            split_policy="custom_holdout",
            official_train_ok=0,
            official_test_ok=0,
            total_nok=1,
            val_ok_count=1,
            main_train_ok=2,
            custom_test_ok_count=1,
            few_shot_levels=[1, 2],
        ),
    )
    repo = tmp_path / "repo"
    for model in ("patchcore", "simplenet"):
        model_dir = repo / "models" / model
        (model_dir / "src").mkdir(parents=True)
        for name in (
            "Dockerfile",
            "docker-compose.yml",
            "requirements.txt",
            "README.md",
        ):
            (model_dir / name).write_text(name)
        (model_dir / "src" / "run_benchmark.py").write_text("print()")
        digest = hashlib.sha256(model.encode()).hexdigest()
        weights = replace(WEIGHTS[model], pattern=f"{model}.pth", sha256=digest)
        monkeypatch.setitem(WEIGHTS, model, weights)
        (repo / "container_cache").mkdir(exist_ok=True)
        (repo / "container_cache" / f"{model}.pth").write_text(model)
    (repo / "benchmark").mkdir()
    (repo / "benchmark" / "config.yaml").write_text("seeds: [42]")
    shutil.copytree(REPO_ROOT / "shared", repo / "shared")
    (repo / "requirements.txt").write_text("numpy")
    (repo / ".gitignore").write_text("__pycache__/\n")
    (repo / "experiments").mkdir()
    (repo / "experiments" / "reference.json").write_text("{}")
    for name, count in (("ok", 4), ("nok", 1)):
        (repo / "datasets" / "tiny" / name).mkdir(parents=True)
        for i in range(count):
            image = Image.new("L", (4, 4), color=i)
            image.save(repo / "datasets" / "tiny" / name / f"{name}{i}.png")
    _git(repo, "init")
    _git(repo, "add", "benchmark", "shared", "models", "requirements.txt", ".gitignore")
    _git(repo, "commit", "-m", "code")

    tools = tmp_path / "bin"
    tools.mkdir()
    fake_docker = REPO_ROOT / "tests" / "fake_docker.py"
    smi_output = tmp_path / "smi.xml"
    smi_output.write_text(smi_xml(process(900)))
    for name, command in (
        ("docker", f'exec "{sys.executable}" "{fake_docker}" "$@"'),
        ("nvidia-smi", f'exec cat "{smi_output}"'),
    ):
        (tools / name).write_text(f"#!/bin/sh\n{command}\n")
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", str(repo))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")
    monkeypatch.setenv("FAKE_DOCKER_STATE", str(tmp_path))

    settings = Settings(
        repo_root=repo,
        splits_root="splits_v2",
        experiments_root="experiments_v2",
        run_interval_s=0.2,
        profile_interval_s=0.2,
    )

    class Env:
        root = repo
        run_dir = repo / "experiments_v2" / RUN
        smi = smi_output
        set_mode = staticmethod(
            lambda mode: monkeypatch.setenv("FAKE_DOCKER_MODE", mode)
        )

        @staticmethod
        def run(seeds=(42,), n_train=(2,), models=("patchcore",), **changes):
            return run_benchmark(
                "tiny",
                list(models),
                list(seeds),
                list(n_train),
                "baseline",
                "quantile",
                0.98,
                replace(settings, **changes),
            )

        @staticmethod
        def containers():
            log = tmp_path / "calls.log"
            lines = log.read_text().splitlines() if log.exists() else []
            return [line for line in lines if " run --rm " in line]

    return Env


def _snapshot(directory: Path) -> dict:
    return {
        str(p.relative_to(directory)): (p.stat().st_mtime_ns, p.read_bytes())
        for p in directory.rglob("*")
        if p.is_file()
    }


# ── Normal run ───────────────────────────────────────────────────────────────


def test_complete_run(env):
    results = env.run()
    assert results[2]["patchcore"]["mean"]["auroc"] == 0.9
    result = json.loads((env.run_dir / "results.json").read_text())
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=env.root, capture_output=True, text=True
    ).stdout.strip()
    assert result["environment"]["git_sha"] == head
    assert result["environment"]["git_dirty"] is False
    assert result["environment"]["docker_image_id"] == "sha256:1234"
    assert result["pretrained_weights"] == check_weights(env.root, "patchcore")
    assert set(result["fingerprint"]) == {
        "run_sha256",
        "config_sha256",
        "dataset_sha256",
        "split_sha256",
        "code_sha256",
    }
    guard = result["gpu_exclusivity"]
    assert guard["exclusive"] is True
    assert guard["memory_used_before_mb"] == 350
    assert guard["other_processes"][0]["name"] == "Xorg"
    profile = json.loads((env.run_dir / "profile.json").read_text())
    assert profile["fingerprint"] == result["fingerprint"]
    assert profile["gpu_exclusivity"]["exclusive"] is True
    assert (env.run_dir.parent / "summary.json").exists()

    run, profiling = env.containers()
    assert "--splits-root splits_v2 --experiments-root experiments_v2" in run
    assert "--threshold-quantile-p 0.98" in run
    assert "-m shared.profile_detector --run-dir experiments_v2/" in profiling


def test_profiles_are_averaged_over_seeds(tmp_path):
    dirs = [tmp_path / name for name in ("a", "b")]
    for directory, latency, peak in zip(dirs, (2.0, 4.0), (100.0, None)):
        directory.mkdir()
        memory = {"idle": None, "peak": peak and {"allocated_mb": peak}}
        profile = {"latency": {"mean_ms": latency}, "memory": memory}
        (directory / "profile.json").write_text(json.dumps(profile))
    result = orchestrator.aggregate_profiles(dirs)
    assert result["mean"]["latency_mean_ms"] == 3.0
    assert result["std"]["latency_mean_ms"] == 1.4142
    assert result["mean"]["memory_peak_allocated_mb"] == "N/A"  # one seed only
    assert orchestrator.aggregate_profiles(dirs[:1])["std"]["latency_mean_ms"] == 0.0

    (dirs[1] / "profile.json").unlink()
    result = orchestrator.aggregate_profiles(dirs)
    assert set(result["mean"].values()) == {"N/A"}


def test_printed_summary_uses_the_profile(env, capsys):
    summary = env.run()[2]["patchcore"]
    for group in ("mean", "std"):  # value of the original measurement
        summary[group]["model_only_latency_ms"] = 77.7
    run._print_summary(summary)
    output = capsys.readouterr().out
    assert "latency_mean_ms            1.0000" in output
    assert "77.7" not in output
    assert r"& $1.0000 \pm 0.0000$ & N/A \\" in output
    saved = json.loads((env.run_dir.parent / "summary.json").read_text())
    assert saved["profile"]["mean"]["latency_mean_ms"] == 1.0


def test_uncommitted_code_is_marked(env):
    (env.root / "shared" / "new_file.py").write_text("x = 1")
    env.run()
    result = json.loads((env.run_dir / "results.json").read_text())
    assert result["environment"]["git_dirty"] is True


def test_reference_data_stay_untouched(env):
    before = _snapshot(env.root / "experiments")
    env.run()
    assert _snapshot(env.root / "experiments") == before
    assert not (env.root / "splits").exists()


# ── Existing results ─────────────────────────────────────────────────────────


def test_finished_run_is_skipped(env):
    env.run()
    before = _snapshot(env.run_dir)
    env.run()
    assert _snapshot(env.run_dir) == before
    assert len(env.containers()) == 2


def test_only_missing_seeds_are_run(env):
    env.run()
    env.run(seeds=(42, 1337))
    assert len(env.containers()) == 4
    assert all("--seed 1337" in c or "seed=1337" in c for c in env.containers()[2:])


def test_missing_profile_is_added_without_repeating_the_run(env):
    env.run()
    (env.run_dir / "profile.json").unlink()
    results = (env.run_dir / "results.json").read_bytes()
    env.run()
    assert (env.run_dir / "profile.json").exists()
    assert (env.run_dir / "results.json").read_bytes() == results
    assert len(env.containers()) == 3


def _change_config(env):
    (env.root / "benchmark" / "config.yaml").write_text("seeds: [1]")


def _change_model_code(env):
    path = env.root / "models" / "patchcore" / "src" / "run_benchmark.py"
    path.write_text("print(1)")


def _change_requirements(env):
    (env.root / "models" / "patchcore" / "requirements.txt").write_text("torch")


def _change_dockerfile(env):
    (env.root / "models" / "patchcore" / "Dockerfile").write_text("FROM other")


def _change_compose(env):
    (env.root / "models" / "patchcore" / "docker-compose.yml").write_text("other")


@pytest.mark.parametrize(
    "change",
    [
        _change_config,
        _change_model_code,
        _change_requirements,
        _change_dockerfile,
        _change_compose,
    ],
)
def test_changed_code_is_an_error(env, change):
    env.run()
    before = _snapshot(env.root / "experiments_v2")
    change(env)
    with pytest.raises(RunConflictError, match=r"different code\)"):
        env.run()
    assert _snapshot(env.root / "experiments_v2") == before
    assert len(env.containers()) == 2


def test_conflict_is_found_before_anything_is_started(env):
    env.run(seeds=(1337,))
    _change_model_code(env)
    with pytest.raises(RunConflictError):
        env.run(seeds=(42, 1337))
    assert len(env.containers()) == 2
    assert not env.run_dir.exists()


def test_changed_dataset_is_an_error(env):
    env.run()
    before = _snapshot(env.root / "experiments_v2")
    image = Image.new("L", (4, 4), color=200)
    image.save(env.root / "datasets" / "tiny" / "ok" / "ok0.png")
    with pytest.raises(SplitExistsError):
        env.run()
    with pytest.raises(RunConflictError, match="different dataset, split"):
        env.run(overwrite_splits=True)
    assert _snapshot(env.root / "experiments_v2") == before


def test_results_without_fingerprint_are_not_accepted(env):
    env.run_dir.mkdir(parents=True)
    (env.run_dir / "results.json").write_text("{}")
    (env.run_dir / "predictions.csv").write_text("image_path,score\n")
    with pytest.raises(RunConflictError, match="belongs to another run"):
        env.run()


@pytest.mark.parametrize("name", ["predictions.csv", "detector.json"])
def test_incomplete_run_is_an_error(env, name):
    env.run()
    (env.run_dir / name).unlink()
    before = _snapshot(env.run_dir)
    with pytest.raises(RunConflictError, match=f"missing: {name}"):
        env.run()
    assert _snapshot(env.run_dir) == before


@pytest.mark.parametrize("name", ["results.json", "detector.json", "profile.json"])
def test_damaged_file_is_named(env, name):
    """A file cut off by a power failure; the error says which step to repeat."""
    env.run()
    path = env.run_dir / name
    if name == "detector.json":
        (env.run_dir / "profile.json").unlink()  # otherwise it is not needed
    path.write_text(path.read_text()[:-20])
    with pytest.raises(IncompleteRunError, match=f"{name} is damaged") as error:
        env.run()
    assert error.value.step == ("profile" if name == "profile.json" else "run")
    assert len(env.containers()) == 2


def test_damaged_file_is_named_by_the_command_line(env, monkeypatch, capsys):
    env.run()
    path = env.run_dir / "results.json"
    path.write_text(path.read_text()[:-20])
    with pytest.raises(DamagedFileError, match="results.json is damaged"):
        orchestrator.aggregate(
            Settings(env.root, "splits_v2", "experiments_v2"),
            *("tiny", "patchcore", [42], 2, "baseline"),
        )


def test_damaged_detector_is_found_before_the_profiling(env):
    env.run()
    (env.run_dir / "profile.json").unlink()
    (env.run_dir / "detector.pt").write_bytes(b"")
    with pytest.raises(IncompleteRunError, match="missing or damaged") as error:
        env.run()
    assert error.value.step == "run"


def test_other_output_directory_allows_a_repetition(env):
    env.run()
    env.run(experiments_root="experiments_v2_repeat/run1")
    assert (env.root / "experiments_v2_repeat" / "run1" / RUN).is_dir()
    assert len(env.containers()) == 4


# ── Protected directories ────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "root",
    [
        "experiments",
        "experiments/new",
        "experiments_v2/../experiments",
        "../experiments_v2",
        "/tmp/experiments_v2",
        "datasets",
        ".",
        "",
    ],
)
def test_experiments_root_is_refused(env, root):
    with pytest.raises(ValueError, match="refused"):
        env.run(experiments_root=root)
    assert env.containers() == []


@pytest.mark.parametrize("root", ["splits", "splits_v2/nested", "../splits_v2"])
def test_splits_root_is_refused(env, root):
    with pytest.raises(ValueError):
        env.run(splits_root=root)


def test_link_to_the_reference_results_is_refused(env):
    (env.root / "experiments_v2").symlink_to("experiments")
    with pytest.raises(ValueError, match="symbolic link"):
        env.run()


def test_linked_dataset_is_refused(env, tmp_path):
    (env.root / "datasets").rename(tmp_path / "elsewhere")
    (env.root / "datasets").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="bind mount"):
        env.run()


# ── GPU ──────────────────────────────────────────────────────────────────────


def test_busy_gpu_prevents_the_start(env):
    env.smi.write_text(smi_xml(FOREIGN))
    with pytest.raises(GpuBusyError, match="Run not started"):
        env.run()
    assert env.containers() == []
    assert not env.run_dir.exists()


def test_foreign_process_stops_a_running_container(env, monkeypatch):
    env.set_mode("slow")
    original = orchestrator.GpuMonitor.sample

    def sample(monitor):
        # The foreign process appears as soon as the container has saved results.
        if (env.run_dir / "results.json").exists():
            env.smi.write_text(smi_xml(FOREIGN))
        original(monitor)

    with monkeypatch.context() as patch:
        patch.setattr(orchestrator.GpuMonitor, "sample", sample)
        with pytest.raises(GpuBusyError, match="Run stopped"):
            env.run()
    assert not env.run_dir.exists()
    (aborted,) = (env.root / "experiments_v2" / "_aborted").iterdir()
    assert (aborted / "results" / "results.json").exists()  # kept, not deleted
    record = json.loads((aborted / "aborted.json").read_text())
    assert record["step"] == "run"
    assert record["gpu_exclusivity"]["foreign_compute_process"] is True
    assert "somebody" not in json.dumps(record)

    env.smi.write_text(smi_xml())
    env.set_mode("ok")
    env.run()  # the same command works again
    assert (env.run_dir / "profile.json").exists()


# ── Failures ─────────────────────────────────────────────────────────────────


def test_failed_container_is_reported(env):
    env.set_mode("fail")
    results = env.run(seeds=(42, 1337))
    assert "Container exited with code 3" in results[2]["patchcore"]["error"]
    assert len(env.containers()) == 1  # remaining seeds are skipped


def test_home_directory_in_results_is_an_error(env):
    env.set_mode("home")
    results = env.run()
    assert "Unexpected image path" in results[2]["patchcore"]["error"]
    assert not env.run_dir.exists()


def test_missing_image_is_explained(env):
    env.set_mode("no image")
    with pytest.raises(provenance.ProvenanceError, match="Build it with"):
        env.run()


def test_container_is_stopped_after_the_time_limit(env):
    env.set_mode("slow")
    results = env.run(time_limit_s=0.5)
    assert "exceeded" in results[2]["patchcore"]["error"]
    assert not env.run_dir.exists()


def test_output_of_the_containers_can_be_stored(env, tmp_path):
    log = tmp_path / "run.log"
    env.run(log_path=log)
    assert "fake container" in log.read_text()


# ── Pretrained weights ───────────────────────────────────────────────────────


@pytest.mark.parametrize("content", [None, "other"])
def test_runs_need_the_expected_weights(env, content):
    path = env.root / "container_cache" / "patchcore.pth"
    path.unlink() if content is None else path.write_text(content)
    message = "not in container_cache" if content is None else "not the expected file"
    with pytest.raises(WeightsError, match=message):
        env.run()
    assert not env.containers()


# ── Comparison of SimpleNet with the official code ───────────────────────────


def _store_gate(env, passed=True, digest=None):
    digest = digest or simplenet_gate.model_digest(env.root)
    path = simplenet_gate.summary_path(env.root)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({"passed": passed, "model_sha256": digest}))


REFUSALS = {
    "not done": (lambda env: None, "has not been done"),
    "failed": (lambda env: _store_gate(env, passed=False), "not met the criterion"),
    "other code": (lambda env: _store_gate(env, digest="x"), "implementation changed"),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_simplenet_needs_the_comparison_on_every_path(env, name, monkeypatch, capsys):
    prepare, message = REFUSALS[name]
    prepare(env)
    # One method, one planned run, and all methods
    with pytest.raises(SimpleNetGateError, match=message):
        env.run(models=("simplenet",))
    settings = Settings(env.root, "splits_v2", "experiments_v2")
    spec = orchestrator.RunSpec(
        "simplenet", "tiny", 42, 2, "baseline", "quantile", 0.98
    )
    with pytest.raises(SimpleNetGateError, match=message):
        orchestrator.run_single(spec, settings)
    assert not env.containers()
    results = env.run(models=("simplenet", "patchcore"))[2]
    assert message in results["simplenet"]["refused"]
    assert results["patchcore"]["mean"]["auroc"] == 0.9
    assert not [c for c in env.containers() if "models/simplenet" in c]

    # Command line with --model and --all-models
    monkeypatch.setattr(run, "REPO_ROOT", env.root)
    monkeypatch.setattr(run, "get_dataset_config", lambda _: DATASET_CONFIGS["tiny"])
    original = orchestrator.run_benchmark

    def run_tiny(**arguments):
        changes = {"reference_data_required": (), "run_interval_s": 0.2}
        arguments["settings"] = replace(arguments["settings"], **changes)
        models = [m for m in arguments["models"] if m in ("patchcore", "simplenet")]
        return original(**{**arguments, "dataset_id": "tiny", "models": models})

    monkeypatch.setattr(run, "run_benchmark", run_tiny)
    command = ["--dataset", "bottle", "--seeds", "42"]
    assert run.main([*command, "--model", "simplenet"]) == run.REFUSED
    assert "NOT STARTED: SimpleNet is not run" in capsys.readouterr().err
    assert run.main([*command, "--all-models"]) == run.REFUSED
    assert "simplenet: NOT RUN" in capsys.readouterr().out
    assert not [c for c in env.containers() if "models/simplenet" in c]


def test_simplenet_is_run_after_the_comparison(env):
    _store_gate(env)
    results = env.run(models=("simplenet", "patchcore"))[2]
    assert not [r for r in results.values() if "error" in r or "refused" in r]


# ── Code hash ────────────────────────────────────────────────────────────────


def test_code_hash_covers_everything_that_defines_a_run():
    for model in ("patchcore", "rd_plus_plus", "simplenet", "anomalydino"):
        files = {
            path.relative_to(REPO_ROOT).as_posix()
            for path in provenance.code_files(REPO_ROOT, model)
        }
        source = f"models/{model}"
        assert {
            "requirements.txt",
            "benchmark/config.yaml",
            "benchmark/orchestrator.py",
            "shared/preprocessing.py",
            f"{source}/Dockerfile",
            f"{source}/docker-compose.yml",
            f"{source}/requirements.txt",
            f"{source}/src/run_benchmark.py",
        } <= files
        assert not [f for f in files if f.endswith((".md", ".pyc"))]
        models = {f.split("/")[1] for f in files if f.startswith("models/")}
        assert models == {model}


def test_documentation_does_not_change_the_code_hash(env):
    before = provenance.code_fingerprint(env.root, "patchcore")
    (env.root / "models" / "patchcore" / "README.md").write_text("new text")
    (env.root / "shared" / "__pycache__").mkdir(exist_ok=True)
    (env.root / "shared" / "__pycache__" / "a.pyc").write_bytes(b"x")
    assert provenance.code_fingerprint(env.root, "patchcore") == before


def test_missing_git_repository_is_an_error(tmp_path):
    with pytest.raises(provenance.ProvenanceError):
        provenance.git_state(tmp_path)


def test_host_does_not_need_torch():
    """Only the containers need torch; the host starts them."""
    code = (
        "import sys; sys.modules['torch'] = None; "
        "import benchmark.orchestrator, benchmark.run"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT)
    assert result.returncode == 0


# ── Data of the original benchmark ───────────────────────────────────────────


@pytest.fixture
def confirmed(env):
    """Require confirmed data and store a passed check for n_train=2, seed 42."""
    from shared.split_manager import create_split

    manifest = create_split(
        env.root / "datasets" / "tiny", env.root / "splits_v2", "tiny", 2, 42
    )
    record = {
        "passed": True,
        "problems": [],
        "dataset_sha256": manifest["dataset_sha256"],
        "splits": {"seed42/n2": manifest["split_sha256"]},
    }
    path = record_path(env.root, "tiny")
    path.parent.mkdir(parents=True)

    def run(n_train=2, required=("tiny",), **changes):
        path.write_text(json.dumps({**record, **changes}))
        return env.run(n_train=(n_train,), reference_data_required=required)

    return run


def test_confirmed_data_are_run(env, confirmed):
    assert "error" not in confirmed()[2]["patchcore"]
    assert (env.run_dir / "results.json").exists()


def test_data_without_a_check_are_refused(env):
    with pytest.raises(ReferenceDataError, match="has not been compared"):
        env.run(reference_data_required=("tiny",))
    assert not env.containers() and not (env.root / "splits_v2").exists()


def test_failed_check_is_refused(env, confirmed):
    with pytest.raises(ReferenceDataError, match="ok: 1 missing"):
        confirmed(passed=False, problems=["ok: 1 missing", "other"])
    assert not env.containers()


def test_images_changed_after_the_check_are_refused(env, confirmed):
    path = env.root / "datasets" / "tiny" / "ok" / "ok0.png"
    Image.new("L", (4, 4), color=99).save(path)
    with pytest.raises(ReferenceDataError, match="changed since"):
        confirmed()
    shutil.rmtree(env.root / "datasets" / "tiny")
    with pytest.raises(ReferenceDataError, match="changed since"):
        confirmed()
    assert not env.containers()


def test_split_without_a_check_is_refused(env, confirmed):
    with pytest.raises(ReferenceDataError, match="n1 is not part of"):
        confirmed(n_train=1)
    with pytest.raises(ReferenceDataError, match="n2 differs from"):
        confirmed(splits={"seed42/n2": "other"})
    assert not env.containers()


def test_changed_split_directory_is_refused(env, confirmed):
    next((env.root / "splits_v2/tiny/seed42/n2/train/ok").iterdir()).unlink()
    with pytest.raises(ReferenceDataError, match="already exists and differs"):
        confirmed()
    with pytest.raises(SplitExistsError):
        confirmed(required=())
    assert not env.containers()


def test_refused_dataset_has_its_own_exit_code(env, monkeypatch, capsys):
    monkeypatch.setattr(run, "REPO_ROOT", env.root)
    arguments = ["--model", "patchcore", "--seeds", "42"]
    for dataset in ("bottle", "wood", "pcb1", "casting", "can", "vial"):
        assert run.main(["--dataset", dataset, *arguments]) == run.REFUSED == 3
        error = capsys.readouterr().err
        assert error.startswith(f"NOT STARTED: {dataset} has not been compared")


# ── Command line ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("arguments", "code", "message"),
    [
        (["--dataset", "bottle", "--validate-only"], 2, "does not exist"),
        (
            ["--dataset", "wood", "--all-models", "--aggregate-only"]
            + ["--experiments-root", "experiments"],
            2,
            "refused",
        ),
    ],
)
def test_errors_are_short_messages(arguments, code, message, monkeypatch, capsys, env):
    monkeypatch.setattr(run, "REPO_ROOT", env.root)
    assert run.main(arguments) == code
    error = capsys.readouterr().err
    assert error.startswith("ERROR: ") and message in error


@pytest.mark.parametrize(
    "arguments",
    [
        ["--dataset", "bottle"],
        ["--dataset", "bottle", "--model", "patchcore", "--all-models"],
        ["--dataset", "unknown", "--all-models"],
        ["--dataset", "bottle", "--model", "patchcore", "--mode", "fewshot"]
        + ["--n-train-ok", "10"],
    ],
)
def test_wrong_arguments(arguments):
    with pytest.raises(SystemExit):
        run.main(arguments)


@pytest.mark.parametrize(
    ("extra", "seeds", "sizes"),
    [
        ([], [42, 1337, 2026], [159]),
        (["--seeds", "42"], [42], [159]),
        (["--n-train-ok", "25"], [42, 1337, 2026], [25]),
        (["--mode", "fewshot"], [42], [10, 25, 50, 100, 159]),
    ],
)
def test_configuration_reaches_the_benchmark(extra, seeds, sizes, monkeypatch):
    calls = []
    monkeypatch.setattr(run, "run_benchmark", lambda **kw: calls.append(kw) or {})
    limit = ["--gpu-display-limit-mb", "0"]
    assert run.main(["--dataset", "bottle", "--all-models", *limit, *extra]) == 0
    (call,) = calls
    assert call["models"] == ["patchcore", "rd_plus_plus", "simplenet", "anomalydino"]
    assert (call["seeds"], call["n_train_values"]) == (seeds, sizes)
    assert call["threshold_quantile_p"] == 0.98
    assert call["settings"].display_limit_mb == 0
    assert call["settings"].experiments_root == "experiments_v2"
    assert call["settings"].splits_root == "splits_v2"
    required = call["settings"].reference_data_required
    assert set(required) == {"bottle", "wood", "pcb1", "casting", "can", "vial"}


# ── Compose files ────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "model", ["patchcore", "rd_plus_plus", "simplenet", "anomalydino"]
)
def test_compose_mounts(model):
    path = REPO_ROOT / "models" / model / "docker-compose.yml"
    service = yaml.safe_load(path.read_text())["services"][model]
    mounts = service["volumes"]
    assert "../../datasets:/app/datasets:ro" in mounts
    assert [m for m in mounts if "SPLITS_ROOT" in m and m.endswith(":ro")]
    assert not [
        m for m in mounts if m.startswith(("../../experiments", "../../splits"))
    ]
    assert not [m for m in mounts if ".git" in m]
    # Weights only from the cache, unless tools/model_weights.py fills it
    assert service["network_mode"] == "${BENCHMARK_NETWORK:-none}"
    (cache,) = [m for m in mounts if "container_cache" in m]
    assert cache.endswith(":${BENCHMARK_CACHE_MODE:-ro}")
    variable = "HF_HOME" if model == "patchcore" else "TORCH_HOME"
    assert f"{variable}={cache.split(':')[1]}" in service["environment"]
