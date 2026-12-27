"""``preflight``: check everything that can stop the benchmark. Nothing is trained."""

from __future__ import annotations

import io
import logging
import re
import shutil
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from typing import Dict, List, Optional

from benchmark.containers import running_containers
from benchmark.files import read_json
from benchmark.gpu_guard import check_gpu_free, query_gpu
from benchmark.orchestrator import Settings, watch_container
from benchmark.provenance import _run, code_fingerprint, git_state
from benchmark.weights import CACHE_DIR
from shared.dataset_registry import DATASET_CONFIGS
from shared.dataset_schema import IMAGE_EXTENSIONS
from tools import ast_check, check_reference_data, model_weights, simplenet_check
from tools.compare_results import find_runs
from tools.inspect_dataset import read_masks
from tools.tool_containers import compose_command, container_name, run_probe
from tools.unattended.common import (
    CONFIG,
    ERROR,
    GB,
    MAIN_ROOT,
    MODELS,
    OFFICIAL_IMAGE,
    OK,
    REPEAT_ROOT,
    REPO_ROOT,
    SIMPLENET,
    STATE,
    WARNING,
    Check,
    guarded,
    image_id,
    make_settings,
    output_to,
    owner_is_current_user,
    print_checks,
    store_outcome,
)

REQUIRED_SPACE_GB = 60
OFFICIAL_DOCKERFILE = "third_party/simplenet_official.Dockerfile"
BUILD_OFFICIAL = (
    f"docker build -t {OFFICIAL_IMAGE} -f {OFFICIAL_DOCKERFILE} third_party"
)
# Images in train/good, test/good and the other test directories (= masks) of MVTec AD
MVTEC_COUNTS = {"wood": (247, 19, 60), "screw": (320, 41, 119), "pill": (267, 26, 141)}
PROBE_INTERVAL_S = 1.0


# ── Repository, Docker, GPU, disk ────────────────────────────────────────────


def check_code() -> List[Check]:
    commit = _run(["git", "rev-parse", "HEAD"], REPO_ROOT)
    changed = _run(["git", "status", "--porcelain", "--untracked-files=no"], REPO_ROOT)
    new = _run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--"]
        + ["tools", "third_party"],
        REPO_ROOT,
    )
    if changed or new or git_state(REPO_ROOT)["git_dirty"]:
        fix = "See `git status`; commit or undo the changes, then repeat preflight."
        code = Check("commit", ERROR, f"{commit[:7]} with uncommitted changes", fix)
    else:
        code = Check("commit", OK, f"{commit}, no uncommitted changes")
    output = io.StringIO()
    with redirect_stdout(output):
        result = ast_check.main([])
    last = (output.getvalue().strip().splitlines() or ["no output"])[-1]
    fix = "Run `python tools/ast_check.py`. A complete clone of the branch is needed."
    return [code, Check("computation code", ERROR if result else OK, last, fix)]


def check_images() -> List[Check]:
    version = _run(["docker", "version", "-f", "{{.Server.Version}}"], REPO_ROOT)
    checks = [Check("docker", OK, f"server {version}")]
    for name in (*MODELS, OFFICIAL_IMAGE):
        official = name == OFFICIAL_IMAGE
        fix = f"docker compose -f models/{name}/docker-compose.yml build"
        guarded(
            checks,
            f"image {name}",
            lambda name=name: [Check(f"image {name}", OK, image_id(name)[:19])],
            BUILD_OFFICIAL if official else f"{fix} (only if it was never built)",
            SIMPLENET if official else None,
        )
    return checks


def check_leftovers() -> List[Check]:
    names = running_containers()
    if names:
        fix = f"If no benchmark is running: docker kill {' '.join(names)}"
        return [Check("containers", ERROR, f"still running: {', '.join(names)}", fix)]
    return [Check("containers", OK, "no benchmark container is running")]


def check_gpu(display_limit_mb: float) -> List[Check]:
    snapshot = query_gpu()
    text = f"driver {snapshot.driver_version}, {snapshot.memory_used_mb:.0f} MiB used"
    checks = [Check("nvidia-smi", OK, f"output understood: {text}")]
    fix = (
        "Compute processes (also browsers): their owner has to end them. Desktop: "
        "`sudo systemctl isolate multi-user.target`, or a higher "
        "--gpu-display-limit-mb."
    )
    guarded(checks, "GPU free", lambda: _gpu_free(display_limit_mb), fix)
    return checks


def _gpu_free(display_limit_mb: float) -> List[Check]:
    listed = check_gpu_free(display_limit_mb).processes
    return [
        Check(
            "GPU free",
            OK,
            f"{len(listed)} graphics processes, limit {display_limit_mb:.0f} MiB",
        )
    ]


def check_space() -> List[Check]:
    free = shutil.disk_usage(REPO_ROOT).free / GB
    text = f"{free:.0f} GB free, {REQUIRED_SPACE_GB} GB needed"
    status = OK if free >= REQUIRED_SPACE_GB else ERROR
    return [Check("disk space", status, text, "Free some space on this file system.")]


def check_old_results() -> List[Check]:
    """Results of another version of the code would block their runs."""
    code = {model: code_fingerprint(REPO_ROOT, model) for model in MODELS}
    other, count = [], 0
    for root in (MAIN_ROOT, REPEAT_ROOT):
        for key, path in find_runs(REPO_ROOT / root).items():
            count += 1
            stored = (read_json(path).get("fingerprint") or {}).get("code_sha256")
            if stored != code[key[1]]:
                other.append(f"{root}/{key[0]}/{key[1]}")
    if other:
        fix = f"Move {MAIN_ROOT}/ and {REPEAT_ROOT}/ away, or restore the old code."
        text = f"{len(other)} runs of another code version, e.g. {other[0]}"
        return [Check("existing results", ERROR, text, fix)]
    return [Check("existing results", OK, f"{count} finished runs of this version")]


# ── Containers ───────────────────────────────────────────────────────────────


def pinned_versions(text: str) -> Dict[str, str]:
    """Return ``{package: version}`` of all ``package==version`` lines."""
    pattern = r"^\s*([\w.-]+)(?:\[[\w,]+\])?==([\w.]+)"
    return dict(re.findall(pattern, text, re.MULTILINE))


def expected_versions(image: str) -> Dict[str, str]:
    """Return the versions an image must contain, from its Dockerfile."""
    model = SIMPLENET if image == OFFICIAL_IMAGE else image
    directory = REPO_ROOT / "models" / model
    base = re.search(
        r"pytorch/pytorch:([\d.]+)-cuda([\d.]+)", (directory / "Dockerfile").read_text()
    )
    versions = {"torch": base[1], "cuda": base[2]}
    versions |= pinned_versions((directory / "requirements.txt").read_text())
    if image == OFFICIAL_IMAGE:
        versions |= pinned_versions((REPO_ROOT / OFFICIAL_DOCKERFILE).read_text())
    return versions


def _probe_command(image: str, name: str, arguments: List[str]) -> List[str]:
    if image != OFFICIAL_IMAGE:
        return compose_command(image, name, arguments)
    command = simplenet_check.official_command(STATE, "wood", STATE / "probe", name)
    position = command.index("-w")
    tools = ["-v", f"{REPO_ROOT / 'tools'}:/app/tools:ro", "-w", "/app", image]
    return [*command[:position], *tools, "python", *arguments]


def check_environment(image: str, settings: Settings) -> List[Check]:
    """Start a container: versions, GPU, writing, owner and read-only mounts."""
    expected = expected_versions(image)
    file_name = f".probe-{image}"
    official = image == OFFICIAL_IMAGE
    if official:
        (STATE / "probe").mkdir(parents=True, exist_ok=True)
        writable, target = "/results", STATE / "probe"
        read_only = ["/official", "/data", "/cache/torch"]
    else:
        writable, target = settings.experiments_root, REPO_ROOT / MAIN_ROOT
        cache = "huggingface" if image == "patchcore" else "torch"
        read_only = ["datasets", settings.splits_root, "shared", f"/cache/{cache}"]
    packages = [name for name in expected if name not in ("torch", "cuda")]
    arguments = ["tools/container_probe.py", "environment"]
    arguments += ["--file-name", file_name, "--packages", *packages]
    arguments += ["--writable", writable, "--read-only", *read_only]
    name = container_name(image, "probe")
    monitor = watch_container(name, settings, PROBE_INTERVAL_S)
    log = STATE / "containers" / f"{image}_environment.log"
    command = _probe_command(image, name, arguments)
    try:
        result = run_probe(command, name, settings, log, monitor)
        created = target / file_name
        owned = created.exists() and owner_is_current_user(created)
    finally:
        # The probe must not leave anything, not even where it should not write.
        for directory in (target, REPO_ROOT / "datasets", REPO_ROOT / "shared"):
            (directory / file_name).unlink(missing_ok=True)
        (REPO_ROOT / settings.splits_root / file_name).unlink(missing_ok=True)
        for cache_directory in (REPO_ROOT / CACHE_DIR).glob("*"):
            (cache_directory / file_name).unlink(missing_ok=True)

    versions, gpu = result["versions"], result["gpu"]
    wrong = [
        f"{package} {versions.get(package)} instead of {version}"
        for package, version in expected.items()
        if versions.get(package) != version
    ]
    text = "torch {torch}, CUDA {cuda}, torchvision {torchvision}".format(**versions)
    title = f"container {image}"
    # Other packages only cause a warning: the original images cannot be replaced, and
    # the comparison in the smoke test shows whether the results agree.
    basis = any(versions.get(name) != expected[name] for name in ("torch", "cuda"))
    checks = [
        Check(
            f"{title}: versions",
            ERROR if basis else WARNING if wrong else OK,
            ", ".join(wrong) or f"{text}, {len(packages)} pinned packages",
            f"The image was built from other files. Rebuild it: {BUILD_OFFICIAL}"
            if official
            else "Keep the image if it is older than the reference results (17 April "
            "2026) and write the versions down. Otherwise restore the original one.",
        )
    ]
    problems = []
    if not gpu["available"]:
        problems.append("PyTorch does not see the GPU")
    else:
        if not gpu["difference"] < 1e-3:
            problems.append(f"wrong result on the GPU: {gpu['difference']}")
        if not monitor.own_max_memory_mb:
            problems.append("nvidia-smi does not show the process of the container")
        if monitor.exclusive is not True:
            problems.append("the GPU was not verifiably free")
    checks.append(
        Check(
            f"{title}: GPU",
            ERROR if problems else OK,
            "; ".join(problems)
            or f"{gpu['name']}, own process recognised "
            f"({monitor.own_max_memory_mb:.0f} MiB)",
            "Check the NVIDIA Container Toolkit: docker run --rm --gpus all "
            f"{image if official else f'{image}-{image}'} nvidia-smi -L",
        )
    )
    problems = []
    for entry in result["directories"]:
        if not entry["exists"]:
            problems.append(f"{entry['path']} is not mounted")
        elif entry["expected"] == "writable" and entry["write_error"]:
            problems.append(f"{entry['path']}: {entry['write_error']}")
        elif entry["expected"] == "read-only" and not entry["write_error"]:
            problems.append(f"{entry['path']} is writable")
    if not problems and not owned:
        problems.append(f"files in {writable} do not belong to the current user")
    checks.append(
        Check(
            f"{title}: files",
            ERROR if problems else OK,
            "; ".join(problems) or "results writable and owned, inputs read-only",
            f"Check owner and permissions: ls -ld {MAIN_ROOT} {STATE.name}",
        )
    )
    return checks


def check_weights(model: str, settings: Settings) -> List[Check]:
    record = model_weights.prepare_model(model, settings)
    text = f"{record['name']}, SHA-256 {record['sha256'][:12]}, loaded without network"
    title = f"weights {model}"
    if model == "anomalydino" and record["source"] == "download":
        return [
            Check(
                title,
                WARNING,
                f"{text}; DINOv2 code downloaded now",
                f"The Docker volume {model_weights.DINO_VOLUME} of the original "
                f"benchmark was not found. The smoke test shows whether scores agree.",
            )
        ]
    return [Check(title, OK, text)]


def check_pytest(settings: Settings) -> List[Check]:
    version = model_weights.prepare_pytest(settings)
    return [Check("pytest for SimpleNet", OK, f"version {version} in the cache")]


# ── Data ─────────────────────────────────────────────────────────────────────


def check_data(dataset: str, original: Path) -> List[Check]:
    """Compare images and splits with the original; the record allows the runs."""
    log = STATE / f"data_{dataset}.txt"
    with open(log, "w", encoding="utf-8") as f, output_to(f):
        record = check_reference_data.check_and_store(original, dataset)
    title, shown = f"data {dataset}", log.relative_to(REPO_ROOT)
    if not record["passed"]:
        text = f"{len(record['problems'])} problems, first: {record['problems'][0]}"
        fix = f"Details: {shown}. Do not edit images; without a solution, this dataset "
        return [Check(title, ERROR, text, fix + "is left out.", dataset)]
    text = f"same images and {len(record['splits'])} splits as in the original"
    if record["warnings"]:
        fix = f"All splits concerned: {shown}"
        return [Check(title, WARNING, f"{text}; {record['warnings'][0]}", fix)]
    return [Check(title, OK, text)]


def check_masks(dataset: str) -> List[Check]:
    """Masks influence only AU-PRO of RD++, so problems are warnings."""
    root = REPO_ROOT / "datasets" / dataset / DATASET_CONFIGS[dataset].data_subdir
    title = f"masks {dataset}"
    masks = read_masks(root)
    expected = DATASET_CONFIGS[dataset].has_masks
    if masks is None:
        status = WARNING if expected else OK
        return [Check(title, status, "missing" if expected else "none, as expected")]
    problems = [
        f"{len(names)} {text} (e.g. {names[0]})"
        for names, text in (
            (masks.empty, "empty"),
            (masks.wrong_size, "with another size than the image"),
            (masks.without_image, "without an image"),
            (masks.images_without_mask, "images without a mask"),
        )
        if names
    ]
    if problems:
        fix = "Only AU-PRO of RD++ is affected. Note it; do not change the masks."
        return [Check(title, WARNING, ", ".join(problems), fix)]
    return [Check(title, OK, f"{masks.count} masks, none empty, sizes of the images")]


def _count(directory: Path, suffix: str = "") -> int:
    if not directory.is_dir():
        return 0
    return sum(
        path.suffix.lower() in IMAGE_EXTENSIONS and path.stem.endswith(suffix)
        for path in directory.iterdir()
    )


def check_mvtec(root: Path) -> List[Check]:
    """Count the images of the categories for the SimpleNet comparison."""
    checks = []
    for category, expected in MVTEC_COUNTS.items():
        directory = root / category
        tests = directory / "test"
        defects = [d for d in tests.glob("*") if d.is_dir() and d.name != "good"]
        found = (
            _count(directory / "train/good"),
            _count(tests / "good"),
            sum(map(_count, defects)),
        )
        masks = sum(_count(directory / "ground_truth" / d.name) for d in defects)
        text = "train {}, test {} + {}, masks {}".format(*found, masks)
        correct = found == expected and masks == expected[2]
        checks.append(
            Check(
                f"MVTec AD {category}",
                OK if correct else ERROR,
                text if correct else f"{text}; expected {expected}",
                "MVTec AD in its original structure is needed: --mvtec <directory>",
                SIMPLENET,
            )
        )
    return checks


# ── Command ──────────────────────────────────────────────────────────────────


def preflight(original: Path, mvtec: Path, display_limit_mb: Optional[float]) -> int:
    """Run all checks, print the table and store the outcome."""
    if display_limit_mb is None:
        display_limit_mb = CONFIG["gpu"]["display_limit_mb"]
    settings = make_settings(display_limit_mb, time_limit_s=1800)
    original, mvtec = original.expanduser().resolve(), mvtec.expanduser().resolve()
    checks: List[Check] = []
    # Messages of the used modules, e.g. single failed queries of nvidia-smi
    logging.basicConfig(filename=STATE / "preflight.log", filemode="w", force=True)
    guarded(checks, "commit", check_code, "The folder has to be a complete git clone.")
    start_docker = "Start Docker and check `docker info`."
    guarded(checks, "docker", check_images, start_docker)
    guarded(checks, "containers", check_leftovers, start_docker)
    driver = "`nvidia-smi` has to work on this computer; check the driver."
    guarded(checks, "nvidia-smi", partial(check_gpu, display_limit_mb), driver)
    guarded(checks, "disk space", check_space)
    damaged = "Move the damaged file away; `run` repeats what is missing."
    guarded(checks, "existing results", check_old_results, damaged)
    internet = "Docker and, once, internet access are needed. Then repeat preflight."
    for model in MODELS:
        name = f"weights {model}"
        guarded(checks, name, partial(check_weights, model, settings), internet)
    guarded(
        checks,
        "pytest for SimpleNet",
        partial(check_pytest, settings),
        internet,
        SIMPLENET,
    )
    for image in (*MODELS, OFFICIAL_IMAGE):
        guarded(
            checks,
            f"container {image}",
            partial(check_environment, image, settings),
            f"Log: {STATE.name}/containers/{image}_environment.log",
            SIMPLENET if image == OFFICIAL_IMAGE else None,
        )
    if original == REPO_ROOT or not (original / "datasets").is_dir():
        text = f"{original} is not the checkout of the original benchmark"
        checks.append(Check("original", ERROR, text, "--original <directory>"))
    else:
        for dataset in DATASET_CONFIGS:
            for name, check in (
                ("data", partial(check_data, dataset, original)),
                ("masks", partial(check_masks, dataset)),
            ):
                fix = f"Look at datasets/{dataset} and brno_state/data_{dataset}.txt."
                guarded(checks, f"{name} {dataset}", check, fix, dataset)
    guarded(checks, "MVTec AD", partial(check_mvtec, mvtec), "--mvtec", SIMPLENET)

    print()
    print_checks(checks)
    passed = store_outcome(
        "preflight",
        checks,
        display_limit_mb=display_limit_mb,
        original=str(original),
        mvtec=str(mvtec),
    )
    limited = sorted({c.scope for c in checks if c.status == ERROR and c.scope})
    if not passed:
        print("NOT READY: solve the errors above and repeat preflight.")
    elif limited:
        print(f"READY, BUT WITHOUT: {', '.join(limited)}. Next: smoke")
    else:
        print("READY. Next: python tools/brno.py smoke")
    return 0 if passed and not limited else 1
