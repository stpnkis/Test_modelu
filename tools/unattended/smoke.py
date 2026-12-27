"""``smoke``: a few short real runs, compared with the reference results."""

from __future__ import annotations

import time
from functools import partial
from typing import Any, Dict, List, Tuple

from benchmark.files import read_json
from benchmark.orchestrator import Settings, run_single, set_aside
from shared.results_io import PROFILE_FILE, RESULTS_FILE
from tools import simplenet_check
from tools.compare_results import compare_run, find_runs, read_run
from tools.unattended.common import (
    CONFIG,
    ERROR,
    OK,
    REPO_ROOT,
    SIMPLENET,
    SMOKE_ROOT,
    STATE,
    WARNING,
    Check,
    guarded,
    main_size,
    make_settings,
    make_spec,
    output_to,
    print_checks,
    require,
    store_outcome,
)

DATASET, N_TRAIN, SEED = "bottle", 10, 42
SMOKE_MODELS = ("patchcore", "anomalydino", "rd_plus_plus")
LIMIT_MINUTES = 15
# These two do not train a network, so their results must repeat.
EXACT_MODELS = ("patchcore", "anomalydino")


def compare_with_reference(
    root: str, model: str, dataset: str, n_train: int, seed: int
) -> Tuple[List[str], str]:
    """Return the values outside the tolerance and a text with all differences."""
    key = (dataset, model, CONFIG["preprocessing_mode"], n_train, seed)
    reference = find_runs(REPO_ROOT / "experiments").get(key)
    if reference is None:
        return ["no reference result"], "no reference result"
    path = find_runs(REPO_ROOT / root)[key]
    tolerance = CONFIG["tolerances"][model]
    result = compare_run(read_run(reference), read_run(path), tolerance)
    values = result["values"]
    text = f"AUROC {values['auroc']['new']} ({_signed(values['auroc'])}), " + ", ".join(
        f"{title} {_signed(values[name])}"
        for title, name in (("AU-PR", "average_precision"), ("FN", "fn"), ("FP", "fp"))
    )
    return result["problems"], text


def _signed(value: Dict[str, Any]) -> str:
    difference = value["difference"]
    if difference is None:
        return "?"
    return f"{difference:+d}" if isinstance(difference, int) else f"{difference:+.4f}"


def measurement_problems(result: Dict[str, Any], profile: Dict[str, Any]) -> List[str]:
    """Return what is missing in the measurement of the GPU."""
    problems = []
    for name, content in (("run", result), ("profile", profile)):
        guard = content["gpu_exclusivity"]
        if not guard["own_max_memory_mb"]:
            problems.append(f"{name}: own process not recognised")
        if guard["exclusive"] is not True:
            problems.append(f"{name}: the GPU was not verifiably free")
    for kind in ("idle", "peak"):
        memory = profile["memory"][kind] or {}
        if not memory.get("allocated_mb") or not memory.get("reserved_mb"):
            problems.append(f"no {kind} memory in the profile")
    return problems


def smoke_run(model: str, settings: Settings) -> List[Check]:
    spec = make_spec(model, DATASET, N_TRAIN, SEED)
    run_dir = REPO_ROOT / spec.results_dir(SMOKE_ROOT)
    if run_dir.exists():
        set_aside(spec, settings, "run", RuntimeError("the smoke test is repeated"))
    with open(settings.log_path, "a", 1, encoding="utf-8") as f, output_to(f):
        run_single(spec, settings)
    title = f"smoke {model}"
    result = read_json(run_dir / RESULTS_FILE)
    profile = read_json(run_dir / PROFILE_FILE)
    problems = measurement_problems(result, profile)
    memory = profile["memory"]["peak"] or {}
    checks = [
        Check(
            f"{title}: measurement",
            ERROR if problems else OK,
            "; ".join(problems)
            or f"median {profile['latency']['median_ms']} ms, peak "
            f"{memory['allocated_mb']} MiB, loaded detector gives the same scores",
            "See gpu_exclusivity in results.json and profile.json of this run.",
        )
    ]
    outside, text = compare_with_reference(SMOKE_ROOT, model, DATASET, N_TRAIN, SEED)
    if not outside:
        checks.append(Check(f"{title}: reference", OK, text))
    elif model in EXACT_MODELS:
        fix = (
            "No network is trained, so image, data, weights or code differ from the "
            "original. Do not change the tolerance."
        )
        text = f"outside the tolerance ({', '.join(outside)}): {text}"
        checks.append(Check(f"{title}: reference", ERROR, text, fix))
    else:
        text = f"outside the tolerance ({', '.join(outside)}): {text}"
        fix = "The training is not exactly repeatable on a GPU; only recorded."
        checks.append(Check(f"{title}: reference", WARNING, text, fix))
    return checks


def smoke_simplenet(settings: Settings, values: Dict[str, Any]) -> List[Check]:
    with open(settings.log_path, "a", encoding="utf-8") as f, output_to(f):
        result = simplenet_check.smoke(settings, main_size(DATASET))
    values["simplenet_epoch"] = {k: result[k] for k in ("epoch_s", "n_train")}
    memory = result["memory"]["peak"] or {}
    if not result["device"].startswith("cuda") or not memory.get("allocated_mb"):
        return [Check("smoke simplenet", ERROR, "not run on the GPU", scope=SIMPLENET)]
    difference = result["score_check"]["max_rel_difference"]
    text = f"2 epochs, {result['epoch_s']:.1f} s each, difference of the scores of the "
    return [
        Check("smoke simplenet", OK, f"{text}loaded detector {difference:.1e}"),
    ]


def smoke() -> int:
    """Run the smoke test, print the table and store the outcome."""
    ready = require("preflight")
    settings = make_settings(
        ready["display_limit_mb"],
        experiments_root=SMOKE_ROOT,
        log_path=STATE / "smoke.log",
        time_limit_s=1800,
    )
    settings.log_path.write_text("")
    print(f"Output of the containers: {settings.log_path.relative_to(REPO_ROOT)}")
    started = time.monotonic()
    checks: List[Check] = []
    values: Dict[str, Any] = {}
    log = f"Log: {settings.log_path.relative_to(REPO_ROOT)}"
    for model in SMOKE_MODELS:
        guarded(checks, f"smoke {model}", partial(smoke_run, model, settings), log)
    guarded(
        checks,
        "smoke simplenet",
        partial(smoke_simplenet, settings, values),
        "Log: reference_check/smoke/simplenet.txt",
        SIMPLENET,
    )
    minutes = (time.monotonic() - started) / 60
    status = OK if minutes <= LIMIT_MINUTES else WARNING
    checks.append(Check("duration", status, f"{minutes:.1f} minutes"))
    print()
    print_checks(checks)
    passed = store_outcome("smoke", checks, minutes=round(minutes, 2), **values)
    limited = any(c.status == ERROR and c.scope for c in checks)
    if not passed:
        print("NOT READY: the benchmark cannot be started.")
    elif limited:
        print("READY, BUT WITHOUT: simplenet. Next: python tools/brno.py run")
    else:
        print("READY. Next: python tools/brno.py run")
    return 0 if passed and not limited else 1
