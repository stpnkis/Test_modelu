"""``run``: work through the plan without supervision.

A failed run never stops the others. The queue keeps no list of finished work: after a
restart it goes through the whole plan again and the orchestrator recognises finished
runs by their fingerprints. ``status.json`` is only information for ``status``.
"""

from __future__ import annotations

import os
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional, TextIO

from benchmark.containers import (
    DockerError,
    StopRequested,
    running_containers,
    stop_container,
)
from benchmark.gpu_guard import GpuBusyError, GpuQueryError, check_gpu_free
from benchmark.orchestrator import (
    IncompleteRunError,
    RunFailedError,
    aggregate,
    run_single,
    set_aside,
)
from benchmark.reference_data import ReferenceDataError
from benchmark.simplenet_gate import SimpleNetGateError, gate_problem
from shared.results_io import PROFILE_FILE, RESULTS_FILE
from tools import compare_results, simplenet_check
from tools.unattended.common import (
    CONFIG,
    GB,
    MAIN_ROOT,
    REPEAT_ROOT,
    REPO_ROOT,
    SIMPLENET,
    STATE,
    current_code,
    make_settings,
    make_spec,
    now,
    output_to,
    read_state,
    require,
    scoped_errors,
    write_state,
)
from tools.unattended.plan import (
    COMPARE,
    GPU_TESTS,
    PHASES,
    REPEATED,
    DurationModel,
    Item,
    build_plan,
    format_hours,
)
from tools.unattended.smoke import EXACT_MODELS, compare_with_reference

WAIT_S = 300.0  # between two attempts while the GPU is not free
MAX_WAIT_S = 12 * 3600.0
MIN_SPACE_GB = 10
TIME_LIMIT_S = 12 * 3600.0  # for one container, against a hanging one

WAITING, RUNNING, DONE = "waiting", "running", "done"
FAILED, POSTPONED, OMITTED = "failed", "postponed", "omitted"
REPORT_DIR = simplenet_check.CHECK_DIR


class QueueStopped(RuntimeError):
    """The queue cannot go on; the same command continues later."""


class BusyError(RuntimeError):
    """Another container of the benchmark is running."""


class ComparisonFailed(RuntimeError):
    """SimpleNet does not agree with the official code."""


# These errors do not concern a single run. The queue waits and tries again.
WAIT_FOR = (GpuBusyError, GpuQueryError, DockerError, BusyError)
# Results are missing for a known reason, which is not a failure of the run.
REFUSED = (ReferenceDataError, SimpleNetGateError)


class Queue:
    """Process all items, write ``status.json`` and the log."""

    def __init__(self, until: int, terminal: TextIO, log: TextIO) -> None:
        preflight, smoke = require("preflight"), require("smoke")
        self.items = build_plan(until)
        self.excluded = scoped_errors(preflight, smoke)
        self.mvtec = Path(preflight["mvtec"])
        self.code = preflight["code_sha256"]
        self.settings = make_settings(
            preflight["display_limit_mb"],
            log_path=STATE / "run.log",
            time_limit_s=TIME_LIMIT_S,
        )
        self.previous = read_state("status") or {}
        self.durations = DurationModel(smoke.get("simplenet_epoch"))
        self.on_hold: Dict[str, str] = {}  # dataset and reason
        self.waited_s = 0.0  # since the last finished item
        self.waiting_for = ""
        self.terminal, self.log = terminal, log
        self.entries: Dict[Item, Dict[str, Any]] = {
            item: {
                "phase": item.phase,
                "name": str(item),
                "state": WAITING,
                "reason": None,
                "seconds": None,
                "attempts": 0,
                "reference": None,
            }
            for item in self.items
        }
        self.load_durations()
        self.status: Dict[str, Any] = {
            "pid": os.getpid(),
            "started": now(),
            "until": until,
            "state": RUNNING,
            "message": None,
            "current": None,
        }

    def load_durations(self) -> None:
        """Keep the durations that were measured before an interruption."""
        measured = {
            entry["name"]: entry["seconds"]
            for entry in self.previous.get("items", [])
            if entry["seconds"]
        }
        for item, entry in self.entries.items():
            entry["seconds"] = measured.get(str(item))
            if entry["seconds"]:
                self.durations.add(item, entry["seconds"])

    # ── Output ───────────────────────────────────────────────────────────────

    def say(self, text: str) -> None:
        """Write a line to the terminal and to the log."""
        line = f"{now()}  {text}"
        self.log.write(line + "\n")
        self.log.flush()
        try:
            print(line, file=self.terminal, flush=True)
        except OSError:  # the terminal is gone
            pass

    def save(self, **changes: Any) -> None:
        self.status.update(changes)
        remaining = [i for i in self.items if self.entries[i]["state"] == WAITING]
        value = {
            **self.status,
            "updated": now(),
            "on_hold": self.on_hold,
            "expected_s": self.durations.total(remaining),
            "items": list(self.entries.values()),
        }
        write_state("status", value)

    def mark(self, item: Item, state: str, reason: Optional[str] = None) -> None:
        entry = self.entries[item]
        repeated = (entry["state"], entry["reason"]) == (state, reason)
        entry.update({"state": state, "reason": reason})
        if state in (FAILED, POSTPONED, OMITTED) and not repeated:
            self.say(f"{state.upper():<9} {item}: {reason}")
        self.save()

    # ── Conditions ───────────────────────────────────────────────────────────

    def obstacle(self, item: Item) -> Optional[tuple]:
        """Return state and reason if an item must not be started."""
        for scope in (item.model, item.dataset if not item.step else None):
            if scope in self.excluded:
                return OMITTED, self.excluded[scope]
        if item.step:
            return None
        if item.dataset in self.on_hold and not self.has_file(item, PROFILE_FILE):
            return POSTPONED, f"{item.dataset} is on hold"
        if item.model == SIMPLENET:
            problem = gate_problem(REPO_ROOT)
            if problem:
                return OMITTED, problem
        return None

    def has_file(self, item: Item, name: str) -> bool:
        """Return whether a file of the result of a benchmark run exists."""
        spec = make_spec(item.model, item.dataset, item.n_train, item.seed)
        return (REPO_ROOT / spec.results_dir(item.root) / name).exists()

    def check_code(self) -> None:
        """Stop before results of two versions of the code are mixed."""
        if current_code() != self.code:
            raise QueueStopped(
                "the code changed while the queue was running. Undo the change "
                "(git status, git diff)"
            )

    def check_space(self) -> None:
        free = shutil.disk_usage(REPO_ROOT).free / GB
        if free < MIN_SPACE_GB:
            raise QueueStopped(
                f"only {free:.1f} GB of disk space left, at least {MIN_SPACE_GB} GB "
                f"are needed"
            )

    def wait(self, reason: BaseException) -> None:
        if self.waited_s >= MAX_WAIT_S:
            raise QueueStopped(f"waited {MAX_WAIT_S / 3600:.0f} hours. {reason}")
        if str(reason) != self.waiting_for:
            self.waiting_for = str(reason)
            self.say(f"WAITING   {reason}")
        self.save(state=WAITING, message=str(reason))
        time.sleep(WAIT_S)
        self.waited_s += WAIT_S

    def stop_orphans(self) -> None:
        """Stop the container of a queue that was killed.

        Its results are useless, because nobody watched the GPU. Containers that were
        started by others are left alone; the queue waits for them.
        """
        for name in running_containers():
            if name.endswith(f"-{self.previous.get('pid')}"):
                self.say(f"Stopping {name}, left over from an interrupted queue")
                stop_container(name)
                while name in running_containers():
                    time.sleep(0.5)

    # ── Execution ────────────────────────────────────────────────────────────

    def execute(self, item: Item) -> bool:
        """Complete one item; return ``False`` if it was finished before."""
        if not item.step:
            return self.execute_run(item)
        if item.step == GPU_TESTS:
            if simplenet_check.gpu_tests_problem() is None:
                return False
            if not simplenet_check.run_gpu_tests(self.settings):
                raise ComparisonFailed("the tests on the GPU have failed")
            return True
        if item.step == COMPARE:
            return self.compare_simplenet()
        return simplenet_check.run_category(
            item.step, item.dataset, self.mvtec, self.settings
        )

    def execute_run(self, item: Item) -> bool:
        spec = make_spec(item.model, item.dataset, item.n_train, item.seed)
        settings = make_settings(
            self.settings.display_limit_mb,
            experiments_root=item.root,
            log_path=self.settings.log_path,
            time_limit_s=TIME_LIMIT_S,
        )
        for _ in range(3):  # a damaged profile can hide a damaged run
            try:
                return run_single(spec, settings)
            except IncompleteRunError as error:
                # No container of the benchmark is running, see process().
                self.say(f"Interrupted {error.step} of {item} moved to _aborted/")
                set_aside(spec, settings, error.step, error)
        return run_single(spec, settings)

    def compare_simplenet(self) -> bool:
        """Apply the criterion; repeat the original code where the rule asks for it."""
        if gate_problem(REPO_ROOT) is None:
            return False
        for category in simplenet_check.evaluate()["repeat_needed"]:
            self.say(f"{category}: criterion exceeded, repeating the official code")
            simplenet_check.run_category(
                "official_repeat", category, self.mvtec, self.settings
            )
        if simplenet_check.main(["compare"]) != 0:
            problems = simplenet_check.evaluate()["problems"]
            raise ComparisonFailed("; ".join(problems))
        for category, row in simplenet_check.evaluate()["categories"].items():
            if row["note"]:
                self.say(f"NOTE      SimpleNet {category}: {row['note']}")
        return True

    def process(self, item: Item) -> None:
        """Bring one item to a final state. Only a stop of the queue is passed on."""
        entry = self.entries[item]
        obstacle = self.obstacle(item)
        if obstacle:
            self.mark(item, *obstacle)
            return
        while True:
            started = time.monotonic()
            # Only the profile may be missing; then the duration says nothing.
            complete = bool(item.step) or not self.has_file(item, RESULTS_FILE)
            try:
                self.check_code()
                self.check_space()
                others = running_containers()
                if others:
                    raise BusyError(f"Running already: {', '.join(others)}")
                if self.waiting_for:
                    check_gpu_free(self.settings.display_limit_mb)
                    self.waiting_for = ""
                    self.say(f"CONTINUE  {item}")
                self.save(
                    state=RUNNING,
                    message=None,
                    current={"name": str(item), "phase": item.phase, "since": now()},
                )
                executed = self.execute(item)
            except WAIT_FOR as error:
                self.wait(error)
                continue
            except REFUSED as error:
                self.mark(item, OMITTED, str(error))
                return
            except QueueStopped:
                raise
            except Exception as error:
                if not self.docker_works():
                    continue  # not the fault of the run; the next attempt waits
                if not isinstance(error, (RunFailedError, ComparisonFailed)):
                    self.log.write(traceback.format_exc())
                entry["attempts"] += 1
                self.mark(item, FAILED, f"{type(error).__name__}: {error}")
                return
            break
        self.waited_s = 0.0
        if executed:
            seconds = time.monotonic() - started
            entry["attempts"] += 1
            if complete:
                entry["seconds"] = round(seconds, 1)
                self.durations.add(item, seconds)
            self.say(f"DONE      {item} ({seconds / 60:.1f} min)")
        self.mark(item, DONE)
        if not item.step:
            self.after_run(item, executed)

    def docker_works(self) -> bool:
        try:
            running_containers()
        except DockerError:
            return False
        return True

    def after_run(self, item: Item, executed: bool) -> None:
        """Compare with the reference and rebuild the summary of all seeds."""
        try:
            if item.root == MAIN_ROOT and item.model != SIMPLENET:
                self.compare_run(item)
            self.summarize(item, executed)
        except Exception as error:  # the run itself is finished
            self.log.write(traceback.format_exc())
            self.say(f"WARNING   {item}: {type(error).__name__}: {error}")

    def compare_run(self, item: Item) -> None:
        outside, text = compare_with_reference(
            item.root, item.model, item.dataset, item.n_train, item.seed
        )
        if not outside:
            self.entries[item]["reference"] = f"ok: {text}"
            return
        text = f"outside the tolerance ({', '.join(outside)}): {text}"
        self.entries[item]["reference"] = text
        self.say(f"REFERENCE {item}: {text}")
        if item.model in EXACT_MODELS and item.dataset not in self.on_hold:
            self.on_hold[item.dataset] = f"{item} {text}"
            self.say(f"ON HOLD   {item.dataset}: its other runs are postponed")

    def summarize(self, item: Item, executed: bool) -> None:
        group = [
            other
            for other in self.items
            if not other.step
            and (other.model, other.dataset, other.n_train, other.root)
            == (item.model, item.dataset, item.n_train, item.root)
        ]
        if any(self.entries[other]["state"] != DONE for other in group):
            return
        spec = make_spec(item.model, item.dataset, item.n_train, item.seed)
        run_dir = REPO_ROOT / spec.results_dir(item.root)
        summary = run_dir.parent / "summary.json"
        if summary.exists() and not executed:
            results = run_dir / RESULTS_FILE
            if summary.stat().st_mtime >= results.stat().st_mtime:
                return
        aggregate(
            make_settings(self.settings.display_limit_mb, experiments_root=item.root),
            item.dataset,
            item.model,
            [other.seed for other in group],
            item.n_train,
            CONFIG["preprocessing_mode"],
        )

    # ── Whole queue ──────────────────────────────────────────────────────────

    def announce(self) -> None:
        runs = sum(not item.step for item in self.items)
        self.say(f"{runs} runs, {len(self.items) - runs} steps of the comparison")
        hours = format_hours(self.durations.total(self.items))
        self.say(f"Expected duration, including finished runs: {hours}")
        for scope, reason in self.excluded.items():
            self.say(f"WITHOUT {scope}: {reason}")

    def work(self) -> None:
        while True:
            try:
                self.stop_orphans()
                break
            except DockerError as error:
                self.wait(error)
        self.save()
        phase = 0
        for item in self.items:
            if item.phase != phase:
                phase = item.phase
                self.say(f"===== Phase {phase}: {PHASES[phase]} =====")
            self.process(item)
        again = [i for i in self.items if self.entries[i]["state"] in (FAILED, OMITTED)]
        if any(self.entries[item]["state"] == FAILED for item in again):
            self.say("===== Failed runs are repeated once =====")
            # Omitted items as well: the comparison of SimpleNet may pass now.
            for item in again:
                self.process(item)

    def report(self) -> None:
        """Store the comparisons of all runs in ``reference_check/``."""
        reference = ["--reference", str(REPO_ROOT / "experiments")]
        new = ["--new", str(REPO_ROOT / MAIN_ROOT)]
        path = REPORT_DIR / "comparison_with_reference.json"
        compare_results.main([*reference, *new, "--save-json", str(path)])
        if not any(item.root == REPEAT_ROOT for item in self.items):
            return
        dataset, seed = REPEATED[0], str(REPEATED[1])
        reference = ["--reference", str(REPO_ROOT / MAIN_ROOT)]
        new = ["--new", str(REPO_ROOT / REPEAT_ROOT)]
        path = REPORT_DIR / f"repeatability_{dataset}_{seed}.json"
        options = ["--dataset", dataset, "--seed", seed, "--save-json", str(path)]
        compare_results.main([*reference, *new, *options])

    def run(self) -> int:
        """Process the plan. Returns 0 only if every planned item is done."""
        self.announce()
        try:
            self.work()
            self.report()
        except StopRequested as error:
            self.finish("stopped", f"stopped by {error}")
            return 130
        except QueueStopped as error:
            self.finish("stopped", str(error))
            return 2
        states = [entry["state"] for entry in self.entries.values()]
        counts = {s: states.count(s) for s in (DONE, FAILED, POSTPONED, OMITTED)}
        text = ", ".join(f"{count} {state}" for state, count in counts.items() if count)
        self.finish("finished", text)
        return 0 if counts[DONE] == len(states) else 1

    def finish(self, state: str, message: str) -> None:
        self.save(state=state, message=message, current=None)
        self.say(f"Queue {state}: {message}")
        if state == "stopped":
            self.say("The same command continues: python tools/brno.py run")


def run(until: int) -> int:
    """Start or continue the queue."""
    STATE.mkdir(exist_ok=True)
    with open(STATE / "run.log", "a", 1, encoding="utf-8") as log:
        queue = Queue(until, sys.stdout, log)
        print(f"Log: {queue.settings.log_path.relative_to(REPO_ROOT)}")
        with output_to(log):
            return queue.run()
