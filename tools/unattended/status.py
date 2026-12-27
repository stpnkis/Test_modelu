"""``status``: show what the queue has done. Only reads, so it can run at any time."""

from __future__ import annotations

import shutil
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Dict, List

from tools.unattended.common import (
    GB,
    REPO_ROOT,
    current_code,
    is_alive,
    read_state,
    scoped_errors,
)
from tools.unattended.plan import PHASES, DurationModel, build_plan, format_hours
from tools.unattended.queue import DONE, FAILED, OMITTED, POSTPONED, WAITING


def _age(since: str) -> str:
    minutes = (datetime.now() - datetime.fromisoformat(since)).total_seconds() / 60
    return f"{minutes / 60:.1f} h" if minutes >= 90 else f"{minutes:.0f} min"


def _print_preparation() -> None:
    code = current_code()
    for name in ("preflight", "smoke"):
        record = read_state(name)
        if record is None:
            print(f"{name:<10} not run yet")
            continue
        text = "passed" if record["passed"] else "NOT PASSED"
        if record["code_sha256"] != code:
            text += ", but the code has changed since; repeat it"
        print(f"{name:<10} {text} ({record['timestamp']})")
        for scope, reason in scoped_errors(record).items():
            print(f"{'':<10} without {scope}: {reason}")


def _print_plan() -> None:
    """Show the plan with expected durations before the first start."""
    smoke = read_state("smoke") or {}
    durations = DurationModel(smoke.get("simplenet_epoch"))
    print("\nThe queue has not been started. Plan:")
    items = build_plan()
    for phase, title in PHASES.items():
        group = [item for item in items if item.phase == phase]
        runs = sum(not item.step for item in group)
        hours = format_hours(durations.total(group))
        print(f"  {phase}  {runs:>3} runs  {title}\n{'':>15}{hours}")
    print(f"  All: {format_hours(durations.total(items))}")


def _print_items(entries: List[Dict[str, Any]], state: str, title: str) -> None:
    """List the items of one state; the same reason is printed only once."""
    reasons: Dict[str, List[str]] = {}
    for entry in entries:
        if entry["state"] == state:
            reasons.setdefault(entry["reason"], []).append(entry["name"])
    if reasons:
        print(f"\n{title}")
    for reason, names in reasons.items():
        for name in names[:4]:
            print(f"  {name}")
        if len(names) > 4:
            print(f"  ... and {len(names) - 4} more")
        print(f"    reason: {reason}")


def status() -> int:
    _print_preparation()
    free = shutil.disk_usage(REPO_ROOT).free / GB
    print(f"{'disk':<10} {free:.0f} GB free")
    queue = read_state("status")
    if queue is None:
        _print_plan()
        return 0

    active = queue["state"] in ("running", "waiting")
    text = queue["state"]
    if active and not is_alive(queue["pid"]):
        active = False
        text = "INTERRUPTED (e.g. power failure). Continue: python tools/brno.py run"
    elif queue["state"] == "waiting":
        text = f"WAITING, trying again every 5 minutes: {queue['message']}"
    elif queue["message"]:
        text += f": {queue['message']}"
    print(f"\n{'queue':<10} {text}")
    print(f"{'':<10} started {queue['started']}, last change {queue['updated']}")
    if active and queue["current"]:
        current = queue["current"]
        print(
            f"{'now':<10} phase {current['phase']}: {current['name']}, since "
            f"{_age(current['since'])}"
        )
    for dataset, reason in queue["on_hold"].items():
        print(f"\n!!! {dataset.upper()} IS ON HOLD: {reason}")
        print("!!! No network is trained here, so data, image, weights or code differ.")

    entries = queue["items"]
    states = (DONE, WAITING, FAILED, POSTPONED, OMITTED)
    print("\nphase" + "".join(f"{state:>10}" for state in states))
    for phase in sorted({entry["phase"] for entry in entries}):
        counts = Counter(e["state"] for e in entries if e["phase"] == phase)
        cells = "".join(f"{counts[state] or '-':>10}" for state in states)
        print(f"{phase:<5}{cells}  {PHASES[phase]}")
    counts = Counter(entry["state"] for entry in entries)
    print("all  " + "".join(f"{counts[state] or '-':>10}" for state in states))

    _print_items(entries, FAILED, "Failed:")
    _print_items(entries, POSTPONED, "Postponed:")
    _print_items(entries, OMITTED, "Omitted:")
    outside = [
        e for e in entries if (e["reference"] or "").startswith("outside the tolerance")
    ]
    if outside:
        print("\nDifferent from the reference:")
        for entry in outside:
            print(f"  {entry['name']}: {entry['reference']}")
    if counts[WAITING]:
        # Expected at the last change, which is the start of the current run.
        expected = queue["expected_s"]
        print(f"\nRemaining: {format_hours(expected)}, without waiting for the GPU")
        if active:
            end = datetime.fromisoformat(queue["updated"])
            end += timedelta(seconds=sum(expected.values()))
            print(f"Expected end: {max(end, datetime.now()):%Y-%m-%d %H:%M}")
    return 0
