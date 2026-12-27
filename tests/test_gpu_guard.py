"""Tests of the GPU check with simulated nvidia-smi output."""

from __future__ import annotations

import pytest

from benchmark.gpu_guard import (
    GpuBusyError,
    GpuMonitor,
    GpuQueryError,
    check_gpu_free,
    parse_smi_xml,
)
from tests.smi import process, smi_xml

DESKTOP = process(900)
OWN = process(100, "C", "python", "4000 MiB")
FOREIGN = process(200, "C", "/home/somebody/env/bin/python train.py", "5796 MiB")


def _sequence(*outputs):
    """Return a query function that yields one output per call."""
    remaining = list(outputs)

    def query():
        item = remaining.pop(0) if len(remaining) > 1 else remaining[0]
        if isinstance(item, Exception):
            raise item
        return parse_smi_xml(item)

    return query


def _monitor(*outputs, own=frozenset({100}), limit=100):
    pids = own if callable(own) else lambda: set(own)
    return GpuMonitor(
        display_limit_mb=limit,
        interval_s=5,
        own_pids=pids,
        query=_sequence(*outputs),
        sleep=lambda seconds: None,
    )


# ── Parsing ──────────────────────────────────────────────────────────────────


def test_parse():
    snapshot = parse_smi_xml(smi_xml(DESKTOP, FOREIGN))
    assert snapshot.driver_version == "580.126.09"
    assert snapshot.memory_used_mb == 350
    desktop, foreign = snapshot.processes
    assert (desktop.pid, desktop.name, desktop.memory_mb) == (900, "Xorg", 22)
    assert desktop.is_display and not foreign.is_display


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("/home/somebody/env/bin/python train.py --user somebody", "python"),
        ("python", "python"),
        ("[Not Found]", "[Not Found]"),
        ("", "unknown"),
    ],
)
def test_only_the_program_name_is_kept(text, name):
    snapshot = parse_smi_xml(smi_xml(process(1, "C", text)))
    assert snapshot.processes[0].name == name


@pytest.mark.parametrize("kind", ["C", "C+G", "N/A", "M+C"])
def test_everything_but_pure_graphics_counts_as_computation(kind):
    assert not parse_smi_xml(smi_xml(process(1, kind))).processes[0].is_display


@pytest.mark.parametrize(
    "text",
    [
        "NVIDIA-SMI has failed",
        "<nvidia_smi_log></nvidia_smi_log>",
        smi_xml().replace("<processes></processes>", "<processes>N/A</processes>"),
        smi_xml().replace("<processes></processes>", ""),
    ],
)
def test_unusable_output_is_an_error(text):
    with pytest.raises(GpuQueryError):
        parse_smi_xml(text)


# ── Check before a run ───────────────────────────────────────────────────────


def _check(*outputs, limit=100):
    return check_gpu_free(limit, _sequence(*outputs), sleep=lambda seconds: None)


def test_start_is_allowed_with_a_small_desktop():
    assert _check(smi_xml(DESKTOP)).processes[0].name == "Xorg"
    assert _check(smi_xml()).processes == ()


def test_start_is_blocked_by_a_foreign_compute_process():
    # The situation of the failed PCB1 run on 17 April 2026.
    with pytest.raises(GpuBusyError, match=r"python \(PID 200, type C, 5796 MiB\)"):
        _check(smi_xml(DESKTOP, FOREIGN))


def test_compute_process_is_blocked_whatever_its_size_and_the_limit():
    tiny = process(200, "C", "python", "1 MiB")
    with pytest.raises(GpuBusyError):
        _check(smi_xml(tiny), limit=10_000)


@pytest.mark.parametrize(
    ("memories", "limit", "allowed"),
    [
        (["100 MiB"], 100, True),
        (["101 MiB"], 100, False),
        (["60 MiB", "60 MiB"], 100, False),  # the limit applies to the sum
        (["60 MiB", "60 MiB"], 200, True),
        (["1 MiB"], 0, False),
        (["N/A"], 100, False),  # unknown memory is not assumed to be small
    ],
)
def test_display_limit(memories, limit, allowed):
    output = smi_xml(*(process(900 + i, memory=m) for i, m in enumerate(memories)))
    if allowed:
        _check(output, limit=limit)
    else:
        with pytest.raises(GpuBusyError, match="graphics processes use"):
            _check(output, limit=limit)


def test_process_that_is_just_ending_does_not_block_the_start():
    _check(smi_xml(FOREIGN), smi_xml(DESKTOP))


# ── Monitoring ───────────────────────────────────────────────────────────────


def test_own_container_is_not_foreign():
    monitor = _monitor(smi_xml(OWN, DESKTOP))
    monitor.sample()
    monitor.sample()
    report = monitor.report()
    assert report["exclusive"] is True
    assert report["own_max_memory_mb"] == 4000
    assert report["n_samples"] == 2
    assert report["other_processes"] == [
        {"name": "Xorg", "type": "G", "max_memory_mb": 22, "n_samples": 2}
    ]


def test_foreign_compute_process_stops_the_run_and_is_recorded():
    monitor = _monitor(smi_xml(OWN), smi_xml(OWN, FOREIGN))
    monitor.sample()
    with pytest.raises(GpuBusyError, match="PID 200"):
        monitor.sample()
    report = monitor.report()
    assert report["exclusive"] is False
    assert report["foreign_compute_process"] is True
    assert report["other_processes"][0]["name"] == "python"
    assert "somebody" not in str(report)


def test_new_process_of_the_own_container_is_not_foreign():
    pids = iter([{100}, {100, 101}])
    worker = process(101, "C", "python", "500 MiB")
    monitor = _monitor(smi_xml(OWN, worker), own=lambda: next(pids))
    monitor.sample()
    assert monitor.report()["exclusive"] is True
    assert monitor.report()["own_max_memory_mb"] == 4500


def test_ended_container_process_is_still_known():
    pids = iter([{100}, set()])
    monitor = _monitor(smi_xml(OWN), own=lambda: next(pids))
    monitor.sample()
    monitor.sample()
    assert monitor.report()["exclusive"] is True


def test_short_foreign_process_is_recorded_without_stopping():
    monitor = _monitor(smi_xml(OWN, FOREIGN), smi_xml(OWN))
    monitor.sample()
    assert monitor.report()["exclusive"] is False


def test_growing_desktop_is_recorded_without_stopping():
    monitor = _monitor(smi_xml(OWN, process(900, memory="500 MiB")))
    monitor.sample()
    report = monitor.report()
    assert report["exclusive"] is False
    assert report["display_limit_exceeded"] is True
    assert report["foreign_compute_process"] is False


def test_failed_samples_make_the_result_unknown():
    monitor = _monitor(smi_xml(OWN), GpuQueryError("timeout"), smi_xml(OWN))
    for _ in range(3):
        monitor.sample()
    report = monitor.report()
    assert report["exclusive"] is None
    assert (report["n_samples"], report["n_failed_samples"]) == (2, 1)
    assert _monitor(smi_xml()).report()["exclusive"] is None  # never sampled
