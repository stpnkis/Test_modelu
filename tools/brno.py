#!/usr/bin/env python3
"""
Unattended benchmark on the computer in Brno.

    python tools/brno.py preflight --original "$OLD" --mvtec "$MVTEC"
    python tools/brno.py smoke
    python tools/brno.py run
    python tools/brno.py status

preflight  checks everything that can stop the benchmark and fills the cache of weights;
           trains nothing
smoke      up to 15 minutes: four short real runs, compared with the reference results
run        the whole plan. Refuses to start before both checks have passed for the
           current code. After an interruption, the same command continues.
status     shows progress, problems and the remaining time; only reads

The procedure is described in docs/BRNO_RUNBOOK.md. Exit code: 0 success, 1 finished
with problems, 2 not started or stopped, 130 stopped by a signal.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.containers import StopRequested, handle_stop_signals
from tools.unattended.common import NotReadyError, exclusive
from tools.unattended.plan import FIRST_OPTIONAL_PHASE, PHASES
from tools.unattended.preflight import preflight
from tools.unattended.queue import run
from tools.unattended.smoke import smoke
from tools.unattended.status import status


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unattended benchmark",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("preflight")
    command.add_argument(
        "--original", type=Path, required=True, help="checkout of the first benchmark"
    )
    command.add_argument(
        "--mvtec", type=Path, required=True, help="MVTec AD in its original structure"
    )
    command.add_argument(
        "--gpu-display-limit-mb",
        type=float,
        help="GPU memory allowed for graphics processes; also used by smoke and run",
    )
    commands.add_parser("smoke")
    command = commands.add_parser("run")
    command.add_argument(
        "--until",
        type=int,
        choices=range(FIRST_OPTIONAL_PHASE - 1, max(PHASES) + 1),
        default=max(PHASES),
        help="last phase; phases 1 to 3 cannot be left out",
    )
    commands.add_parser("status")
    return parser


def main(argv: List[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "status":
        return status()
    handle_stop_signals()
    try:
        with exclusive():
            if args.command == "preflight":
                return preflight(args.original, args.mvtec, args.gpu_display_limit_mb)
            return smoke() if args.command == "smoke" else run(args.until)
    except NotReadyError as error:
        print(f"NOT STARTED: {error}", file=sys.stderr)
        return 2
    except StopRequested as error:
        print(f"Stopped by {error}", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
