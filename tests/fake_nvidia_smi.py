#!/usr/bin/env python3
"""Stand-in for ``nvidia-smi -q -x`` that lists the containers of fake_docker.py.

A file ``foreign`` in the state directory stands for the computation of somebody else.
"""

import sys

from fake_docker import STATE, running
from smi import process, smi_xml


def main() -> int:
    if (STATE / "no_gpu").exists():
        print("NVIDIA-SMI has failed", file=sys.stderr)
        return 9
    processes = [process(900)]
    for pid in running().values():
        processes.append(process(pid, "C", "python", "1500 MiB"))
    if (STATE / "foreign").exists():
        processes.append(process(1, "C", "/home/somebody/bin/python", "5796 MiB"))
    print(smi_xml(*processes))
    return 0


if __name__ == "__main__":
    sys.exit(main())
