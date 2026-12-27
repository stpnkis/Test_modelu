#!/usr/bin/env python3
"""
Check that the SimpleNet tests notice typical errors.

Copies the code to a temporary directory, introduces one error at a time and runs
``tests/test_simplenet_official.py`` there. The working tree is not changed. Exit
code 1 if the tests pass in spite of an error.

    python tools/simplenet_mutation_check.py
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE = Path("models/simplenet/src")
COPIED = ("models/simplenet", "shared", "tests", "third_party", "pyproject.toml")

# Name, file, original code, wrong code
MUTATIONS = (
    (
        "sign of the score reversed",
        SOURCE / "model.py",
        "return -output.reshape(len(images), -1)",
        "return output.reshape(len(images), -1)",
    ),
    (
        "3 x 3 neighbourhood left out",
        SOURCE / "model.py",
        "return unfolded.reshape(batch, channels * size**2, height, width)",
        "return features",
    ),
    (
        "binary cross-entropy instead of the truncated L1 loss",
        SOURCE / "train.py",
        "return (margin - normal).clamp(min=0).mean() + "
        "(margin + noisy).clamp(min=0).mean()",
        "bce = torch.nn.functional.binary_cross_entropy_with_logits; "
        "return bce(normal, torch.ones_like(normal)) + "
        "bce(noisy, torch.zeros_like(noisy))",
    ),
)


def start(root: Path, file: Path, original: str, wrong: str) -> subprocess.Popen:
    """Copy the code to ``root``, introduce the error and start the tests."""
    for name in COPIED:
        source, target = REPO_ROOT / name, root / name
        if source.is_dir():
            ignore = shutil.ignore_patterns("__pycache__")
            shutil.copytree(source, target, ignore=ignore)
        else:
            shutil.copy(source, target)
    code = (root / file).read_text(encoding="utf-8")
    if code.count(original) != 1:
        raise RuntimeError(f"Code to change not found exactly once in {file}")
    (root / file).write_text(code.replace(original, wrong), encoding="utf-8")
    test = "tests/test_simplenet_official.py"
    command = [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider"]
    return subprocess.Popen(
        [*command, f"--basetemp={root / 'tmp'}", test],
        cwd=root,
        env={"OMP_NUM_THREADS": "2", **os.environ},
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )


def main() -> int:
    unnoticed = 0
    with tempfile.TemporaryDirectory() as directory:
        started = [
            (name, start(Path(directory) / str(i), *mutation))
            for i, (name, *mutation) in enumerate(MUTATIONS)
        ]
        for name, process in started:
            output = process.communicate()[0]
            failed = re.findall(r"^FAILED \S+::(\S+)", output, re.M)
            noticed = process.returncode == 1 and bool(failed)
            unnoticed += not noticed
            print(f"\n{name}: {'noticed' if noticed else 'NOT NOTICED'}")
            for test in failed:
                print(f"  failed: {test}")
            for text, value, limit in re.findall(
                r"\[measured\] (.*?): (\S+) \(limit (\S+)\)", output
            ):
                if not float(value) <= float(limit):
                    print(f"  measured: {text}: {value} (limit {limit})")
            if not noticed:
                print(output[-1500:])
    print(f"\n{len(MUTATIONS)} errors introduced, {unnoticed} not noticed.")
    return 1 if unnoticed else 0


if __name__ == "__main__":
    sys.exit(main())
