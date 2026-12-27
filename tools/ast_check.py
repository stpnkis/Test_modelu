#!/usr/bin/env python3
"""
Prove that the computation code still matches the reference commit.

Every tracked Python file of the reference commit that takes part in a run is
parsed, docstrings are removed, and the syntax trees are compared symbol by
symbol. Comments and formatting never reach the syntax tree, so any reported
difference is a change of code.

Each difference must be listed in ``tools/ast_approved.json`` with a reason, a
digest of the reviewed code and one of these rules:

    append_only  the old statements are an unchanged prefix of the new ones
    insert_only  the old statements are all present, unchanged, in order
    changed      reviewed change of existing code
    added        new symbol
    removed      symbol deleted (no digest)

Usage:
    python tools/ast_check.py             # summary, exit code 1 on a problem
    python tools/ast_check.py --diff      # also print every difference
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
REFERENCE_COMMIT = "60789545d65cfc14fedf7bcc4e612bedb6d870ad"
APPROVED_FILE = REPO_ROOT / "tools" / "ast_approved.json"

# Everything that runs inside a model container or selects images.
CHECKED_DIRS = ("shared/", "models/")

# Files that were moved. The original version is still compared at its new place.
MOVED = {
    "models/patchcore/src/train.py": "archive/models/patchcore/train.py",
    "models/simplenet/src/run_benchmark.py": "archive/simplenet_custom/run_benchmark.py",  # noqa: E501
    "models/simplenet/src/train.py": "archive/simplenet_custom/train.py",
}

# Code that was replaced on purpose, with the document that explains it. It has no
# counterpart in the reference commit; tests/test_simplenet_official.py checks it.
REPLACED = {"models/simplenet/src": "docs/simplenet_implementation.md"}

MODULE = "<module>"


class ReferenceUnavailable(RuntimeError):
    """The reference commit cannot be read from this clone."""


def _canonical(value: object) -> str:
    """Serialize a syntax tree identically on all supported Python versions.

    ``ast.unparse`` quotes f-strings differently in Python 3.12, and new versions
    add empty fields to ``ast.dump``.
    """
    if isinstance(value, ast.AST):
        fields = [
            f"{name}={_canonical(item)}"
            for name, item in ast.iter_fields(value)
            if item is not None and item != []
        ]
        return f"{type(value).__name__}({', '.join(fields)})"
    if isinstance(value, list):
        return f"[{', '.join(_canonical(item) for item in value)}]"
    return repr(value)


@dataclass(frozen=True)
class Difference:
    """One symbol that differs between the reference and the working tree."""

    path: str
    symbol: str
    old: tuple[str, ...]
    new: tuple[str, ...]

    @property
    def key(self) -> str:
        return f"{self.path}::{self.symbol}"

    @property
    def digest(self) -> str:
        tree = ast.parse("\n".join(self.new))
        return hashlib.sha256(_canonical(tree).encode()).hexdigest()[:16]

    def text(self) -> str:
        old = "\n".join(self.old).splitlines()
        new = "\n".join(self.new).splitlines()
        return "\n".join(
            difflib.unified_diff(old, new, "reference", "current", lineterm="", n=1)
        )


def _git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        raise ReferenceUnavailable(result.stderr.strip())
    return result.stdout


def reference_files() -> list[str]:
    """Return the checked Python files of the reference commit."""
    names = _git("ls-tree", "-r", "--name-only", REFERENCE_COMMIT).splitlines()
    return [n for n in names if n.endswith(".py") and n.startswith(CHECKED_DIRS)]


def strip_docstrings(tree: ast.AST) -> ast.AST:
    """Remove module, class and function docstrings in place."""
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            if node.body and ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:] or [ast.Pass()]
    return tree


def symbols(source: str) -> dict[str, tuple[str, ...]]:
    """Map each function, method and class to its normalized statements.

    Module-level statements outside of definitions are collected under
    ``<module>``. The first entry of a function is its signature.
    """
    result: dict[str, tuple[str, ...]] = {}
    module: list[str] = []

    def add_function(node: ast.FunctionDef | ast.AsyncFunctionDef, name: str) -> None:
        body, node.body = node.body, [ast.Pass()]
        result[name] = (ast.unparse(node), *(ast.unparse(s) for s in body))

    for node in strip_docstrings(ast.parse(source)).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add_function(node, node.name)
        elif isinstance(node, ast.ClassDef):
            rest = []
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add_function(item, f"{node.name}.{item.name}")
                else:
                    rest.append(item)
            node.body = rest or [ast.Pass()]
            result[node.name] = (ast.unparse(node),)
        else:
            module.append(ast.unparse(node))
    result[MODULE] = tuple(module)
    return result


def compare_sources(path: str, old: str, new: str) -> list[Difference]:
    """Return all symbols whose code differs between two sources."""
    old_symbols, new_symbols = symbols(old), symbols(new)
    names = list(old_symbols) + [n for n in new_symbols if n not in old_symbols]
    return [
        Difference(path, name, old_symbols.get(name, ()), new_symbols.get(name, ()))
        for name in names
        if old_symbols.get(name) != new_symbols.get(name)
    ]


def _is_subsequence(old: tuple[str, ...], new: tuple[str, ...]) -> bool:
    remaining = iter(new)
    return all(statement in remaining for statement in old)


def rule_violation(diff: Difference, entry: dict[str, str] | None) -> str | None:
    """Return why a difference is not acceptable, or ``None`` if it is."""
    if entry is None:
        return "not approved"
    rule = entry["rule"]
    if rule == "removed":
        return None if not diff.new else "symbol still exists"
    if rule not in ("append_only", "insert_only", "changed", "added"):
        return f"unknown rule {rule!r}"
    if rule == "append_only" and diff.new[: len(diff.old)] != diff.old:
        return "existing statements were modified"
    if rule == "insert_only" and not _is_subsequence(diff.old, diff.new):
        return "existing statements were modified"
    if rule == "added" and diff.old:
        return "symbol existed in the reference"
    if entry.get("digest") != diff.digest:
        return f"code changed after the review (digest is now {diff.digest})"
    return None


def collect_differences() -> tuple[list[str], list[Difference]]:
    """Compare every checked file with the reference commit."""
    differences: list[Difference] = []
    paths = reference_files()
    for path in paths:
        current = REPO_ROOT / MOVED.get(path, path)
        if not current.exists():
            differences.append(Difference(path, "<file>", ("file",), ()))
            continue
        old = _git("show", f"{REFERENCE_COMMIT}:{path}")
        differences += compare_sources(path, old, current.read_text(encoding="utf-8"))
    return paths, differences


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare code with the reference")
    parser.add_argument("--diff", action="store_true", help="print every difference")
    args = parser.parse_args(argv)

    try:
        paths, differences = collect_differences()
    except ReferenceUnavailable as error:
        print(f"Reference commit {REFERENCE_COMMIT[:7]} is not available: {error}")
        return 2
    approved = {}
    if APPROVED_FILE.exists():
        approved = json.loads(APPROVED_FILE.read_text(encoding="utf-8"))

    changed_files = {d.path for d in differences}
    print(f"Reference commit: {REFERENCE_COMMIT}\n")
    print("Files with identical code (docstrings, comments, formatting ignored):")
    for path in paths:
        if path not in changed_files:
            moved = f"  -> {MOVED[path]}" if path in MOVED else ""
            print(f"  = {path}{moved}")

    print("\nReplaced on purpose, not comparable with the reference commit:")
    for directory, document in REPLACED.items():
        for file in sorted((REPO_ROOT / directory).glob("*.py")):
            print(f"  ! {file.relative_to(REPO_ROOT)}  (see {document})")

    problems = 0
    print("\nDifferences:")
    for diff in differences:
        entry = approved.get(diff.key)
        violation = rule_violation(diff, entry)
        problems += violation is not None
        status = "PROBLEM" if violation else "ok"
        rule = entry["rule"] if entry else "-"
        moved = f"  -> {MOVED[diff.path]}" if diff.path in MOVED else ""
        print(f"  [{status}] {diff.key}{moved}  ({rule})")
        print(f"      {violation or entry['reason']}")
        if args.diff:
            print("\n".join(f"      | {line}" for line in diff.text().splitlines()))
    if not differences:
        print("  none")

    stale = sorted(set(approved) - {d.key for d in differences})
    for key in stale:
        print(f"  [PROBLEM] {key}: approved but no longer different")
    problems += len(stale)

    same = len(paths) - len(changed_files)
    print(
        f"\n{len(paths)} files checked, {same} identical, "
        f"{len(differences)} reviewed differences, {problems} problem(s). "
        f"Replaced on purpose: {', '.join(REPLACED)}"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
