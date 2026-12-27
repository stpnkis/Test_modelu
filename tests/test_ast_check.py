"""Tests for tools/ast_check.py and the proof it provides for this repository."""

from __future__ import annotations

import pytest

from tools import ast_check

OLD = '''
"""Module docstring."""
import a

def main():
    """Doc."""
    x = 1  # comment
    return x

class K:
    """Doc."""
    flag = True
    def method(self):
        return 1
'''


def _diffs(new: str) -> dict[str, ast_check.Difference]:
    return {d.symbol: d for d in ast_check.compare_sources("f.py", OLD, new)}


def test_docstrings_comments_and_formatting_are_ignored():
    new = OLD.replace('"""Doc."""', '"""Other text."""').replace("  # comment", "")
    new = new.replace("import a", "import   a").replace("x = 1", "x = (1)")
    assert _diffs(new) == {}


def test_changed_constant_is_reported():
    assert set(_diffs(OLD.replace("x = 1", "x = 2"))) == {"main"}


def test_changed_method_is_reported():
    diffs = _diffs(OLD.replace("return 1", "return 2"))
    assert set(diffs) == {"K.method"}


def test_unapproved_difference_is_a_violation():
    diff = _diffs(OLD.replace("x = 1", "x = 2"))["main"]
    assert ast_check.rule_violation(diff, None) == "not approved"


@pytest.mark.parametrize(
    ("new", "rule", "accepted"),
    [
        (OLD.replace("return x", "return x\n    y = 2"), "append_only", True),
        (OLD.replace("x = 1", "y = 2\n    x = 1"), "append_only", False),
        (OLD.replace("x = 1", "y = 2\n    x = 1"), "insert_only", True),
        (OLD.replace("x = 1", "x = 2"), "insert_only", False),
        (OLD.replace("x = 1", "x = 2"), "changed", True),
        (OLD.replace("x = 1", "x = 2"), "added", False),
        (OLD.replace("x = 1", "x = 2"), "removed", False),
    ],
)
def test_rules(new, rule, accepted):
    diff = _diffs(new)["main"]
    entry = {"rule": rule, "reason": "test", "digest": diff.digest}
    assert (ast_check.rule_violation(diff, entry) is None) is accepted


def test_digest_pins_the_reviewed_code():
    diff = _diffs(OLD.replace("x = 1", "x = 2"))["main"]
    entry = {"rule": "changed", "reason": "test", "digest": "0" * 16}
    assert "after the review" in ast_check.rule_violation(diff, entry)


def test_digest_does_not_depend_on_quoting():
    code = "raise ValueError(f\"{d['a']}: {n!r}\")"
    first = ast_check.Difference("f.py", "main", (), (code,))
    second = ast_check.Difference("f.py", "main", (), (code.replace('"', '"""'),))
    assert first.digest == second.digest
    # Pinned, so a Python version with another result is noticed.
    assert first.digest == "4a5e6df82d5a53df"


def test_replaced_code_is_declared_and_its_original_is_kept():
    for directory in ast_check.REPLACED:
        moved = [new for old, new in ast_check.MOVED.items() if directory in old]
        assert moved and all((ast_check.REPO_ROOT / path).exists() for path in moved)


def test_repository_matches_the_reference_commit(capsys):
    """Every difference from the original computation code must be reviewed.

    SimpleNet was replaced; its original version is checked in ``archive/``.
    """
    exit_code = ast_check.main([])
    output = capsys.readouterr().out
    if exit_code == 2:
        pytest.skip("reference commit is not available in this clone")
    assert exit_code == 0, output
