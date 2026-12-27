"""Tests of the comparison with the reference results."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from tools.compare_results import (
    CONFIG,
    compare_run,
    errors_from_metrics,
    find_runs,
    main,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
TOLERANCES = yaml.safe_load(CONFIG.read_text())["tolerances"]
METRICS = {
    "auroc": 0.99,
    "average_precision": 0.98,
    "precision": 0.9,
    "recall": 0.9,
    "threshold": 20.0,
    "n_test_ok": 20,
    "n_test_nok": 10,
}


def _write(root, model="patchcore", seed=42, config=None, predictions=None, **changes):
    run_dir = root / "bottle" / model / "mode=baseline" / "n_train=5" / f"seed={seed}"
    run_dir.mkdir(parents=True)
    data = {"metrics": {**METRICS, **changes}, "config": config or {"n_train": 5}}
    (run_dir / "results.json").write_text(json.dumps(data))
    if predictions:
        rows = "\n".join(f"a.png,0.5,{label},{pred}" for label, pred in predictions)
        text = "image_path,score,label,prediction\n" + rows
        (run_dir / "predictions.csv").write_text(text)


def _compare(tmp_path, *args):
    return main(
        ["--reference", str(tmp_path / "old"), "--new", str(tmp_path / "new"), *args]
    )


def test_every_model_has_tolerances():
    assert set(TOLERANCES) == {
        path.name for path in (REPO_ROOT / "models").iterdir() if path.is_dir()
    }


def test_identical_results(tmp_path, capsys):
    _write(tmp_path / "old")
    _write(tmp_path / "new")
    assert _compare(tmp_path) == 0
    assert "1 runs compared, 0 outside" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"auroc": 0.9906}, "AUROC"),
        ({"average_precision": 0.9794}, "AU-PR"),
        ({"recall": 0.8, "precision": 0.8889}, "FN"),
        ({"precision": 0.8182}, "FP"),
        ({"threshold": 20.03}, "threshold"),
        ({"auroc": float("nan")}, "AUROC"),
        ({"config": {"n_train": 6}}, "configuration"),
    ],
)
def test_difference_is_reported_and_fails(tmp_path, capsys, change, problem):
    _write(tmp_path / "old")
    _write(tmp_path / "new", **change)
    assert _compare(tmp_path) == 1
    line = next(
        line for line in capsys.readouterr().out.splitlines() if "DIFFERENT" in line
    )
    assert line.endswith(f"DIFFERENT: {problem}")


def test_difference_within_the_tolerance_is_still_shown(tmp_path, capsys):
    _write(tmp_path / "old", model="rd_plus_plus")
    _write(tmp_path / "new", model="rd_plus_plus", auroc=0.985, threshold=21.0)
    assert _compare(tmp_path) == 0
    output = capsys.readouterr().out
    assert "0.9850 (-0.0050)" in output
    assert "21.0000 (+5.00%)" in output


@pytest.mark.parametrize(
    ("old", "reason"),
    [(None, "changed implementation"), ("official", "no tolerance")],
)
def test_simplenet_is_shown_but_not_judged(tmp_path, capsys, old, reason):
    """Its reference results come from another implementation."""
    old_config = {"implementation": old} if old else {"epochs": 200}
    _write(tmp_path / "old", model="simplenet", config=old_config, threshold=0.0)
    new_config = {"implementation": "official"}
    _write(tmp_path / "new", model="simplenet", config=new_config, auroc=0.4)
    assert _compare(tmp_path) == 0
    output = capsys.readouterr().out
    assert "0.4000 (-0.5900)" in output
    assert f"not judged: {reason}" in output
    assert "1 runs compared, 0 outside the tolerance, 1 not judged." in output


def test_predictions_are_preferred_to_derived_errors(tmp_path, capsys):
    _write(tmp_path / "old", predictions=[(1, 0), (0, 1), (0, 1), (1, 1)])
    _write(tmp_path / "new", predictions=[(1, 0), (1, 0), (0, 1), (1, 1)])
    assert _compare(tmp_path) == 1
    output = capsys.readouterr().out
    assert "2 (+1)" in output and "1 (-1)" in output


def test_ambiguous_errors_are_not_hidden(tmp_path, capsys):
    # Without any true positive the precision is 0 for every number of FP.
    _write(tmp_path / "old", recall=0.0, precision=0.0)
    _write(tmp_path / "new", recall=0.0, precision=0.0)
    assert _compare(tmp_path) == 1
    assert "FP cannot be verified" in capsys.readouterr().out


@pytest.mark.parametrize(("n_ok", "n_nok"), [(20, 63), (100, 100), (104, 781)])
def test_errors_are_derived_correctly(n_ok, n_nok):
    for fn in range(0, n_nok, 7):
        for fp in range(0, n_ok + 1, 5):
            tp = n_nok - fn
            metrics = {
                "n_test_ok": n_ok,
                "n_test_nok": n_nok,
                "recall": round(tp / n_nok, 4),
                "precision": round(tp / (tp + fp), 4),
            }
            derived = errors_from_metrics(metrics)
            assert derived in ((fn, fp), (fn, None))


def test_selection_and_missing_reference(tmp_path, capsys):
    _write(tmp_path / "old")
    _write(tmp_path / "new")
    _write(tmp_path / "new", seed=1337)
    assert _compare(tmp_path) == 0
    assert "No reference for" in capsys.readouterr().out
    assert _compare(tmp_path, "--seed", "1337") == 2
    assert _compare(tmp_path, "--dataset", "wood") == 2


def test_report_is_stored_outside_the_reference(tmp_path):
    _write(tmp_path / "old")
    _write(tmp_path / "new")
    path = tmp_path / "reports" / "comparison.json"
    assert _compare(tmp_path, "--save-json", str(path)) == 0
    assert json.loads(path.read_text())["runs"][0]["problems"] == []
    with pytest.raises(SystemExit):
        _compare(tmp_path, "--save-json", str(REPO_ROOT / "experiments" / "x.json"))


def test_reference_results_are_complete_and_equal_to_themselves():
    runs = find_runs(REPO_ROOT / "experiments")
    assert len(runs) == 183
    from tools.compare_results import read_run

    for (_, model, *_), path in runs.items():
        run = read_run(path)
        problems = compare_run(run, run, TOLERANCES[model])["problems"]
        assert problems in ([], ["FP cannot be verified"])
