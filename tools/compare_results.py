#!/usr/bin/env python3
"""
Compare new results with the reference results run by run.

    python tools/compare_results.py                              # all new runs
    python tools/compare_results.py --dataset bottle --seed 42
    python tools/compare_results.py --reference experiments_v2_repeat/run1 \\
        --new experiments_v2_repeat/run2                         # repeatability

AUROC, AU-PR, FN, FP and the threshold are compared with the tolerances in
benchmark/config.yaml. The tolerances only mark differences; every difference is
printed. Exit code: 0 all judged runs within tolerance, 1 at least one difference
or unverifiable value, 2 nothing to compare.

A model without tolerances is shown but not judged. This is the case for SimpleNet:
its reference results come from another implementation.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from benchmark.files import read_json

CONFIG = REPO_ROOT / "benchmark" / "config.yaml"
PATTERN = "*/*/mode=*/n_train=*/seed=*/results.json"

# Column title, key and tolerance group of every compared value
VALUES = (
    ("AUROC", "auroc", "ranking"),
    ("AU-PR", "average_precision", "ranking"),
    ("FN", "fn", "errors"),
    ("FP", "fp", "errors"),
    ("threshold", "threshold", "threshold"),
)

RunKey = Tuple[str, str, str, int, int]  # dataset, model, mode, n_train, seed


def find_runs(root: Path) -> Dict[RunKey, Path]:
    """Map dataset, model, mode, training size and seed to results.json."""
    runs = {}
    for path in root.glob(PATTERN):
        dataset, model, mode, n_train, seed = path.relative_to(root).parts[:5]
        size, number = int(n_train.split("=")[1]), int(seed.split("=")[1])
        runs[(dataset, model, mode.split("=")[1], size, number)] = path
    return runs


def errors_from_predictions(path: Path) -> Tuple[int, int]:
    """Count false negatives and false positives in predictions.csv."""
    with open(path, newline="") as f:
        rows = [(int(r["label"]), int(r["prediction"])) for r in csv.DictReader(f)]
    return rows.count((1, 0)), rows.count((0, 1))


def errors_from_metrics(
    metrics: Dict[str, Any],
) -> Tuple[Optional[int], Optional[int]]:
    """Derive FN and FP from the rounded precision and recall.

    The reference results have no predictions.csv in the repository. A value is
    ``None`` if several counts would give the same rounded metrics.
    """
    n_ok, n_nok = metrics["n_test_ok"], metrics["n_test_nok"]
    hits = [t for t in range(n_nok + 1) if round(t / n_nok, 4) == metrics["recall"]]
    if len(hits) != 1:
        return None, None
    tp = hits[0]
    false_alarms = [
        fp
        for fp in range(n_ok + 1)
        if round(tp / (tp + fp) if tp + fp else 0.0, 4) == metrics["precision"]
    ]
    fp = false_alarms[0] if len(false_alarms) == 1 else None
    return n_nok - tp, fp


def read_run(path: Path) -> Dict[str, Any]:
    """Read the compared values and the configuration of a run."""
    data = read_json(path)
    metrics = data["metrics"]
    predictions = path.with_name("predictions.csv")
    if predictions.exists():
        fn, fp = errors_from_predictions(predictions)
    else:
        fn, fp = errors_from_metrics(metrics)
    return {**metrics, "fn": fn, "fp": fp, "config": data["config"]}


def compare_run(
    reference: Dict[str, Any],
    new: Dict[str, Any],
    tolerance: Optional[Dict[str, float]],
) -> Dict[str, Any]:
    """Compare two runs; ``problems`` lists everything outside the tolerance.

    Without a tolerance, ``not_judged`` contains the reason and ``problems`` is empty.
    """
    result: Dict[str, Any] = {"values": {}, "problems": [], "not_judged": None}
    for title, key, group in VALUES:
        old_value, new_value = reference[key], new[key]
        difference = None
        if old_value is None or new_value is None:
            result["problems"].append(f"{title} cannot be verified")
        else:
            difference = new_value - old_value
            if group == "threshold":
                difference /= abs(old_value) or float("nan")
            # The stored metrics are rounded; ignore binary rounding noise only.
            if tolerance and not round(abs(difference), 9) <= tolerance[group]:
                result["problems"].append(title)
        result["values"][key] = {
            "reference": old_value,
            "new": new_value,
            "difference": difference,
        }
    if reference["config"] != new["config"]:
        result["problems"].append("configuration")
    if tolerance is None:
        versions = {run["config"].get("implementation") for run in (reference, new)}
        changed = len(versions) > 1
        result["not_judged"] = "changed implementation" if changed else "no tolerance"
        result["problems"] = []
    return result


def _format(key: str, value: Dict[str, Any]) -> str:
    new, difference = value["new"], value["difference"]
    if difference is None:
        return f"{'?' if new is None else new} (?)"
    if key in ("fn", "fp"):
        return f"{new} ({difference:+d})"
    if key == "threshold":
        return f"{new:.4f} ({100 * difference:+.2f}%)"
    return f"{new:.4f} ({difference:+.4f})"


def format_table(rows: List[Dict[str, Any]]) -> str:
    """Format one line per run: new value and difference from the reference."""
    header = ["dataset", "model", "n_train", "seed", *(v[0] for v in VALUES), "result"]
    lines = [header]
    for row in rows:
        dataset, model, _, n_train, seed = row["run"]
        cells = [_format(key, row["values"][key]) for _, key, _ in VALUES]
        status = "DIFFERENT: " + ", ".join(row["problems"]) if row["problems"] else "ok"
        if row["not_judged"]:
            status = f"not judged: {row['not_judged']}"
        lines.append([dataset, model, str(n_train), str(seed), *cells, status])
    widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip()
        for line in lines
    )


def _shown(root: Path) -> str:
    """Return a path without the directories above the repository."""
    root = root.resolve()
    inside = root.is_relative_to(REPO_ROOT)
    return root.relative_to(REPO_ROOT).as_posix() if inside else root.name


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare results with a reference")
    parser.add_argument("--reference", type=Path, default=Path("experiments"))
    parser.add_argument("--new", type=Path, default=Path("experiments_v2"))
    parser.add_argument("--dataset", nargs="+")
    parser.add_argument("--model", nargs="+")
    parser.add_argument("--seed", type=int, nargs="+")
    parser.add_argument("--save-json", type=Path, help="also store the comparison")
    args = parser.parse_args(argv)

    if args.save_json:
        protected = (REPO_ROOT / "experiments").resolve()
        if protected in args.save_json.resolve().parents:
            parser.error("experiments/ holds reference data, choose another path")

    tolerances = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["tolerances"]
    reference_runs, new_runs = find_runs(args.reference), find_runs(args.new)

    def selected(run: RunKey) -> bool:
        dataset, model, _, _, seed = run
        return (
            (not args.dataset or dataset in args.dataset)
            and (not args.model or model in args.model)
            and (not args.seed or seed in args.seed)
        )

    selected_runs = sorted(filter(selected, new_runs))
    rows = []
    for run in selected_runs:
        if run in reference_runs:
            reference, new = read_run(reference_runs[run]), read_run(new_runs[run])
            rows.append({"run": run, **compare_run(reference, new, tolerances[run[1]])})
        else:
            print(f"No reference for {run}")
    if not rows:
        print(f"Nothing to compare in {args.new} and {args.reference}")
        return 2

    print(f"New: {args.new}   reference: {args.reference}")
    print("Values: new result (difference from the reference)\n")
    print(format_table(rows))
    problems = sum(bool(row["problems"]) for row in rows)
    not_judged = sum(bool(row["not_judged"]) for row in rows)
    print(
        f"\n{len(rows)} runs compared, {problems} outside the tolerance, "
        f"{not_judged} not judged."
    )
    print("Tolerances (ranking: AUROC and AU-PR, errors: FN and FP, threshold):")
    for model in sorted({row["run"][1] for row in rows}):
        print(f"  {model}: {tolerances[model] or 'none, differences are only shown'}")
    if args.save_json:
        args.save_json.parent.mkdir(parents=True, exist_ok=True)
        roots = {"reference": _shown(args.reference), "new": _shown(args.new)}
        report = {**roots, "runs": rows}
        args.save_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
