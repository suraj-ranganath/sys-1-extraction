"""Explore teacher disagreements on saved development runs, holding student latency fixed."""

import argparse
from copy import deepcopy
from pathlib import Path

from .audit import computed, description
from .effects import paired
from .infer import read_predictions
from .practice import panels
from .score import Scores, compare
from .vendor.evaluate import flatten_leaf_paths, split_path


def swap(rows, student, teacher, group):
    mixed = deepcopy(student)
    changed = 0
    for ex in rows:
        if group not in ("all", "discounts_and_gst", ex.family):
            continue
        for path, value in flatten_leaf_paths(teacher[ex.id]["prediction"]).items():
            if not computed(path):
                continue
            if group == "discounts_and_gst" and not description(ex, path).startswith(
                (
                    "Total saving from renegotiated",
                    "Total GST across all lines",
                    "Saving from discounts agreed",
                )
            ):
                continue
            target = mixed[ex.id]["prediction"]
            *steps, last = split_path(path)
            for key in steps:
                target = target[key]
            changed += int(value != target[last])
            target[last] = value
    return mixed, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("student", type=Path)
    parser.add_argument("teacher", type=Path)
    args = parser.parse_args()
    report = paired(args.student, args.teacher)["dev"]
    rows = panels()["dev"]
    if any(report[key]["valid"] != len(rows) for key in ("base", "trial")):
        raise ValueError("Use fully schema-valid development runs")
    a, b = [
        read_predictions(path / "predictions.jsonl", rows) for path in (args.student, args.teacher)
    ]
    start = Scores.evaluate(rows, a)
    for label in ("all", "email", "statement", "call", "invoice", "discounts_and_gst"):
        mixed, edits = swap(rows, a, b, label)
        result = compare(start, Scores.evaluate(rows, mixed))["practice"]["event_proxy"]
        print(label, edits, [round(float(x), 4) for x in (result["delta"], *result["interval95"])])


if __name__ == "__main__":
    main()
