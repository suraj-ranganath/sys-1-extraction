"""Measure the value of reconciled computations in saved screen predictions, offline only."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

from .audit import computed, description
from .infer import read_predictions
from .practice import panels
from .reconcile import answers, extract, reconcile
from .score import Scores
from .vendor.evaluate import flatten_leaf_paths, split_path


def substitute(ex, candidate):
    """Use only the OCR, schema and existing output. Decline inconsistent statement totals."""
    if ex.layout != "narration_table" or not isinstance(candidate, dict):
        return candidate, False
    summary, rows = extract(ex.context)
    balances = reconcile(summary, rows)
    if not summary.checks(balances):
        return candidate, False
    ops = answers(summary, rows, balances)
    replacement = deepcopy(candidate)
    for path in flatten_leaf_paths(candidate):
        if not computed(path):
            continue
        label = description(ex, path)
        op = next((k for k in ops if label.startswith(k)), None)
        if op is None:
            continue
        value = ops[op]
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        *parents, last = split_path(path)
        node = replacement
        for parent in parents:
            node = node[parent]
        node[last] = value
    return replacement, True


def replay(folder):
    examples = panels()["screen"]
    preds = read_predictions(folder / "predictions.jsonl", examples)
    edited = deepcopy(preds)
    accepted = 0
    for ex in examples:
        new, ok = substitute(ex, preds[ex.id]["prediction"])
        edited[ex.id]["prediction"] = new
        accepted += int(ok)
    before = Scores.evaluate(examples, preds)
    after = Scores.evaluate(examples, edited)
    result = {
        "run": folder.name,
        "statements_accepted": accepted,
        "proxy_gain_at_fixed_latency": after.aggregate()["event_proxy"]
        - before.aggregate()["event_proxy"],
        "new_perfect_statements": int(
            sum(
                after.metrics[i, -1] - before.metrics[i, -1]
                for i, x in enumerate(examples)
                if x.family == "statement"
            )
        ),
    }
    for label, output in [("before", preds), ("after", edited)]:
        correct = total = 0
        for ex in examples:
            if ex.family != "statement":
                continue
            pred = flatten_leaf_paths(output[ex.id]["prediction"])
            for path, value in flatten_leaf_paths(ex.gold).items():
                if computed(path):
                    total += 1
                    correct += int(path in pred and pred[path] == value)
        result[label] = [correct, total]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    print(json.dumps([replay(folder) for folder in p.parse_args().folders], indent=2))
