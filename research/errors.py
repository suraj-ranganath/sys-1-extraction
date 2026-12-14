"""Aggregate exactness and single remaining errors on the frozen dev panel."""

import argparse
import json
from collections import Counter
from pathlib import Path

from sys1.audit import description
from sys1.effects import paired
from sys1.infer import read_predictions
from sys1.practice import panels
from sys1.score import Scores
from sys1.vendor.evaluate import canonical_json, flatten_leaf_paths

BASE = Path("runs/arith-v2-iid-dev-schema")


def errors(gold, result):
    target, actual = map(flatten_leaf_paths, (gold, result))
    keys = set(target) | set(actual)
    return {
        p
        for p in keys
        if p not in actual
        or p not in target
        or canonical_json(actual[p]) != canonical_json(target[p])
    }


def exact(path):
    rows = panels()["dev"]
    predictions = read_predictions(path / "predictions.jsonl", rows)
    scores = Scores.evaluate(rows, predictions)
    totals = Counter()
    by_family = {}
    single = Counter()
    close = Counter()
    for i, row in enumerate(rows):
        pred = predictions[row.id]["prediction"]
        family = by_family.setdefault(row.family, Counter())
        counts = Counter(records=1)
        if scores.metrics[i, -1]:
            counts["exact"] += 1
        elif not scores.metrics[i, 2]:
            counts["invalid"] += 1
        else:
            wrong = errors(row.gold, pred)
            counts[f"errors_{min(len(wrong), 3)}"] += 1
            if 0 < len(wrong) <= 2 and row.modality != "audio":
                gold, actual = map(flatten_leaf_paths, (row.gold, pred))
                for key in wrong:
                    if key not in gold:
                        issue = "extra path"
                    elif key not in actual:
                        issue = "missing path"
                    elif gold[key] == actual[key]:
                        issue = "number representation or type"
                    else:
                        issue = "value"
                    desc = description(row, key) if key in gold else "additional property"
                    label = f"{row.family} / {issue} / {desc}"
                    close[label] += 1
                    if len(wrong) == 1:
                        single[label] += 1
        family.update(counts)
        totals.update(counts)
    return {
        "name": path.name,
        "counts": totals,
        "families": by_family,
        "single_error": single,
        "one_or_two": dict(close.most_common()),
        "metrics": {k: round(float(v), 5) for k, v in scores.aggregate().items()},
    }


def analyze(path):
    result = exact(path)
    if path != BASE:
        report = paired(BASE, path)
        for panel in ("dev", "extension"):
            part = report[panel]
            result[panel] = {
                key: part[key]
                for key in (
                    "trial",
                    "delta_95",
                    "proxy_contributions",
                    "perfect_gained",
                    "perfect_lost",
                )
            }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, default=[BASE])
    print(json.dumps([analyze(path) for path in parser.parse_args().runs], indent=2))
