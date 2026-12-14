"""Targeted leaf tallies for a scored run. Meetings are left out.

Counts gold nulls answered null, values answered null, exact text and image documents, and
hits per kind of computed field, so a null-discipline stage can be read without its noise.
"""

import argparse
from collections import Counter
from pathlib import Path

from .infer import read_predictions
from .practice import panels
from .vendor.evaluate import flatten_leaf_paths

# First match wins. The phrases are fragments of the benchmark's field descriptions.
KINDS = [
    ("sum of the final quantities", "unit sums"),
    ("sum of the quantities", "unit sums"),
    ("value of the final order", "order value"),
    ("delivery date finally agreed", "agreed date"),
    ("days from", "day counts"),
    ("number of items", "item counts"),
    ("0 if none", "zero if none"),
]
NAMES = list(dict.fromkeys(name for _, name in KINDS))


def described(schema, prefix=""):
    out = {}
    for key, value in schema.get("properties", {}).items():
        out[prefix + key] = value.get("description", "")
        if "properties" in value:
            out.update(described(value, prefix + key + "."))
    return out


def tally(rows, predictions):
    """Counter with (name, "hit") and (name, "all") entries plus "exact" and "wrong nulls"."""
    out = Counter()
    for x in rows:
        if x.family == "meeting":
            continue
        gold = flatten_leaf_paths(x.gold)
        answer = predictions[x.id]["prediction"]
        got = flatten_leaf_paths(answer) if isinstance(answer, dict) else {}
        text = described(x.schema)
        out["exact"] += x.modality != "audio" and got == gold
        for path, value in gold.items():
            if value is None:
                out["gold nulls", "all"] += 1
                out["gold nulls", "hit"] += path in got and got[path] is None
                continue
            out["wrong nulls"] += path in got and got[path] is None
            for phrase, name in KINDS:
                if phrase in text.get(path, "").lower():
                    out[name, "all"] += 1
                    out[name, "hit"] += got.get(path) == value
                    break
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--panel", default="dev", choices=["dev", "screen"])
    args = parser.parse_args()
    rows = panels()[args.panel]
    names = ["gold nulls", *NAMES]
    print("run | " + " | ".join(names) + " | wrong nulls | exact")
    for run in args.runs:
        t = tally(rows, read_predictions(run / "predictions.jsonl", rows))
        cells = [f"{t[n, 'hit']}/{t[n, 'all']}" for n in names]
        print(f"{run.name} | " + " | ".join(cells) + f" | {t['wrong nulls']} | {t['exact']}")


if __name__ == "__main__":
    main()
