"""Score synthetic transfer separately from organizer practice and timing claims."""

import argparse
import json
from collections import Counter
from pathlib import Path

from jsonschema import Draft7Validator

from .payroll import probe
from .selective import outputs
from .vendor.evaluate import flatten_leaf_paths


def evaluate(folder, checkpoint):
    rows = list(probe())
    data = outputs(folder, rows, checkpoint)
    results = {k: Counter() for k in ("total", "comparison", "vertical")}
    for row in rows:
        obj, finish, tokens = data[row["case_seed"]]
        chat = row["messages"]
        schema = json.loads(
            chat[1]["content"].split("matching this schema:\n")[1].split("\n\nReturn ONLY")[0]
        )
        gold = flatten_leaf_paths(json.loads(chat[-1]["content"]))
        valid = Draft7Validator(schema).is_valid(obj)
        actual = flatten_leaf_paths(obj) if valid else {}
        stats = Counter(
            records=1, valid=int(valid), truncated=int(finish == "length"), tokens=tokens
        )
        for path, value in gold.items():
            hit = int(path in actual and value == actual[path])
            kind = (
                "calculated"
                if path.lower().replace("_", "").startswith(("analysis", "computedfigures"))
                else "direct"
            )
            stats[kind + "_hits"] += hit
            stats[kind + "_total"] += 1
        stats["all_correct"] = int(valid and actual == gold)
        for key in ("total", row["layout"]):
            results[key].update(stats)
    return {k: dict(v) for k, v in results.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder, args.checkpoint), indent=2))
