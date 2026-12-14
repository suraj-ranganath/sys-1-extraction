"""Compare complete panels. All counterfactual changes happen on copies, offline."""

import argparse
import json
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np

from .audit import computed, description
from .infer import read_predictions
from .practice import REV, panels
from .score import METRICS, REFERENCE, Scores, compare, record
from .vendor.evaluate import canonical_json, flatten_leaf_paths, split_path


def repair_gains(scores, predictions):
    """Oracle edits to present leaves. Invalid records have a separate full-replacement bound."""
    actions = defaultdict(lambda: defaultdict(list))
    mismatches = Counter()
    distance = defaultdict(Counter)
    by_group = defaultdict(Counter)
    by_operation = defaultdict(Counter)
    for i, ex in enumerate(scores.rows):
        if not scores.metrics[i, 2]:
            actions["invalid → gold (upper bound)"][i] = []
            distance[ex.family]["invalid"] += 1
            continue
        pred = predictions[ex.id]["prediction"]
        observed = flatten_leaf_paths(pred)
        gold = flatten_leaf_paths(ex.gold)
        # Count exact leaf edits only when a replacement could restore strict equality.
        if set(observed) == set(gold):
            edits = sum(canonical_json(observed[p]) != canonical_json(v) for p, v in gold.items())
            distance[ex.family][str(edits)] += 1
        else:
            distance[ex.family]["shape"] += 1
        for path, expected in gold.items():
            kind = "computed" if computed(path) else "other"
            label = f"{ex.family}/{description(ex, path)}"
            for counts in (by_group[f"{ex.family}/{kind}"], by_operation[label]):
                counts["total"] += 1
                counts["exact"] += int(path in observed and observed[path] == expected)
            if path not in observed:
                mismatches["missing_leaf"] += 1
                continue
            value = observed[path]
            if canonical_json(value) == canonical_json(expected):
                continue
            mismatch = (
                "representation"
                if value == expected
                else "unexpected_null"
                if value is None
                else "expected_null"
                if expected is None
                else "wrong_value"
            )
            mismatches[mismatch] += 1
            labels = [
                f"kind/{mismatch}",
                f"family/{ex.family}/{kind}",
                f"field/{label}",
            ]
            for label in labels:
                actions[label][i].append((path, expected))
    base = scores.aggregate()["event_proxy"]
    gains = []
    for label, edits in actions.items():
        changed = scores.metrics.copy()
        for i, fields in edits.items():
            ex = scores.rows[i]
            new = deepcopy(predictions[ex.id]["prediction"]) if fields else ex.gold
            for path, target in fields:
                *steps, last = split_path(path)
                obj = new
                for step in steps:
                    obj = obj[step]
                obj[last] = target
            metrics = record(ex, new)
            changed[i] = [metrics[k] for k in METRICS]
        after = Scores(scores.rows, changed, scores.seconds).aggregate()
        gains.append(
            {"repair": label, "records": len(edits), "gain_pp": after["event_proxy"] - base}
        )
    return {
        "mismatch_counts_valid": dict(mismatches),
        "leaf_matches_valid": dict(by_group),
        "field_matches_valid": dict(sorted(by_operation.items())),
        "strict_leaf_edits": dict(distance),
        "repairs": sorted(gains, key=lambda d: -d["gain_pp"]),
    }


def summarize(folder: Path, sets, diagnose=False):
    cfg = json.loads((folder / "config.json").read_text())["settings"]
    if cfg["dataset"] != REV:
        raise ValueError("Dataset revision mismatch")
    examples = sets[cfg["panel"]]
    preds = read_predictions(folder / "predictions.jsonl", examples)
    scores = Scores.evaluate(examples, preds)
    info = {
        "run": folder.name,
        "panel": cfg["panel"],
        "n": len(examples),
        "practice": scores.aggregate(),
        "reference_sensitivity": scores.aggregate(weights=REFERENCE),
        "families": scores.grouped("family"),
        "layouts": scores.grouped("layout"),
        "finishes": dict(Counter(x.get("finish", "unknown") for x in preds.values())),
        "mean_completion_tokens": np.mean(
            [x.get("usage", {}).get("completion_tokens", 0) for x in preds.values()]
        ),
        "invalid_ids": [x.id for i, x in enumerate(examples) if not scores.metrics[i, 2]],
    }
    for family, stats in info["families"].items():
        records = [preds[x.id] for x in examples if x.family == family]
        stats["at_limit"] = sum(x.get("finish") == "length" for x in records)
        stats["mean_completion_tokens"] = np.mean(
            [x.get("usage", {}).get("completion_tokens", 0) for x in records]
        )
    if diagnose:
        info.update(repair_gains(scores, preds))
    (folder / "report.json").write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")
    return scores, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--diagnose", action="store_true")
    args = p.parse_args()
    sets = panels()
    first = None
    for directory in args.runs:
        scores, info = summarize(directory, sets, args.diagnose)
        m = info["practice"]
        print(
            f"{directory}  n={info['n']}  proxy={m['event_proxy']:.2f}  Q={m['quality']:.2f}  "
            f"value={m['leaf_value_em']:.2f}  valid={m['schema_compliance']:.2f}  "
            f"perfect={m.get('strict_json_em', 0):.2f}  mean={m['seconds']:.3f}s"
        )
        if first is None:
            first = scores
        else:
            delta = compare(first, scores)
            (directory / f"vs-{args.runs[0].name}.json").write_text(
                json.dumps(delta, indent=2) + "\n"
            )
            d = delta["practice"]["event_proxy"]
            lo, hi = d["interval95"]
            print(
                f"  vs {args.runs[0].name}  {d['delta']:+.2f}  paired 95% interval [{lo:+.2f}, {hi:+.2f}]"
            )
        for action in info.get("repairs", [])[:6]:
            print(f"  {action['gain_pp']:+.2f} pp  n={action['records']}  {action['repair'][:86]}")


if __name__ == "__main__":
    main()
