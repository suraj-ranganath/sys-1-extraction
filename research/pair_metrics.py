"""Grade the supplied synthetic pairs locally. Aggregate counts only in reports."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from jsonschema import Draft7Validator

from research.pair_worker import digest, inputs, panels
from sys1.vendor.evaluate import canonical_json, flatten_leaf_paths

BASE = Path("runs/e2-base-check")
FIELDS = ("both_targets", "repeated", "unchanged_correct", "both_records")


def grade_pair(rows, outputs):
    if len(rows) != 2 or len(outputs) != 2:
        raise ValueError("Incomplete pair")
    if any(rows[0][k] != rows[1][k] for k in ("context", "question", "source_category")):
        raise ValueError("Different inputs in a flip")
    g, h = [flatten_leaf_paths(json.loads(r["ground_truth"])) for r in rows]
    if g.keys() != h.keys():
        raise ValueError("Mismatched leaf paths")
    (key,) = [k for k in g if g[k] != h[k]]
    unchanged = set(g) - {key}
    candidates = []
    exact = 0
    for row, out in zip(rows, outputs, strict=True):
        try:
            value = json.loads(out["raw"])
        except ValueError:
            value = None
        if out["finish"] == "stop" and Draft7Validator(json.loads(row["json_schema"])).is_valid(
            value
        ):
            candidates.append(flatten_leaf_paths(value))
            exact += canonical_json(value) == canonical_json(json.loads(row["ground_truth"]))
        else:
            candidates.append({})
    p, q = candidates
    a, b = p.get(key), q.get(key)
    correct = int(a == g[key]) + int(b == h[key])
    alternate = int(a == h[key]) + int(b == g[key])
    valid = int(bool(p)) + int(bool(q))
    stable = sum(k in p and k in q and p[k] == q[k] for k in unchanged)
    right = sum(k in p and k in q and p[k] == q[k] == g[k] for k in unchanged)
    return Counter(
        pairs=1,
        invalid=2 - valid,
        truncated=sum(o["finish"] == "length" for o in outputs),
        both_targets=int(correct == 2),
        correct_rows=correct,
        alternate_rows=alternate,
        neither_rows=valid - correct - alternate,
        repeated=int(valid == 2 and a == b),
        unchanged_fields=len(unchanged),
        stable_fields=stable,
        correct_fields=right,
        unchanged_stable=int(stable == len(unchanged)),
        unchanged_correct=int(right == len(unchanged)),
        both_records=int(p == g and q == h),
        exact_records=exact,
    )


def details(folder):
    data = panels()
    cfg = json.loads((folder / "config.json").read_text())
    settings = cfg["settings"]
    if settings != json.loads((BASE / "config.json").read_text())["settings"]:
        raise ValueError("Run conditions changed")
    rows = [row for part in data.values() for row in part]
    if (
        digest(data) != settings["digest"]
        or digest([inputs(r) for r in rows]) != settings["requests"]
    ):
        raise ValueError("Input drift")
    lookup = {row["record_id"]: row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate reference ID")
    outputs = [json.loads(line) for line in (folder / "outputs.jsonl").read_text().splitlines()]
    if [x["index"] for x in outputs] != list(range(len(rows))):
        raise ValueError("Incomplete or reordered predictions")
    by_pair = defaultdict(list)
    for row, out in zip(rows, outputs, strict=True):
        section = row["source_category"]
        if row["group_id"].startswith("direction_"):
            other = lookup[row["record_id"].removeprefix("direction_")]
            if any(row[k] != other[k] for k in ("question", "json_schema", "ground_truth")):
                raise ValueError("Direction intervention is not paired")
            section = "explicit"
        by_pair[(section, row["group_id"].removeprefix("direction_"))].append((row, out))
    parts = defaultdict(dict)
    for (section, key), values in by_pair.items():
        pairs, predictions = zip(*values, strict=True)
        counts = grade_pair(pairs, predictions)
        parts[section][key] = counts
        if section != "explicit":
            parts["check"][key] = counts
    if parts["explicit"].keys() != parts["statement"].keys():
        raise ValueError("Mismatched direction check")
    return cfg["checkpoint"], parts


def flips(base, trial):
    if base.keys() != trial.keys():
        raise ValueError("Mismatched pairs")
    result = {}
    for field in FIELDS:
        change = [trial[k][field] - base[k][field] for k in base]
        result[field] = {"gained": change.count(1), "lost": change.count(-1), "net": sum(change)}
    return result


def report(folder):
    checkpoint, parts = details(folder)
    summary = {}
    for section, pairs in parts.items():
        counts = Counter()
        for c in pairs.values():
            counts.update(c)
        summary[section] = counts
    result = {
        "checkpoint": checkpoint,
        "summary": summary,
        "explicit_minus_statement": flips(parts["statement"], parts["explicit"]),
    }
    if folder != BASE:
        _, base = details(BASE)
        result["vs_submitted"] = {k: flips(base[k], parts[k]) for k in base}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="*", type=Path, default=[BASE])
    print(json.dumps([report(f) for f in parser.parse_args().folders], indent=2))
