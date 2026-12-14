"""Paired attribution for two comparable Modal runs, including the non-screen part of dev."""

import argparse
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from .audit import computed, description
from .infer import read_predictions
from .practice import REV, panels
from .score import METRICS, Scores, compare
from .vendor.evaluate import flatten_leaf_paths

# Numeric visibility is a diagnostic only. A matching token may be incidental, e.g. a date.
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{2,3})+|\d+)(?:\.\d+)?(?!\w|\.\d)")


def literals(text):
    return {Decimal(s.replace(",", "")) for s in NUMBER.findall(text)}


def numeric_group(target, visible):
    if type(target) not in (int, float):
        return "non_numeric"
    if abs(target) < 2:
        return "below_2"
    visibility = "present" if Decimal(str(target)) in visible else "absent"
    band = "ge100" if abs(target) >= 100 else "lt100"
    return f"{visibility}_{band}"


def matches(scores, i, predictions):
    # Keep every requested leaf in the denominator. A broken response cannot earn a hit.
    if not scores.metrics[i, 2]:
        return {}
    return flatten_leaf_paths(predictions[scores.rows[i].id]["prediction"])


def attribution(left, right):
    """Additive proxy contributions under the same panel weights, with speed kept separate."""
    base, trial = left.aggregate(), right.aggregate()
    # Swap graded rows in the full panel. Re-aggregating family subsets alone would
    # change the relative mass of audio and the denominator of perfect responses.
    families = defaultdict(list)
    for i, row in enumerate(left.rows):
        families[row.family].append(i)
    by_family = {}
    for family, indices in sorted(families.items()):
        metrics = left.metrics.copy()
        metrics[indices] = right.metrics[indices]
        mixed = Scores(left.rows, metrics, left.seconds).aggregate()
        by_family[family] = round(float(mixed["event_proxy"] - base["event_proxy"]), 6)
    active = [key for key in METRICS if key in base]
    by_metric = {
        key: round(float(0.9 * (trial[key] - base[key]) / len(active)), 6) for key in active
    }
    timed = Scores(left.rows, left.metrics, right.seconds).aggregate()
    return {
        "quality_by_family": by_family,
        "quality_by_metric": by_metric,
        "speed": round(float(timed["event_proxy"] - base["event_proxy"]), 6),
    }


def effects(rows, base, trial):
    left = Scores.evaluate(rows, base)
    right = Scores.evaluate(rows, trial)
    diff = compare(left, right)
    totals = defaultdict(Counter)
    ops = defaultdict(Counter)
    numeric = defaultdict(Counter)
    for i, ex in enumerate(rows):
        before, after = matches(left, i, base), matches(right, i, trial)
        visible = literals(ex.context)
        for path, target in flatten_leaf_paths(ex.gold).items():
            a = path in before and before[path] == target
            b = path in after and after[path] == target
            kind = (
                "computed" if computed(path) else "meeting" if ex.family == "meeting" else "direct"
            )
            groups = [totals[kind], totals[f"{ex.family}/{kind}"]]
            if kind == "computed":
                groups.append(ops[f"{ex.family}/{description(ex, path)}"])
                bucket = numeric_group(target, visible)
                groups.extend([numeric[bucket], numeric[f"{ex.family}/{bucket}"]])
            for counter in groups:
                counter["total"] += 1
                counter["base"] += a
                counter["trial"] += b
                counter["gains"] += int(b and not a)
                counter["losses"] += int(a and not b)

    def summary(scores, items):
        metrics = scores.aggregate()
        return {
            k: round(float(metrics[k]), 4)
            for k in ("quality", "event_proxy", "seconds", "leaf_value_em")
        } | {
            "valid": int(scores.metrics[:, 2].sum()),
            "truncated": sum(items[r.id].get("finish") == "length" for r in rows),
            "mean_tokens": round(
                sum(items[r.id]["usage"]["completion_tokens"] for r in rows) / len(rows), 2
            ),
        }

    def delta(values):
        return [round(float(x), 4) for x in [values["delta"], *values["interval95"]]]

    return {
        "n": len(rows),
        "base": summary(left, base),
        "trial": summary(right, trial),
        "delta_95": {
            k: delta(diff["practice"][k])
            for k in ("event_proxy", "quality", "leaf_value_em", "seconds")
        },
        "ref_mix_delta_95": delta(diff["reference_sensitivity"]["event_proxy"]),
        "proxy_contributions": attribution(left, right),
        "perfect_gained": diff["perfect_gained"],
        "perfect_lost": diff["perfect_lost"],
        "leaf_counts": dict(sorted(totals.items())),
        "computations": dict(sorted(ops.items())),
        "computed_by_visibility": dict(sorted(numeric.items())),
    }


def paired(base: Path, trial: Path):
    configs = [
        json.loads((folder / "config.json").read_text())["settings"] for folder in (base, trial)
    ]
    a, b = configs
    for key in (
        "panel",
        "dataset",
        "mode",
        "requests_sha256",
        "gpu",
        "vllm",
        "max_tokens",
        "runner_sha256",
    ):
        if a[key] != b[key]:
            raise ValueError(f"Comparison differs on {key}")
    if a["dataset"] != REV or a["panel"] not in {"smoke", "screen", "dev"}:
        raise ValueError("Expected pinned development inputs")
    sets = panels()
    rows = sets[a["panel"]]
    preds = [read_predictions(folder / "predictions.jsonl", rows) for folder in (base, trial)]
    report = {"baseline": base.name, "candidate": trial.name, a["panel"]: effects(rows, *preds)}
    if a["panel"] == "dev":
        screen_ids = {x.id for x in sets["screen"]}
        report["extension"] = effects([x for x in rows if x.id not in screen_ids], *preds)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("trial", type=Path)
    args = p.parse_args()
    result = paired(args.base, args.trial)
    dest = args.trial / f"effects-vs-{args.base.name}.json"
    dest.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    for part in ("smoke", "screen", "dev", "extension"):
        if part in result:
            r = result[part]
            print(
                part, r["n"], "proxy delta with paired 95% interval", r["delta_95"]["event_proxy"]
            )
            for k in ("computed", "direct", "meeting"):
                if k in r["leaf_counts"]:
                    print(k, r["leaf_counts"][k])
            if "absent_ge100" in r["computed_by_visibility"]:
                print(
                    "unseen numbers with magnitude >=100",
                    r["computed_by_visibility"]["absent_ge100"],
                )
    print(dest)
