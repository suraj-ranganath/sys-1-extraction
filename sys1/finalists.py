"""Aggregate only, for preselected finalists after all training decisions are frozen."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .infer import messages, read_predictions
from .practice import REV, panels
from .score import METRICS, REFERENCE, Scores, compare
from .vendor import evaluate as sob

BASE = "e2-scale9"


def snapshot(root, name, panel, rows):
    tag = "reserved" if panel == "holdout" else "dev"
    folder = root / f"{name}-{tag}-schema"
    file = folder / "predictions.jsonl"
    if not file.exists():
        return None
    opts = json.loads((folder / "config.json").read_text())["settings"]
    requests = [(x.id, messages(x.context, x.question, x.schema), x.schema) for x in rows]
    digest = sha256(json.dumps(requests).encode()).hexdigest()
    expected = {
        "model": f"/cache/checkpoints/{name}/merged",
        "revision": name,
        "dataset": REV,
        "panel": panel,
        "mode": "schema",
        "gpu": "RTX-PRO-6000",
        "vllm": "0.29.0",
        "max_tokens": 2048,
        "runner_sha256": sha256(Path("modal_eval.py").read_bytes()).hexdigest(),
        "requests_sha256": digest,
    }
    if opts != expected:
        raise ValueError(f"Protocol mismatch: {folder.name}")
    if len(file.read_text().splitlines()) != len(rows):
        return None
    return read_predictions(file, rows)


def value_contributions(score, data):
    """Split practice field accuracy in points, preserving the original per-row gates."""
    total = sum(sob.DIFFICULTY_WEIGHTS[x.complexity] for x in score.rows)
    parts = {"meeting": 0.0, "absent": 0.0, "present": 0.0}
    values = score.metrics[:, METRICS.index("leaf_value_em")]
    for row, value in zip(score.rows, values, strict=True):
        points = 100 * float(value) * sob.DIFFICULTY_WEIGHTS[row.complexity] / total
        if row.family == "meeting":
            parts["meeting"] += points
            continue
        if not points:
            continue
        gold = sob.flatten_leaf_paths(row.gold)
        if not gold:
            parts["empty"] = parts.get("empty", 0.0) + points
            continue
        got = sob.flatten_leaf_paths(data[row.id]["prediction"])
        hits = [v for k, v in gold.items() if k in got and got[k] == v]
        if not hits:
            raise ValueError("A positive score must have a matching leaf")
        absent = points * hits.count(None) / len(hits)
        parts["absent"] += absent
        parts["present"] += points - absent
    return parts


def metrics(rows, data):
    score = Scores.evaluate(rows, data)
    m = score.aggregate()
    return score, {
        "n": len(rows),
        "quality": m["quality"],
        "value": m["leaf_value_em"],
        "value_contributions": value_contributions(score, data),
        "valid": m["schema_compliance"],
        "perfect": m["strict_json_em"],
        "proxy": m["event_proxy"],
        "seconds": m["seconds"],
        "tokens": np.mean([data[x.id]["usage"]["completion_tokens"] for x in rows]),
        "truncated": sum(data[x.id]["finish"] == "length" for x in rows),
        "weighted_value": score.aggregate(weights=REFERENCE)["leaf_value_em"],
        "family_value": {k: v["leaf_value_em"] for k, v in score.grouped("family").items()},
    }


def report(names, root=Path("runs")):
    split = panels()
    result = {}
    for name in dict.fromkeys([BASE, *names]):
        records = {p: snapshot(root, name, p, split[p]) for p in ("dev", "holdout")}
        if all(records.values()):
            records["all"] = {**records["dev"], **records["holdout"]}
        for panel, data in records.items():
            if data is None:
                continue
            score, stats = metrics(split[panel], data)
            if name == BASE:
                result[panel] = {"baseline": score, "models": {}}
            elif panel not in result:
                continue
            else:
                delta = compare(result[panel]["baseline"], score)
                stats["paired"] = {
                    k: delta["practice"][k] for k in ("quality", "leaf_value_em", "event_proxy")
                }
                stats["gained"] = delta["perfect_gained"]
                stats["lost"] = delta["perfect_lost"]
            result[panel]["models"][name] = stats
    return {p: d["models"] for p, d in result.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    info = report(args.names)
    if args.save:
        args.save.write_text(json.dumps(info, indent=2) + "\n")
    for panel, models in info.items():
        print(
            panel, "quality / value / valid / perfect / seconds / proxy / weighted value / tokens"
        )
        for name, m in models.items():
            print(
                name,
                *[
                    round(float(m[k]), 3)
                    for k in (
                        "quality",
                        "value",
                        "valid",
                        "perfect",
                        "seconds",
                        "proxy",
                        "weighted_value",
                        "tokens",
                    )
                ],
                "exact",
                m.get("gained", 0),
                m.get("lost", 0),
            )


if __name__ == "__main__":
    main()
