"""Summarize serial Modal inference without exporting prompts, IDs or predictions."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .infer import messages, read_predictions
from .practice import REV, panels
from .score import METRICS, Scores


def protocol(rows, panel):
    requests = [(x.id, messages(x.context, x.question, x.schema), x.schema) for x in rows]
    return {
        "panel": panel,
        "dataset": REV,
        "mode": "schema",
        "requests_sha256": sha256(json.dumps(requests).encode()).hexdigest(),
        "vllm": "0.29.0",
        "gpu": "RTX-PRO-6000",
        "max_tokens": 2048,
        "runner_sha256": sha256(Path("modal_eval.py").read_bytes()).hexdigest(),
    }


def timing(seconds):
    median, p95 = np.percentile(seconds, [50, 95], method="linear")
    return {
        "requests": len(seconds),
        "mean_s": round(float(np.mean(seconds)), 6),
        "p50_s": round(float(median), 6),
        "p95_s": round(float(p95), 6),
    }


def summarize(folders, rows, panel):
    expected = protocol(rows, panel)
    results = {}
    devices = set()
    for folder in folders:
        settings = json.loads((folder / "config.json").read_text())["settings"]
        revision = settings.pop("revision")
        model = settings.pop("model")
        if settings != expected:
            raise ValueError(f"Evaluation protocol mismatch in {folder}")
        if folder.name in results:
            raise ValueError(f"Duplicate run name {folder.name}")
        data = read_predictions(folder / "predictions.jsonl", rows)
        devices.update(rec["device"] for rec in data.values())
        if len(devices) != 1 or any(
            "RTX PRO 6000" not in rec["device"] or rec["vllm"] != expected["vllm"]
            for rec in data.values()
        ):
            raise ValueError(f"Worker hardware or vLLM version mismatch in {folder}")
        scores = Scores.evaluate(rows, data)
        families = np.array([x.family for x in rows])
        results[folder.name] = {
            "model": model,
            "revision": revision,
            **timing(scores.seconds),
            "schema_valid": int(np.sum(scores.metrics[:, METRICS.index("schema_compliance")])),
            "truncated": sum(rec["finish"] == "length" for rec in data.values()),
            "by_family": {
                key: timing(scores.seconds[families == key]) for key in sorted(set(families))
            },
        }
    return {"protocol": {**expected, "device": devices.pop()}, "runs": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--panel", default="dev")
    args = parser.parse_args()
    print(json.dumps(summarize(args.folders, panels()[args.panel], args.panel), indent=2))
