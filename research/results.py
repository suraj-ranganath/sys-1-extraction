"""Produce compact aggregate comparisons from complete runs. No raw examples or predictions."""

import argparse
import json
from pathlib import Path
from statistics import median

from research.errors import BASE, exact
from sys1.calibrate import break_even, scenarios
from sys1.effects import paired
from sys1.infer import read_predictions
from sys1.practice import panels

PLAIN = Path("runs/arith-v2-iid-plain")


def result(left, right):
    comparison = paired(left, right)
    panel = "dev" if "dev" in comparison else "screen"
    data = comparison[panel]
    rows = panels()[panel]
    controls, candidates = [read_predictions(p / "predictions.jsonl", rows) for p in (left, right)]
    same_length = [
        candidates[k]["seconds"] / v["seconds"]
        for k, v in controls.items()
        if v["usage"] == candidates[k]["usage"]
    ]
    report = {
        "base": left.name,
        "run": right.name,
        "summary": data["trial"],
        "delta_95": data["delta_95"],
        "proxy_by_family": data["proxy_contributions"]["quality_by_family"],
        "computed": data["leaf_counts"]["computed"],
        "equal_token_count": len(same_length),
        "median_equal_token_latency_ratio": round(median(same_length), 4) if same_length else None,
    }
    if panel == "dev":
        full = exact(right)
        report["strict"] = full["counts"]
        report["families"] = full["families"]
        report["single_miss_text_image"] = full["single_error"]
        report["extension_delta_95"] = comparison["extension"]["delta_95"]["event_proxy"]
        if left == BASE:
            report["break_even"] = break_even(data["base"], data["trial"])
            report["timing_scenarios"] = scenarios(data["base"], data["trial"])
    return report


def compare_run(run):
    if not run.startswith("e2-"):
        raise ValueError("Expected an e2 run")
    dev = Path(f"runs/{run}-dev-schema")
    screen = Path(f"runs/{run}-plain")
    cfg = json.loads((dev / "config.json").read_text())
    summary = {"settings": cfg["settings"], "git": cfg["git"], "dev": result(BASE, dev)}
    if (screen / "predictions.jsonl").is_file():
        summary["screen"] = result(PLAIN, screen)
        if run in {"e2-orders-fp8", "e2-l4-stage", "e2-l4-wide"}:
            summary["screen_vs_scale9"] = result(Path("runs/e2-scale9-plain"), screen)
    conversion = Path(f"runs/{run}/conversion.json")
    if conversion.exists():
        summary["conversion"] = json.loads(conversion.read_text())
        source = summary["conversion"]["source"]
        parent = Path(f"runs/{source}-dev-schema")
        if parent != BASE and (parent / "config.json").is_file():
            summary["vs_parent"] = result(parent, dev)
        if source == "e2-orders":
            summary["vs_training_source_fp8"] = result(Path("runs/e2-scale9-dev-schema"), dev)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    summary = {run: compare_run(run) for run in args.runs}
    if {"e2-twins", "e2-control"} <= summary.keys():
        summary["twins_vs_control"] = result(
            Path("runs/e2-control-dev-schema"), Path("runs/e2-twins-dev-schema")
        )
    print(json.dumps(summary, indent=2))
