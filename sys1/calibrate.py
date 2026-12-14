"""Estimate practice score deltas from the two measured workers and their token counts."""

import argparse
from pathlib import Path

from .effects import paired
from .score import event

BASE = Path("runs/arith-v2-iid-dev-schema")


def scenarios(base, trial):
    baseline = float(event(base["quality"], base["seconds"]))
    times = {
        "fixed": base["seconds"],
        "measured": trial["seconds"],
        "token_ratio": base["seconds"] * trial["mean_tokens"] / base["mean_tokens"],
    }
    results = {}
    for key, seconds in times.items():
        projected = float(event(trial["quality"], seconds))
        results[key] = {
            "seconds": round(seconds, 3),
            "delta": round(projected - baseline, 4),
            "projected": round(projected, 4),
        }
    return results


def break_even(base, trial):
    """Maximum trial time that would tie or beat the measured practice baseline."""
    limit = min(base["seconds"], 30) + 2.7 * (trial["quality"] - base["quality"])
    if limit < 0:
        return {"status": "unreachable"}
    if limit >= 30:
        return {"status": "any latency"}
    return {"status": "bounded", "seconds": round(limit, 3)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    args = p.parse_args()
    for path in args.runs:
        report = paired(BASE, path)
        print(path.name)
        for name in ("dev", "extension"):
            r = report[name]
            print(name, "break even", break_even(r["base"], r["trial"]))
            print(name, scenarios(r["base"], r["trial"]))


if __name__ == "__main__":
    main()
