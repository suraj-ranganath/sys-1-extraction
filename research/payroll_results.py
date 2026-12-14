"""Frozen payroll transfer comparison. No prediction text or practice records in the report."""

import argparse
import json
from itertools import combinations
from pathlib import Path

from sys1.paycheck import evaluate
from sys1.trial_report import payroll_diff

PRIMARY = "e2-scale9"
OTHER = "e3-long9-r2-fp8"
WIDE = "e2-l4-wide"
PARENT = "e2-larger4"
FOLDERS = {
    PRIMARY: "rtx-pay-e2-scale9",
    OTHER: "e3-long9-r2-fp8-pay",
    WIDE: "e2-l4-wide-pay",
    PARENT: "rtx-pay-e2-larger4",
}
FINAL = {
    "e3-correct-fp8": "e3-correct-fp8-pay",
    "e2-s9-nulls": "e2-s9-nulls-pay",
    "e3-slip9-r1-fp8": "e2-slip9-r1-fp8-pay",
    "e2-contracts9": "e2-contracts9-pay",
}


def report(candidates=()):
    folders = FOLDERS
    pairs = [(PRIMARY, WIDE), (OTHER, WIDE), (PRIMARY, OTHER), (PARENT, WIDE)]
    if candidates:
        folders = {PRIMARY: FOLDERS[PRIMARY], **{k: FINAL[k] for k in candidates}}
        pairs = list(combinations(folders, 2))
    runs = {k: Path("runs") / v for k, v in folders.items()}
    meta = {k: json.loads((p / "config.json").read_text()) for k, p in runs.items()}
    for k, m in meta.items():
        if (m["checkpoint"], m["n"], m["requested_gpu"], m["source"], m["sha256"]) != (
            k,
            48,
            "RTX-PRO-6000",
            "probe",
            meta[PRIMARY]["sha256"],
        ):
            raise ValueError(f"Incompatible probe conditions for {k}")
    return {
        "runs": meta,
        "counts": {k: evaluate(v, k) for k, v in runs.items()},
        "paired_calculated_fields": {
            f"{b} vs {a}": payroll_diff(runs[a], runs[b]) for a, b in pairs
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", choices=tuple(FINAL), action="append")
    print(json.dumps(report(parser.parse_args().candidate), indent=2))
