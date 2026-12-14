"""Append a reviewed result from a complete run, with its exact checkpoint and protocol."""

import argparse
import csv
import json
from pathlib import Path

from .practice import panels
from .report import summarize

LEDGER = Path("experiments/results.tsv")


def record_trial(folder: Path, parent: str, decision: str, ledger: Path = LEDGER):
    with ledger.open() as f:
        prior = {row["run"] for row in csv.DictReader(f, delimiter="\t")}
    if folder.name in prior:
        raise ValueError("Already recorded")
    if parent != "-" and parent not in prior:
        raise ValueError("Record the parent run first")
    meta = json.loads((folder / "config.json").read_text())
    cfg = meta["settings"]
    _, summary = summarize(folder, panels(), diagnose=True)
    m = summary["practice"]
    mode = cfg.get("mode", "schema" if cfg.get("structured") else "plain")
    checkpoint = cfg["model"] + "@" + cfg["revision"]
    if any(ch in text for text in [decision, folder.name, checkpoint] for ch in "\t\n\r"):
        raise ValueError("Keep the ledger entry on one line")
    row = [folder.name, parent, meta["git"][:10], cfg["panel"], checkpoint, mode, summary["n"]]
    row.extend(
        f"{m[k]:.4f}"
        for k in (
            "quality",
            "leaf_value_em",
            "schema_compliance",
            "strict_json_em",
            "seconds",
            "event_proxy",
        )
    )
    with ledger.open("a") as f:
        csv.writer(f, delimiter="\t", lineterminator="\n").writerow([*row, decision])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", default="-")
    parser.add_argument("--decision", required=True)
    args = parser.parse_args()
    record_trial(args.folder, args.parent, args.decision)
