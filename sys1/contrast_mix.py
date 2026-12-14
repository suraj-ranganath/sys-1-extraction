"""Controlled invoice and contrast datasets. Start from arith-v2-iid (seed 71) and change one thing at a time."""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .curriculum import generate
from .mining import rounded

FOOTER = re.compile(r"IGST ([\d,.]+)\nAmount due ([\d,.]+)")


def footer(row, index):
    """Rewrite only the printed invoice footer. Every target and every other byte is unchanged."""
    user = row["messages"][1]
    text, hits = FOOTER.subn(lambda m: rounded(m, index % 2 == 0), user["content"])
    if hits != 1:
        raise ValueError("Missing footer")
    user["content"] = text
    return row


def build(variant, steps=48, seed=71, twins=Path(".cache/twins")):
    """footer: arith-v2-iid with new invoice footers. twin or control: add contrast examples."""
    base, invoices = [], 0
    for row in generate(steps, seed, False):
        if row["family"] == "invoice":
            row = footer(row, invoices)
            invoices += 1
        base.append(row)
    if variant == "footer":
        return base

    def read(name):
        return [json.loads(x) for x in (twins / f"{name}.jsonl").read_text().splitlines()]

    if variant in ("stage", "stage-wide"):
        # Second stage for an already trained checkpoint: twins and a few earlier meetings.
        meetings = [r for r in base if r["family"] == "meeting"]
        focus = read("train") + (read("control")[1::2] if variant == "stage-wide" else [])
        keep = meetings[: len(focus) // 8]
        step = len(focus) // len(keep)
        rows = []
        for i in range(0, len(keep), 2):
            rows += focus[i * step : (i + 2) * step] + keep[i : i + 2]
        return rows
    extra = read({"twin": "train", "control": "control"}[variant])
    if len(base) != 384 or len(extra) != 256:
        raise ValueError("Unexpected sizes")
    # Microbatches hold two rows. Keep twins together and spread them between base pairs.
    a = [base[i : i + 2] for i in range(0, len(base), 2)]
    b = [extra[i : i + 2] for i in range(0, len(extra), 2)]
    rows = []
    for i in range(64):
        for chunk in (a[3 * i], b[2 * i], a[3 * i + 1], b[2 * i + 1], a[3 * i + 2]):
            rows.extend(chunk)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--variant", default="footer")
    p.add_argument("--twins", type=Path, default=Path(".cache/twins"))
    args = p.parse_args()
    rows = list(build(args.variant, twins=args.twins))
    with args.output.open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
    print(len(rows), Counter(r["family"] for r in rows))


if __name__ == "__main__":
    main()
