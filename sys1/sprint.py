"""Stratified final replay across the independent 9B corrections and fresh OCR tasks."""

import json
import random
from collections import Counter
from pathlib import Path

from .full_mix import canonical


def build(root=Path("data"), seed=81362):
    rng = random.Random(seed)

    def sample(file, n, family=None, max_chars=9800):
        rows = map(json.loads, (root / (file + ".jsonl")).read_text().splitlines())
        pool = [
            r
            for r in rows
            if (not family or r["family"] == family)
            and len(r["messages"][1]["content"]) < max_chars
        ]
        return rng.sample(pool, n)

    rows = sample("contracts9-v2", 168)
    rows += sample("e3-slip9", 72, "payroll") + sample("e3-slip9", 30, "invoice")
    rows += sample("e2-bank", 48, "statement", 7600)
    rows += sample("e4-nulls", 48) + sample("e3-real", 18, "meeting")
    rng.shuffle(rows)
    seen = set()
    for i in range(0, len(rows), 8):
        for row in sorted(rows[i : i + 8], key=lambda r: len(r["messages"][1]["content"])):
            key, chat = canonical(row)
            if key in seen:
                raise ValueError("Repeated prompt")
            seen.add(key)
            yield {"family": row["family"], "messages": chat}


if __name__ == "__main__":
    rows = list(build())
    print(len(rows), Counter(r["family"] for r in rows))
    with Path("data/sprint9.jsonl").open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
