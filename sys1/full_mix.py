"""Assemble the reviewed synthetic training pools without evaluation inputs."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from jsonschema import Draft7Validator

from .infer import messages

# Intentionally explicit. A new file in data/ must not silently enter training.
SOURCES = [
    "e3-real",
    "e3-long9",
    "continue4",
    "e3-correct",
    "e2-orders",
    "e4-nulls",
    "e4-stage-wide",
    "e4-stage",
    "e4-twin2",
    "e4-twin",
    "e4-twin-ctl",
    "e4-footer",
    "arith-v2-iid",
    "arith-v2-pair",
    "v3-select",
    "v3-random",
    "v3-compact",
    "pairs-v1",
    "e3-twins",
    "e3-control",
    "scaffold4",
]
EXTENSION = ["contracts9-v2", "e2-bank", "e3-slip9"]


def canonical(row):
    chat = row["messages"]
    if [m["role"] for m in chat] != ["system", "user", "assistant"]:
        raise ValueError("Unexpected roles")
    user = chat[1]["content"]
    if not user.startswith("Context:\n") or not user.endswith("Return ONLY the JSON object.\n\n"):
        raise ValueError("Unexpected training prompt")
    context, rest = user.removeprefix("Context:\n").rsplit("\n\nQuestion: ", 1)
    question, raw = rest.rsplit("\n\nRespond with JSON matching this schema:\n", 1)
    schema = json.loads(raw.removesuffix("Return ONLY the JSON object.\n\n"))
    target = json.loads(chat[2]["content"])
    Draft7Validator(schema).validate(target)
    pair = messages(context, question, schema)
    target_text = json.dumps(target, ensure_ascii=False, indent=2, allow_nan=False)
    key = hashlib.sha256(pair[1]["content"].encode()).hexdigest()
    return key, pair + [{"role": "assistant", "content": target_text}]


def combine(sources, seed=4471):
    pool, conflicts, audit = {}, set(), {}
    for path in sources:
        raw = path.read_bytes()
        audit[path.stem] = {"sha256": hashlib.sha256(raw).hexdigest(), "rows": 0}
        for line in raw.splitlines():
            row = json.loads(line)
            key, chat = canonical(row)
            audit[path.stem]["rows"] += 1
            if key in pool:
                prior = pool[key]["messages"][-1]["content"]
                if json.loads(prior) != json.loads(chat[-1]["content"]):
                    conflicts.add(key)
                continue
            pool[key] = {"family": row["family"], "source": path.stem, "messages": chat}
    rows = [v for k, v in pool.items() if k not in conflicts]
    random.Random(seed).shuffle(rows)
    # Adjacent microbatches share a length range. Each optimizer step sees a random
    # mix of short and long families, and the final batch is filled using replay.
    extra = (-len(rows)) % 8
    rows += [rows[i % len(rows)] for i in range(extra)]
    rows.sort(key=lambda r: len(r["messages"][1]["content"]))
    pairs = [rows[i : i + 2] for i in range(0, len(rows), 2)]
    random.Random(seed + 1).shuffle(pairs)
    return [r for pair in pairs for r in pair], {
        "seed": seed,
        "inputs": audit,
        "conflicting_keys_excluded": len(conflicts),
        "replay_padding": extra,
        "unique": len(rows) - extra,
        "families": dict(Counter(r["family"] for r in rows)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=4471)
    parser.add_argument(
        "--extended",
        action="store_true",
        help="Include new contracts, bank and salary training examples. Requires long bank context.",
    )
    args = parser.parse_args()
    names = SOURCES + EXTENSION if args.extended else SOURCES
    rows, report = combine([Path(f"data/{name}.jsonl") for name in names], args.seed)
    with args.output.open("x") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False), file=f)
    report["dataset_sha256"] = hashlib.sha256(args.output.read_bytes()).hexdigest()
    args.output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(len(rows), "rows", len(rows) // 8, "steps", report["unique"], "unique")
    print(report["families"])


if __name__ == "__main__":
    main()
