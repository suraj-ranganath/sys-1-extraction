"""Frozen synthetic cross-layout transfer. Each account has two renderings. No timing claims."""

import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from research.pair_worker import BATCH, GPU, LIMIT, MAX_LEN, VLLM, app, digest, predict
from sys1.bank import SPECS, transfer

REFERENCE = "e2-scale9"
CANDIDATE = "e2-bank-fp8"


def task(row):
    system, user, target = row["messages"]
    if [m["role"] for m in (system, user, target)] != ["system", "user", "assistant"]:
        raise ValueError("Unexpected chat roles")
    schema = json.loads(
        user["content"].split("matching this schema:\n")[1].split("\n\nReturn ONLY")[0]
    )
    if schema.get("type") != "object":
        raise ValueError("Expected object schema")
    return [{"role": m["role"], "content": m["content"]} for m in (system, user)], schema


def settings(rows):
    return {
        "requests": digest([task(r) for r in rows]),
        "panel": digest(rows),
        "documents": len({r["case_seed"] for r in rows}),
        "renderings": len(rows),
        "worker": hashlib.sha256(Path(__file__).with_name("pair_worker.py").read_bytes()).hexdigest(),
        "gpu": GPU,
        "vllm": VLLM,
        "mode": "schema",
        "thinking": False,
        "max_tokens": LIMIT,
        "max_len": MAX_LEN,
        "batch": BATCH,
    }


def score(rows, outputs):
    from jsonschema import Draft7Validator

    from sys1.vendor.evaluate import flatten_leaf_paths as flatten

    if [x["index"] for x in outputs] != list(range(len(rows))):
        raise ValueError("Incomplete or reordered results")
    results = defaultdict(Counter)
    by_op = defaultdict(Counter)
    accounts = defaultdict(list)
    for row, out in zip(rows, outputs, strict=True):
        schema = task(row)[1]
        gold = flatten(json.loads(row["messages"][-1]["content"]))
        if set(gold) != set(row["operations"]):
            raise ValueError("Mismatched label map")
        try:
            pred = json.loads(out["raw"])
        except ValueError:
            pred = None
        ok = out["finish"] == "stop" and Draft7Validator(schema).is_valid(pred)
        guess = flatten(pred) if ok else {}
        cnt = Counter(
            records=1,
            valid=int(ok),
            truncated=int(out["finish"] == "length"),
            whole=int(ok and guess == gold),
        )
        for path, value in gold.items():
            op = row["operations"][path]
            kind = "calculated" if op in SPECS else "direct"
            correct = int(path in guess and guess[path] == value)
            cnt[kind] += 1
            cnt[kind + "_correct"] += correct
            by_op[op].update(total=1, correct=correct)
        for key in ("all", row["layout"], "long" if row["n"] >= 70 else "short"):
            results[key].update(cnt)
        accounts[row["case_seed"]].append((gold, guess, row["layout"], row["operations"]))
    pairs = Counter()
    for (a, p, x, ops), (b, q, y, other) in accounts.values():
        if a != b or ops != other or x == y:
            raise ValueError("Mismatched account pair")
        pairs["accounts"] += 1
        pairs["both_whole"] += int(a == p == q)
        for k, v in a.items():
            if ops[k] in SPECS:
                pairs["calculated"] += 1
                pairs["stable"] += int(k in p and k in q and p[k] == q[k])
                pairs["both_correct"] += int(k in p and k in q and p[k] == q[k] == v)
    return {"counts": dict(results), "per_operation": dict(by_op), "pairs": pairs}


def folder(checkpoint):
    if checkpoint not in (REFERENCE, CANDIDATE):
        raise ValueError("Use a frozen bank transfer checkpoint")
    return Path("runs") / f"e2-bank-transfer-{checkpoint}"


@app.local_entrypoint(name="bank")
def bank(checkpoint: str):
    dest = folder(checkpoint)
    rows = list(transfer())
    meta = settings(rows)
    if checkpoint != REFERENCE:
        ref = folder(REFERENCE)
        if (
            json.loads((ref / "config.json").read_text())["settings"] != meta
            or not (ref / "summary.json").exists()
        ):
            raise ValueError("Missing or incompatible baseline")
    dest.mkdir(exist_ok=False)
    cfg = {
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "checkpoint": checkpoint,
        "settings": meta,
    }
    (dest / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    outputs = []
    with (dest / "outputs.jsonl").open("x") as f:
        for chunk in predict.remote_gen([task(r) for r in rows], checkpoint):
            for item in chunk:
                print(json.dumps(item), file=f)
            f.flush()
            outputs.extend(chunk)
    report = score(rows, outputs)
    (dest / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["counts"]["all"], report["pairs"])


if __name__ == "__main__":
    print(json.dumps(settings(list(transfer())), indent=2))
