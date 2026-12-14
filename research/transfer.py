"""Optional second synthetic panel, separate from the supplied ZIP and from practice."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from research.pair_worker import PANELS, app, digest, predict

ROOT = Path(".cache/twins")


def load():
    data = {}
    for name in PANELS:
        for line in (ROOT / f"{name}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["id"] in data:
                raise ValueError("Duplicate synthetic ID")
            data[row["id"]] = row
    sidecar = json.loads((ROOT / "pairs.json").read_text())
    pairs = [pair for name in PANELS for pair in sidecar[name]]
    if sorted(data) != sorted(i for pair in pairs for i in pair["ids"]):
        raise ValueError("Mismatched synthetic sidecar")
    return data, pairs


def prompt(row):
    system, user, target = row["messages"]
    if (system["role"], user["role"], target["role"]) != ("system", "user", "assistant"):
        raise ValueError("Unexpected roles")
    return [{"role": m["role"], "content": m["content"]} for m in (system, user)], row["schema"]


def score(data, pairs, outputs):
    from jsonschema import Draft7Validator

    from sys1.vendor.evaluate import flatten_leaf_paths as flatten

    if [item["index"] for item in outputs] != list(range(len(data))):
        raise ValueError("Incomplete or reordered predictions")
    predictions = {}
    for (key, row), out in zip(data.items(), outputs, strict=True):
        try:
            obj = json.loads(out["raw"])
        except ValueError:
            obj = None
        ok = out["finish"] == "stop" and Draft7Validator(row["schema"]).is_valid(obj)
        predictions[key] = flatten(obj) if ok else {}
    counts = defaultdict(Counter)
    bank = defaultdict(Counter)
    for pair in pairs:
        ids = pair["ids"]
        gold = [flatten(json.loads(data[i]["messages"][2]["content"])) for i in ids]
        p, q = [predictions[i] for i in ids]
        same = [k for k in gold[0] if gold[0][k] == gold[1][k]]
        if set(same) != set(pair["unchanged"]):
            raise ValueError("Incorrect unchanged labels")
        family = pair["family"]
        if pair["source_pair"]:
            family = "explicit"
        totals = counts[f"{family}_{pair['kind']}"]
        totals["pairs"] += 1
        totals["invalid"] += int(not p) + int(not q)
        totals["both_records"] += int(p == gold[0] and q == gold[1])
        totals["unchanged"] += len(same)
        totals["stable"] += sum(k in p and k in q and p[k] == q[k] for k in same)
        totals["unchanged_correct"] += sum(
            k in p and k in q and p[k] == q[k] == gold[0][k] for k in same
        )
        if pair["kind"] == "layout":
            if gold[0] != gold[1]:
                raise ValueError("Different layout labels")
            continue
        (k,) = pair["changed"]
        targets = [g[k] for g in gold]
        hits = [k in v and v[k] == t for v, t in zip((p, q), targets, strict=True)]
        totals["both_targets"] += int(all(hits))
        totals["correct_rows"] += sum(hits)
        totals["repeated"] += int(k in p and k in q and p[k] == q[k])
        if pair["notes"]:
            for side, hit in zip("ab", hits, strict=True):
                note = pair["notes"][side]
                count = note["rows_matched"]
                category = "single" if count == 1 else "carry" if note["carry"] else "no_carry"
                group = bank[f"{family}_{category}"]
                group["hits"] += int(hit)
                group["n"] += 1
    return {"pairs": counts, "bank_targets": bank}


@app.local_entrypoint(name="transfer")
def transfer(checkpoint: str):
    import subprocess

    if not re.fullmatch(r"[a-z0-9-]+", checkpoint):
        raise ValueError("Invalid model name")
    data, pairs = load()
    tasks = [prompt(r) for r in data.values()]
    settings = {"requests": digest(tasks), "panel": digest([data, pairs])}
    if checkpoint != "arith-v2-iid":
        base = json.loads(Path("runs/e2-transfer-arith-v2-iid/config.json").read_text())
        if settings != base["settings"]:
            raise ValueError("Changed panel")
    folder = Path("runs") / f"e2-transfer-{checkpoint}"
    folder.mkdir(exist_ok=False)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cfg = {"checkpoint": checkpoint, "git": git, "settings": settings}
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    outputs = []
    with (folder / "outputs.jsonl").open("x") as f:
        for batch in predict.remote_gen(tasks, checkpoint):
            for item in batch:
                print(json.dumps(item), file=f)
            f.flush()
            outputs.extend(batch)
            print(len(outputs), "/", len(tasks), flush=True)
    report = score(data, pairs, outputs)
    (folder / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
