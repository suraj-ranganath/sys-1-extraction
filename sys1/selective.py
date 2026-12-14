"""Verified greedy teacher targets on student misses, with an equal-count random control."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path

from .curriculum import generate
from .mining import focus, pool, requests
from .payroll import payslip
from .vendor.evaluate import flatten_leaf_paths, split_path

COUNT = {"invoice": 120, "email": 84, "call": 36}


def outputs(folder, rows, checkpoint):
    meta = json.loads((folder / "config.json").read_text())
    digest = hashlib.sha256(json.dumps(requests(rows)).encode()).hexdigest()
    if meta["checkpoint"] != checkpoint or digest != meta["sha256"]:
        raise ValueError("Unexpected checkpoint or synthetic prompts")
    data = {}
    for line in (folder / "outputs.jsonl").read_text().splitlines():
        key, raw, finish, tokens = json.loads(line)
        if key in data:
            raise ValueError("Duplicate prediction")
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = None
        data[key] = (obj if isinstance(obj, dict) and finish == "stop" else None, finish, tokens)
    if set(data) != {r["case_seed"] for r in rows}:
        raise ValueError("Incomplete prediction set")
    return data


def verified(row, teacher, student):
    """Use only canonical, typed, exact teacher outputs that improve on this student."""
    if not teacher or not student:
        return {}
    a = flatten_leaf_paths(teacher)
    b = flatten_leaf_paths(student)
    return {
        p: a[p]
        for p, y in focus(row).items()
        if type(a.get(p)) is type(y) and a[p] == y and b.get(p) != y
    }


def replace(row, values):
    result = deepcopy(row)
    last = result["messages"][-1]
    gold = json.loads(last["content"])
    for p, value in values.items():
        parts = split_path(p)
        target = gold
        for step in parts[:-1]:
            target = target[step]
        key = parts[-1]
        if type(target[key]) is not type(value) or target[key] != value:
            raise ValueError("Unverified transfer")
        target[key] = value
    last["content"] = json.dumps(gold, ensure_ascii=False, indent=2)
    result["teacher_paths"] = list(values)
    return result


def assemble(selected=False, compact=False):
    rows = list(pool())
    rng = random.Random(663)
    groups = defaultdict(list)
    teach = {}
    if selected:
        large = outputs(Path("runs/mine9"), rows, "arith-v2-9b-pair")
        small = outputs(Path("runs/mine4"), rows, "arith-v2-iid")
        for row in rows:
            key = row["case_seed"]
            teach[key] = verified(row, large[key][0], small[key][0])
    for row in rows:
        groups[row["family"]].append(row)
    for family, count in COUNT.items():
        cases = groups[family]
        rng.shuffle(cases)
        if selected:
            cases.sort(key=lambda r: -len(teach[r["case_seed"]]))
        groups[family] = [replace(r, teach.get(r["case_seed"], {})) for r in cases[:count]]
    # Match the positions of long examples and ledgers across all arms.
    slots = [name for name, n in COUNT.items() for _ in range(n)] + ["payslip"] * 48
    rng.shuffle(slots)
    groups["payslip"] = [payslip(820000 + i, ("columns", "ytd")[i % 2]) for i in range(48)]
    for r in generate(48, 172, False):
        if r["family"] not in ("meeting", "statement"):
            r = groups[slots.pop()].pop()
        if compact and r["family"] != "meeting":
            last = r["messages"][-1]
            last["content"] = json.dumps(
                json.loads(last["content"]), ensure_ascii=False, separators=(",", ":")
            )
        yield r


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--select", action="store_true")
    p.add_argument("--compact", action="store_true")
    args = p.parse_args()
    rows = list(assemble(args.select, args.compact))
    if len({r["case_seed"] for r in rows}) != 384:
        raise ValueError("Unexpected curriculum size or duplication")
    with args.dest.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print("total", Counter(r["family"] for r in rows))
    print("verified examples", Counter(r["family"] for r in rows if r.get("teacher_paths")))
    print("verified fields", sum(len(r.get("teacher_paths", [])) for r in rows))


if __name__ == "__main__":
    main()
