"""Regenerate teacher disagreement counts and check the exact training files offline."""

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from .mining import focus, pool
from .selective import assemble, outputs, verified
from .vendor.evaluate import flatten_leaf_paths


def label(path):
    return (
        path.lower()
        .replace("_", "")
        .replace(".", "")
        .removeprefix("analysis")
        .removeprefix("computedfigures")
    )


def audit():
    rows = list(pool())
    large = outputs(Path("runs/mine9"), rows, "arith-v2-9b-pair")
    small = outputs(Path("runs/mine4"), rows, "arith-v2-iid")
    counts = defaultdict(Counter)
    for row in rows:
        key = row["case_seed"]
        teacher, student = large[key][0], small[key][0]
        if not teacher or not student:
            continue
        a, b = map(flatten_leaf_paths, (teacher, student))
        accepted = verified(row, teacher, student)
        for path, y in focus(row).items():
            metric = counts[row["family"] + "/" + label(path)]
            metric["n"] += 1
            metric["teacher"] += a.get(path) == y
            metric["student"] += b.get(path) == y
            metric["gains"] += a.get(path) == y and b.get(path) != y
            metric["losses"] += a.get(path) != y and b.get(path) == y
            metric["eligible"] += path in accepted

    report = {
        "documents": len(rows),
        "both_parsed": sum(bool(large[k][0] and small[k][0]) for k in large),
        "focus_fields": dict(sorted(counts.items())),
        "datasets": {},
    }
    for name in ("random", "select", "compact"):
        samples = list(assemble(name != "random", name == "compact"))
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples).encode()
        digest = hashlib.sha256(data).hexdigest()
        cfg = json.loads(Path(f"runs/v3-{name}/train.json").read_text())
        if digest != cfg["dataset_sha256"]:
            raise ValueError(f"Could not reproduce {name}")
        report["datasets"][name] = digest
        if name == "select":
            report["selected_cases"] = Counter(
                r["family"] for r in samples if r.get("teacher_paths")
            )
            report["selected_fields"] = Counter(
                r["family"] + "/" + label(p) for r in samples for p in r.get("teacher_paths", [])
            )
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
