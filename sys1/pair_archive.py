"""Read only the user-provided synthetic training JSONL data from a pinned archive."""

import hashlib
import json
import random
from pathlib import Path
from zipfile import ZipFile

from .curriculum import generate
from .infer import messages

ARCHIVE = Path("data/extraction_pairs.zip")
SHA = "afbf64b18d1e8448fbc02f6435d05b67acec0c95fc2caa7cfa8d43e7f0f40c7a"


def prepare(path=ARCHIVE):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected archive checksum")
    data = {}
    with ZipFile(path) as archive:
        for arm, file in (("twins", "train"), ("control", "control")):
            rows = []
            for line in archive.read(file + ".jsonl").splitlines():
                r = json.loads(line)
                chat = messages(r["context"], r["question"], json.loads(r["json_schema"]))
                chat.append({"role": "assistant", "content": r["ground_truth"]})
                rows.append({"messages": chat, "family": r["source_category"]})
            data[arm] = rows
    data["common"] = list(generate(64, 71, False))
    # Alternatives come only from independent synthetic draws in the same background recipe.
    data["pool"] = list(generate(96, 527, False))
    return data


def positions():
    orders = random.Random(3103)
    blocks = []
    for k in range(64):
        # Keep each generated microbatch together and spread the ZIP mix throughout training.
        batches = [("common", 4 * k + i) for i in range(4)] + [("zip", 2 * k + i) for i in range(2)]
        orders.shuffle(batches)
        blocks.extend(batches)
    return [(name, 2 * k + j) for name, k in blocks for j in range(2)]


def assemble(data, counts, output):
    from .match_tokens import match

    swaps = match(data, counts)
    print("Control background substitutions", swaps)
    reports = {}
    materials = {}
    for arm in ("twins", "control"):
        source = []
        for kind, idx in positions():
            if kind == "zip":
                source.append((arm, idx))
            elif arm == "control" and idx in swaps:
                source.append(("pool", swaps[idx]))
            else:
                source.append(("common", idx))
        used = [counts[k][j] for k, j in source]
        raw = "".join(json.dumps(data[k][j], ensure_ascii=False) + "\n" for k, j in source).encode()
        materials[arm] = raw
        reports[arm] = {
            "sha256": hashlib.sha256(raw).hexdigest(),
            "rows": len(source),
            "tokens": sum(x + y for x, y in used),
            "target_tokens": sum(y for x, y in used),
            "max_len": max(x + y for x, y in used),
            "padded_tokens": sum(
                2 * max(sum(t) for t in used[i : i + 2]) for i in range(0, len(used), 2)
            ),
        }
    for key in ("tokens", "target_tokens", "rows"):
        if reports["twins"][key] != reports["control"][key]:
            raise ValueError(f"Unmatched {key}")
    print(json.dumps(reports, indent=2))
    for arm, raw in materials.items():
        with (output / f"e3-{arm}.jsonl").open("xb") as f:
            f.write(raw)
    return reports
