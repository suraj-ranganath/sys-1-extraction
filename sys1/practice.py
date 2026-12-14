"""Pinned challenge practice data. The public SOB dataset is never fetched."""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import httpx
import pyarrow.parquet as pq

REV = "e0a065716e0a3d053f20a59854eaf7f7fbe8499e"
URL = f"https://huggingface.co/datasets/interfaze-ai/system-one-extraction/resolve/{REV}"
RAW = Path("data/raw")
FILES = {
    "manifest.json": "eca13580994693a2cf25f4c1276625d6d33e8f19931198509224451bcfb5f6d7",
    "data/test-00000-of-00001.parquet": "5ce55861157fee7888402864287c6613e51984a7faa3e341c1774958b62b67d0",
    "image/train-00000-of-00001.parquet": "89a62b675dfa21e465accaa6b535db5953a6612de7cef6aab43e3ef4ba40d4da",
    "audio/train-00000-of-00001.parquet": "f9a086a1ae28d65fe02f85e1ffb337743c45e5f044220aaa4816621339fc0518",
}


@dataclass(frozen=True)
class Example:
    id: str
    modality: str
    family: str
    layout: str
    complexity: str
    context: str
    question: str
    schema: dict
    gold: dict


def local(name: str) -> Path:
    return RAW / name.replace("/", "_")


def verify(fetch=False):
    for name, digest in FILES.items():
        path = local(name)
        if fetch and not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            r = httpx.get(f"{URL}/{name}", follow_redirects=True, timeout=90)
            r.raise_for_status()
            if sha256(r.content).hexdigest() != digest:
                raise ValueError(f"Unexpected download for {name}")
            path.write_bytes(r.content)
        if not path.exists() or sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Missing or changed {path}. Restore with uv run python -m sys1.practice after moving any changed file."
            )


def load() -> list[Example]:
    verify()
    rows = []
    for name in FILES:
        if not name.endswith(".parquet"):
            continue
        modality = name.split("/")[0].replace("data", "text")
        for x in pq.read_table(local(name)).to_pylist():
            rows.append(
                Example(
                    x["record_id"],
                    modality,
                    x["source_category"],
                    x["layout"],
                    x["schema_complexity"],
                    x["context"],
                    x["question"],
                    json.loads(x["json_schema"]),
                    json.loads(x["ground_truth"]),
                )
            )
    manifest = json.loads(local("manifest.json").read_text())
    if len(rows) != manifest["records"] or {x.id for x in rows} != set(manifest["record_sha256"]):
        raise ValueError("Practice records do not match manifest")
    return rows


# Each tuple is (held back, rapid screen). Dev contains screen and remaining examples.
QUOTAS = {
    "modern": (10, 0),
    "debit_credit_cols": (15, 0),
    "classic_gst": (0, 5),
    "ledger_long": (0, 4),
    "narration_table": (0, 8),
    "order_thread": (4, 8),
    "order_call": (1, 2),
    "support_call": (1, 2),
    "ami": (1, 3),
}


def panels() -> dict[str, list[Example]]:
    groups = defaultdict(list)
    for ex in load():
        groups[ex.layout].append(ex)
    if set(groups) != set(QUOTAS):
        raise ValueError("Unexpected practice layouts")
    hold, screen, extra = [], [], []
    for layout, (n, k) in QUOTAS.items():
        group = sorted(groups[layout], key=lambda ex: ex.id)
        hold.extend(group[:n])
        screen.extend(group[n : n + k])
        extra.extend(group[n + k :])
    # Interleave layouts so a partial run exercises every family early.
    screen.sort(
        key=lambda ex: (
            sum(y.id < ex.id for y in groups[ex.layout]) - QUOTAS[ex.layout][0],
            ex.layout,
        )
    )
    dev = screen + extra
    return {"smoke": screen[:7], "screen": screen, "dev": dev, "holdout": hold, "all": dev + hold}


if __name__ == "__main__":
    verify(fetch=True)
    for key, rows in panels().items():
        print(key, len(rows), dict(Counter(r.family for r in rows)))
