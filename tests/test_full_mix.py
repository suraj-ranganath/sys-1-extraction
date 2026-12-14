import json

import pytest

from modal_train import lr_factor
from sys1.curriculum import format_chat, leaf
from sys1.full_mix import canonical, combine
from sys1.synthetic import obj


def sample(n):
    chat = format_chat("An invented memo", "How many?", obj({"count": leaf("Items")}), {"count": n})
    return {"family": "memo", "messages": chat}


def test_conflicting_labels_and_distinct_prompts(tmp_path):
    conflict = sample(9)
    other = sample(2)
    other["messages"][1]["content"] = other["messages"][1]["content"].replace("memo", "note")
    path = tmp_path / "training.jsonl"
    path.write_text("\n".join(map(json.dumps, [sample(1), conflict] + [other] * 2)))
    rows, audit = combine([path])
    assert audit["conflicting_keys_excluded"] == 1
    assert audit["unique"] == 1
    assert len(rows) == 8
    assert all(json.loads(r["messages"][-1]["content"])["count"] == 2 for r in rows)


def test_dedup_format_and_lr():
    row = sample(4)
    row["messages"][-1]["content"] = '{"count":4}'
    assert canonical(row) == canonical(sample(4))
    assert lr_factor(20, 100, "constant") == 1
    assert lr_factor(0, 100, "cosine") < lr_factor(2, 100, "cosine") == 1
    assert lr_factor(99, 100, "cosine") == pytest.approx(0.1)
