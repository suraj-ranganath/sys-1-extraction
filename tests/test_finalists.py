import json
from hashlib import sha256
from pathlib import Path

import pytest

from sys1.finalists import snapshot, value_contributions
from sys1.infer import messages
from sys1.practice import REV, Example
from sys1.score import Scores


def test_contributions_separate_absence_from_zero_and_respect_schema_gate():
    schema = {
        "type": "object",
        "required": ["a", "b"],
        "properties": {"a": {"type": ["null", "integer"]}, "b": {"type": "integer"}},
    }
    gold = {"a": None, "b": 0}
    rows = [
        Example("one", "text", "email", "x", "medium", "", "", schema, gold),
        Example("two", "audio", "meeting", "x", "easy", "", "", schema, gold),
        Example("three", "image", "invoice", "x", "hard", "", "", schema, gold),
    ]
    data = {
        "one": {"prediction": gold, "seconds": 1},
        "two": {"prediction": {"a": 0, "b": 0}, "seconds": 1},
        "three": {"prediction": {"a": None}, "seconds": 1},
    }
    score = Scores.evaluate(rows, data)
    parts = value_contributions(score, data)
    assert parts == pytest.approx({"absent": 100 / 6, "present": 100 / 6, "meeting": 50 / 6})
    assert sum(parts.values()) == pytest.approx(score.aggregate()["leaf_value_em"])


def test_partial_and_incompatible_panels_cannot_enter_ranking(tmp_path):
    folder = tmp_path / "candidate-reserved-schema"
    folder.mkdir()
    row = Example("key", "text", "email", "thread", "medium", "a", "b", {"type": "object"}, {})
    request = [("key", messages("a", "b", row.schema), row.schema)]
    config = {
        "revision": "candidate",
        "model": "/cache/checkpoints/candidate/merged",
        "panel": "holdout",
        "dataset": REV,
        "mode": "schema",
        "max_tokens": 2048,
        "gpu": "RTX-PRO-6000",
        "vllm": "0.29.0",
        "requests_sha256": sha256(json.dumps(request).encode()).hexdigest(),
        "runner_sha256": sha256(Path("modal_eval.py").read_bytes()).hexdigest(),
    }

    def save():
        (folder / "config.json").write_text(json.dumps({"settings": config}))

    save()
    path = folder / "predictions.jsonl"
    path.touch()
    assert snapshot(tmp_path, "candidate", "holdout", [row]) is None
    path.write_text(json.dumps({"id": "key", "prediction": {}, "seconds": 2.0}) + "\n")
    assert snapshot(tmp_path, "candidate", "holdout", [row])["key"]["seconds"] == 2
    config["mode"] = "plain"
    save()
    with pytest.raises(ValueError, match="Protocol mismatch"):
        snapshot(tmp_path, "candidate", "holdout", [row])
