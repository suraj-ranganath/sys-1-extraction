import json

import pytest

from sys1.latency import protocol, summarize
from sys1.practice import Example


def sample(tmp_path, name="one"):
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    rows = [
        Example(str(i), "image", family, "a", "medium", "test", "ask", schema, {"n": 1})
        for i, family in enumerate(["invoice", "statement", "statement"])
    ]
    folder = tmp_path / name
    folder.mkdir()
    settings = {**protocol(rows, "test"), "revision": "v1", "model": "m"}
    (folder / "config.json").write_text(json.dumps({"settings": settings}))
    records = [
        {
            "id": row.id,
            "prediction": row.gold,
            "seconds": 2**i,
            "device": "NVIDIA RTX PRO 6000",
            "vllm": settings["vllm"],
            "finish": "length" if i == 2 else "stop",
            "raw": "sensitive",
        }
        for i, row in enumerate(rows)
    ]
    (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records[::-1]))
    return rows, folder


def test_timing_is_request_weighted_and_aggregate_only(tmp_path):
    rows, folder = sample(tmp_path)
    out = summarize([folder], rows, "test")["runs"]["one"]
    assert (out["mean_s"], out["p50_s"], out["p95_s"]) == (2.333333, 2, 3.8)
    assert out["schema_valid"] == 3 and out["truncated"] == 1
    assert out["by_family"]["statement"]["mean_s"] == 3.0
    assert "sensitive" not in json.dumps(out)


def test_comparison_checks_requests_and_worker(tmp_path):
    rows, folder = sample(tmp_path)
    with pytest.raises(ValueError, match="protocol"):
        summarize([folder], rows[::-1], "test")
    _, second = sample(tmp_path, "two")
    path = second / "predictions.jsonl"
    path.write_text(path.read_text().replace("RTX PRO 6000", "H200"))
    with pytest.raises(ValueError, match="hardware"):
        summarize([folder, second], rows, "test")
