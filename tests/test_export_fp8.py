import hashlib
import json

import pytest

from research.export_fp8 import record_lineage


def test_parent_chain(tmp_path):
    parent = tmp_path / "base"
    child = tmp_path / "e3-new"
    parent.mkdir()
    child.mkdir()
    source = "/cache/checkpoints/base/merged"
    base = {"run": "base", "path": source, "model": "Qwen/Qwen3.5-9B", "revision": "c" * 40}
    raw = json.dumps({"run": "e3-new", "model": source, "revision": "base", "steps": 80})
    (child / "trial.json").write_text(raw)
    (parent / "trial.json").write_text(json.dumps(base | {"revision": "wrong"}))
    with pytest.raises(ValueError):
        record_lineage(child)
    (parent / "trial.json").write_text(json.dumps(base))
    result = record_lineage(child)
    assert result == record_lineage(child)
    assert result["training_input"] == source
    assert result["model"] == base["model"]
    assert result["parent_trial"] == base
    assert result["raw_trial_sha256"] == hashlib.sha256(raw.encode()).hexdigest()
    assert (child / "e3-raw-trial.json").read_text() == raw
