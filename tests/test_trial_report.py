import json

import pytest

from sys1 import trial_report
from sys1.vendor.evaluate import flatten_leaf_paths, split_path


def test_payroll_change_per_document(tmp_path, monkeypatch):
    def simulated(folder, rows, name):
        data = {}
        for row in rows:
            obj = json.loads(row["messages"][-1]["content"])
            path = next(p for p in flatten_leaf_paths(obj) if p.lower().endswith("attendance"))
            *keys, leaf = split_path(path)
            target = obj
            for k in keys:
                target = target[k]
            if name == "shifted":
                target[leaf] += 1
            data[row["case_seed"]] = (obj, "stop", 100)
        return data

    monkeypatch.setattr(trial_report, "outputs", simulated)
    a, b = tmp_path / "a", tmp_path / "b"
    for folder, name in ((a, "baseline"), (b, "shifted")):
        folder.mkdir()
        (folder / "config.json").write_text(
            json.dumps({"checkpoint": name, "requested_gpu": "RTX-PRO-6000", "source": "probe"})
        )
    result = trial_report.payroll_diff(a, b)
    assert result["losses"] == 48 and result["gains"] == 0 and result["n"] == 384
    assert result["net_hits_by_field"]["attendance"] == -48
    assert result["interval95_pp"] == [-12.5, -12.5]
    (a / "config.json").write_text('{"requested_gpu":"H100"}')
    with pytest.raises(ValueError, match="conditions"):
        trial_report.payroll_diff(a, b)
