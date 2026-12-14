"""No external clients. Exercise the exact request boundary with a stub worker."""

import json
import re
import sys
from contextlib import nullcontext
from decimal import Decimal
from types import SimpleNamespace

import pytest

from research import transfer_run
from sys1.mining import requests
from sys1.transfer_probe import compare, probe


def test_paired_clean_noisy_records():
    rows = list(probe())
    assert len(rows) == len({x["case_seed"] for x in rows}) == 96
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        left, right = a["messages"][1]["content"], b["messages"][1]["content"]
        assert left != right and left.split() == right.split()
        assert a["messages"][2] == b["messages"][2]
        values = json.loads(a["messages"][2]["content"], parse_float=Decimal)["metrics"]
        assert len(values) == 8
        doc = left.split("\n\nQuestion:")[0].replace(",", "")
        if a["family"] == "wage":
            signed = re.findall(r"\b(PLUS|LESS)\s+.*?\bM ([\d.]+)", doc)
            assert len(signed) == 11
            totals = {
                k: sum(Decimal(x) for kind, x in signed if kind == k) for k in ("PLUS", "LESS")
            }
            assert totals["PLUS"] == values["allCredits"]
            assert totals["LESS"] == values["allRecoveries"]
            assert totals["PLUS"] - totals["LESS"] == values["netWage"]
        else:
            parts = [line.split() for line in doc.splitlines() if re.match(r"^S\d+ ", line)]
            assert len(parts) in (5, 9)
            assert sum(Decimal(row[3]) for row in parts) == values["deducted"]
            assert sum(Decimal(row[6]) for row in parts) == values["billGST"]
            assert all(
                Decimal(row[2]) * int(row[1]) - Decimal(row[3]) == Decimal(row[4]) for row in parts
            )


def test_local_run_guard_and_joint_credit(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "runs").mkdir()
    rows = list(probe())

    def fake(tasks, name, limit):
        assert tasks == requests(rows)
        assert all([m["role"] for m in chat] == ["system", "user"] for _, chat in tasks)
        assert limit == 512
        batch = []
        for x in rows:
            obj = json.loads(x["messages"][2]["content"])
            if name == "changed" and x["variant"] == "wrapped":
                if x["family"] == "wage":
                    obj["metrics"]["daysDue"] += 1
                else:
                    del obj["slipCode"]
            batch.append((x["case_seed"], json.dumps(obj), "stop", 100))
        yield batch

    monkeypatch.setattr(transfer_run, "modal", SimpleNamespace(enable_output=nullcontext))
    monkeypatch.setattr(
        transfer_run,
        "modal_mine",
        SimpleNamespace(
            __file__=__file__,
            GPU="RTX-PRO-6000",
            app=SimpleNamespace(run=lambda **kwargs: nullcontext()),
            predict=SimpleNamespace(remote_gen=fake),
        ),
    )
    for checkpoint in ["reference", "changed"]:
        monkeypatch.setattr(sys, "argv", ["transfer_run.py", checkpoint])
        transfer_run.main()
        with pytest.raises(FileExistsError):
            transfer_run.main()
    a, b = [tmp_path / "runs" / f"e3-transfer-{v}" for v in ["reference", "changed"]]
    result = compare(a, b)
    assert result["correct_both_change"]["wage"]["interval95_pp"] == [-12.5, -12.5]
    assert result["trial_counts"]["wage/both"]["calculated_hits"] == 168
    assert result["trial_counts"]["sale/wrapped"]["valid"] == 0
    assert result["correct_both_change"]["sale"]["lost"] == 192
    cfg = b / "config.json"
    cfg.write_text(json.dumps({**json.loads(cfg.read_text()), "worker_sha256": "changed"}))
    with pytest.raises(ValueError, match="worker"):
        compare(a, b)
