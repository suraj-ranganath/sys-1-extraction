import json

import pytest

from sys1 import ledger
from sys1.practice import REV, Example
from sys1.report import summarize


def test_report_and_ledger(tmp_path, monkeypatch):
    folder = tmp_path / "candidate"
    folder.mkdir()
    cfg = {
        "settings": {
            "model": "some/model",
            "revision": "v1",
            "dataset": REV,
            "panel": "toy",
            "mode": "plain",
        },
        "git": "aa2233",
    }
    rows = [
        Example(
            "i",
            "image",
            "invoice",
            "form",
            "medium",
            "a",
            "b",
            {"type": "object", "properties": {"n": {"type": "number"}}, "required": ["n"]},
            {"n": 5},
        )
    ]
    monkeypatch.setattr(ledger, "panels", lambda: {"toy": rows})
    (folder / "config.json").write_text(json.dumps(cfg))
    (folder / "predictions.jsonl").write_text(
        json.dumps({"id": "i", "prediction": {"n": None}, "seconds": 5})
    )
    _, report = summarize(folder, {"toy": rows}, diagnose=True)
    assert report["invalid_ids"] == ["i"]
    assert report["repairs"][0]["gain_pp"] == pytest.approx(90)
    tsv = tmp_path / "ledger.tsv"
    tsv.write_text(ledger.LEDGER.read_text().splitlines()[0] + "\n")
    ledger.record_trial(folder, "-", "reject", tsv)
    assert "some/model@v1" in tsv.read_text()
    with pytest.raises(ValueError):
        ledger.record_trial(folder, "-", "rerun", tsv)


def test_effects_counts_invalid_rows_and_checks_protocol(tmp_path, monkeypatch):
    from sys1 import effects

    schema = {
        "type": "object",
        "required": ["analysisTotal", "ref"],
        "properties": {
            "analysisTotal": {"type": "number", "description": "Total"},
            "ref": {"type": "string"},
        },
    }
    rows = [
        Example(
            i,
            "image",
            "invoice",
            "form",
            "hard",
            "source",
            "task",
            schema,
            {"analysisTotal": 100, "ref": "OK"},
        )
        for i in ("screen_row", "extension_row")
    ]
    monkeypatch.setattr(effects, "panels", lambda: {"screen": rows[:1], "dev": rows})
    cfg = {
        "panel": "dev",
        "mode": "schema",
        "dataset": REV,
        "gpu": "RTX-PRO-6000",
        "vllm": "0.29",
        "max_tokens": 2048,
        "runner_sha256": "hash",
        "requests_sha256": "q",
    }
    folders = [tmp_path / "base", tmp_path / "trial"]
    for i, folder in enumerate(folders):
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"settings": cfg}))
        records = [
            {
                "id": e.id,
                "prediction": e.gold if j == i else {"ref": "OK"},
                "seconds": 2,
                "finish": "stop",
                "usage": {"completion_tokens": 10},
            }
            for j, e in enumerate(rows)
        ]
        (folder / "predictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    trial = effects.paired(*folders)
    assert trial["dev"]["leaf_counts"]["direct"] == {
        "total": 2,
        "gains": 1,
        "losses": 1,
        "base": 1,
        "trial": 1,
    }
    assert trial["extension"]["leaf_counts"]["computed"]["gains"] == 1
    assert trial["extension"]["perfect_gained"] == 1
    assert trial["dev"]["delta_95"]["event_proxy"][0] == 0
    cfg["requests_sha256"] = "another"
    (folders[1] / "config.json").write_text(json.dumps({"settings": cfg}))
    with pytest.raises(ValueError, match="requests_sha256"):
        effects.paired(*folders)


def test_numeric_diagnostic():
    from sys1.effects import literals, numeric_group

    seen = literals("GST 18% 90,000.10 Rs. 1,80,145.50  200.  -5632.00  ID34 3.4567")
    assert numeric_group(180145.5, seen) == "present_ge100"
    assert numeric_group(90000.1, seen) == "present_ge100"
    assert numeric_group(-5632, seen) == "present_ge100"
    assert numeric_group(5632, seen) == "absent_ge100"
    assert numeric_group(18, seen) == "present_lt100"
    assert numeric_group(34, seen) == "absent_lt100"
    assert numeric_group(0, seen) == "below_2"
    assert numeric_group(None, seen) == "non_numeric"
    assert numeric_group("200", seen) == "non_numeric"


@pytest.mark.parametrize("other_modality", ["image", "audio"])
def test_attribution_is_additive_with_audio_and_latency_cap(other_modality):
    import numpy as np

    from sys1.effects import attribution
    from sys1.score import Scores

    rows = [
        Example("a", "audio", "call", "x", "easy", "", "", {}, {}),
        Example("b", other_modality, "other", "x", "hard", "", "", {}, {}),
    ]
    left = Scores(rows, np.zeros((2, 7)), np.array([29, 31]))
    right = Scores(rows, np.ones((2, 7)), np.array([17, 19]))
    points = attribution(left, right)
    assert points["speed"] == 4
    assert ("strict_json_em" in points["quality_by_metric"]) == (other_modality == "image")
    for key in ("quality_by_family", "quality_by_metric"):
        assert sum(points[key].values()) + points["speed"] == pytest.approx(94)
    # Audio contributes only to the six shared metrics.
    expected = 90 / 4 * (6 / 7 if other_modality == "image" else 1)
    assert points["quality_by_family"]["call"] == pytest.approx(expected)


def test_transfer_only_swaps_selected_predictions():
    from sys1.transfer import swap

    rows = [Example(f, "text", f, "example", "easy", "", "", {}, {}) for f in ("email", "invoice")]

    def item(n):
        return {"prediction": {"number": n, "analysis": {"total": n}}, "seconds": n}

    student = {r.id: item(1) for r in rows}
    teacher = {r.id: item(2) for r in rows}
    copied, changes = swap(rows, student, teacher, "email")
    assert changes == 1
    assert copied["email"] == {"prediction": {"number": 1, "analysis": {"total": 2}}, "seconds": 1}
    assert copied["invoice"] == student["invoice"]
    assert student["email"] == item(1)
