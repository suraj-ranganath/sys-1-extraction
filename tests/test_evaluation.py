import json
from copy import deepcopy
from dataclasses import replace

import pytest

from sys1.audit import audit, fit_reference
from sys1.infer import parse, read_predictions, request
from sys1.practice import RAW, Example, panels
from sys1.report import repair_gains
from sys1.score import REFERENCE, Scores, compare, event, record


def example(n=12):
    gold = {f"analysis_{i}": i + 1 for i in range(n)}
    schema = {
        "type": "object",
        "required": list(gold),
        "properties": {k: {"type": ["number", "null"], "description": f"field {k}"} for k in gold},
    }
    return Example(
        "example", "image", "invoice", "example", "medium", "hello", "extract", schema, gold
    )


def predictions(rows):
    return {e.id: {"id": e.id, "prediction": deepcopy(e.gold), "seconds": 3} for e in rows}


def test_contract_and_decoding():
    x = example()
    assert record(x, {})["path_set_f1"] == 0
    assert record(x, "bad")["leaf_value_em"] == 0
    assert record(x, x.gold)["strict_json_em"] == 1
    assert parse('Here: {"n": 1}', False) == {"n": 1}
    assert isinstance(parse('Here: {"n": 1}', True), str)
    assert request(x, "m", True, 512, True) == request(
        replace(x, gold={"secret": 111}), "m", True, 512, True
    )
    assert event(80, 0) == 82 and event(80, 30) == event(80, 50) == 72


def test_quirks():
    x = example(1)
    y = replace(x, gold={"analysis_0": None})
    assert record(y, y.gold)["type_precision"] == 0
    assert record(y, y.gold)["schema_compliance"] == 1
    m = record(x, {"analysis_0": 1.0})
    assert m["leaf_value_em"] == 1 and m["strict_json_em"] == 0


def test_last_field_and_diagnosis():
    x = example()
    preds = predictions([x])
    quality = []
    for num in (0, 1, 2):
        if num:
            preds[x.id]["prediction"][f"analysis_{num}"] = 900
        quality.append(Scores.evaluate([x], preds).aggregate()["quality"])
    assert quality == pytest.approx([100, 83.33333, 80.95238])
    before = deepcopy(preds)
    diag = repair_gains(Scores.evaluate([x], preds), preds)
    assert diag["field_matches_valid"]["invoice/field analysis_1"] == {"total": 1, "exact": 0}
    assert diag["leaf_matches_valid"]["invoice/computed"] == {"total": 12, "exact": 10}
    assert diag["strict_leaf_edits"]["invoice"] == {"2": 1}
    gains = {d["repair"]: d["gain_pp"] for d in diag["repairs"]}
    assert gains["family/invoice/computed"] == pytest.approx(0.9 * (100 - quality[2]))
    assert preds == before


def test_bootstrap_and_masses():
    rows = [
        example(3),
        replace(example(3), id="audio", modality="audio", family="call", complexity="hard"),
    ]
    preds = predictions(rows)
    a = Scores.evaluate(rows, preds)
    preds["audio"]["prediction"] = {}
    b = Scores.evaluate(rows, preds)
    metrics = b.aggregate()
    assert metrics["leaf_value_em"] == 40
    assert metrics["strict_json_em"] == 100
    assert "strict_json_em" not in b.grouped("family")["call"]
    d = compare(a, b, n=10)
    assert d["practice"]["leaf_value_em"]["interval95"] == pytest.approx([-60, -60])
    assert d["reference_sensitivity"]["leaf_value_em"]["delta"] == pytest.approx(
        -100 * REFERENCE["audio"] / (REFERENCE["audio"] + REFERENCE["image"])
    )
    with pytest.raises(ValueError):
        compare(a, Scores.evaluate(rows[::-1], preds))


def test_complete_by_id(tmp_path):
    x = example()
    path = tmp_path / "predictions.jsonl"
    row = json.dumps(predictions([x])[x.id]) + "\n"
    for contents in (
        "",
        row + row,
        row.replace("example", "unknown"),
        row.replace('"seconds": 3', '"seconds": -1'),
    ):
        path.write_text(contents)
        with pytest.raises(ValueError):
            read_predictions(path, [x])
    path.write_text(row)
    assert len(read_predictions(path, [x])) == 1


def test_reference_fit():
    result = fit_reference()
    assert result["weights"] == pytest.approx(list(REFERENCE.values()), abs=0.0001)
    assert result["max_residual_pp"] < 0.04


@pytest.mark.skipif(not (RAW / "manifest.json").exists(), reason="fetch practice files first")
def test_pinned_snapshot():
    sets = panels()
    ids = {name: {e.id for e in sample} for name, sample in sets.items()}
    assert ids["smoke"] < ids["screen"] < ids["dev"]
    assert not ids["dev"] & ids["holdout"]
    assert len(ids["screen"]) == len(ids["holdout"]) == 32
    assert len(ids["dev"] | ids["holdout"]) == 130
    layouts = lambda part: {e.layout for e in sets[part] if e.modality == "image"}
    assert not layouts("dev") & layouts("holdout")
    report = audit(sets["all"])
    assert report["ocr_leave_layout_out"] == {"paths": 352, "descriptions": 559}
    assert report["gold_replay"]["quality"] == pytest.approx(98.978211)
    assert report["computed"] == 843 and report["descriptions"] == 42
