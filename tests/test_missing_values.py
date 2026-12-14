import json
import random
from datetime import date

from sys1.missing_values import (
    CHECK,
    FAMILIES,
    call_facts,
    call_fields,
    email_facts,
    email_fields,
    invoice_facts,
    invoice_fields,
    pairs,
    settled,
    spoken,
)
from sys1.vendor.evaluate import flatten_leaf_paths


def answers(rows):
    return [flatten_leaf_paths(json.loads(r["messages"][2]["content"])) for r in rows]


def test_absent_twins_move_only_the_switched_labels_to_null():
    seen = set()
    for rows, meta in pairs(CHECK, 7):
        a, b = answers(rows)
        moved = FAMILIES[meta["family"]][5][meta["switch"]][1]
        changed = [k for k in {*a, *b} if a.get(k) != b.get(k)]
        assert bool(changed) == bool(moved)
        assert rows[0]["messages"][1] != rows[1]["messages"][1]
        assert rows[0]["schema"] == rows[1]["schema"]
        if meta["switch"] in {"ship", "micr", "advance", "po", "buyer_gstin"}:
            absent = answers([r for r in rows if not r["present"]])[0]
            present = answers([r for r in rows if r["present"]])[0]
            assert all(absent.get(k) is None for k in changed if k in absent)
            assert all(present[k] is not None for k in changed if k in present)
        seen.add((meta["family"], meta["switch"]))
    assert {
        ("invoice", "ship"),
        ("email", "revised"),
        ("call", "relative"),
        ("bank", "micr"),
    } <= seen


def test_order_sums_follow_the_final_items():
    for seed in range(40):
        f = email_facts(random.Random(seed))
        spec = email_fields(f)
        live = [x for x in settled(f) if not x["gone"]]
        assert spec["total_units"][3] == sum(x["final_qty"] for x in live)
        paise = sum(x["final_qty"] * x["final_rate"] for x in live)
        assert round(spec["order_value"][3] * 100) == paise
        assert spec["items_cancelled"][3] == int(f["has"]["cancel"])
        assert (spec["initial_delivery_date"][3] is None) == (not f["has"]["revised"])
        assert (spec["cancelled_value"][3] == 0) == (not f["has"]["cancel"])


def test_call_dates_and_advance():
    for seed in range(40):
        f = call_facts(random.Random(seed))
        spec = call_fields(f)
        agreed = date.fromisoformat(spec["delivery_date"][3])
        assert (agreed - f["today"]).days == spec["days_until_delivery"][3] == f["days"]
        assert (spec["advance_inr"][3] is None) == (not f["has"]["advance"])
        if not f["has"]["price"]:
            assert spec["discount_saving"][3] == 0
    assert spoken(date(2026, 5, 22)) == "22nd May 2026"
    assert spoken(date(2026, 6, 11)) == "11th June 2026"


def test_invoice_tax_split_and_zero_fields():
    for seed in range(40):
        f = invoice_facts(random.Random(seed))
        spec = invoice_fields(f)
        tax = sum(x["tax"] for x in f["lines"])
        if f["inter"]:
            assert spec["sgst_total"][3] is None and round(spec["igst_total"][3] * 100) == tax
        else:
            assert spec["igst_total"][3] is None
            assert round(spec["cgst_total"][3] * 100) + round(spec["sgst_total"][3] * 100) == tax
        if all(x["disc"] == 0 for x in f["lines"]):
            assert spec["discount_total"][3] == 0
        assert spec["gst_at_18"][3] is not None


def test_stage_keeps_pairs_together_and_adds_two_earlier_rows_after_three_pairs(tmp_path):
    from sys1.missing_values import REPLAY, stage

    focus = [{"pair": f"p{i // 2}", "side": "ab"[i % 2]} for i in range(24)]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in focus))
    old = [{"family": k, "n": i} for k, n in REPLAY.items() for i in range(n + 3)]
    replay = tmp_path / "replay.jsonl"
    replay.write_text("".join(json.dumps(r) + "\n" for r in old))
    rows = stage(tmp_path, replay, 5)
    assert [r for r in rows if "pair" in r] == focus
    assert len(rows) == 24 + 8
    for start in range(0, len(rows), 8):
        block = rows[start : start + 8]
        assert all("pair" in r for r in block[:6]) and all("family" in r for r in block[6:])
        assert [r["pair"] for r in block[:6:2]] == [r["pair"] for r in block[1:6:2]]
    assert rows == stage(tmp_path, replay, 5)


def test_tally_counts_nulls_wrong_nulls_and_exact_documents():
    from types import SimpleNamespace

    from sys1.field_counts import tally

    def leaf(text):
        return {"type": ["number", "null"], "description": text}

    schema = {
        "type": "object",
        "properties": {
            "advance": leaf("Advance payment as a percentage. Use null if not stated."),
            "units": leaf("Sum of the final quantities of items not cancelled."),
            "saving": leaf("Total saving; 0 if none."),
        },
    }
    gold = {"advance": None, "units": 12, "saving": 0}
    rows = [
        SimpleNamespace(id=i, family=f, modality=m, schema=schema, gold=gold)
        for i, f, m in [("a", "email", "text"), ("b", "call", "audio"), ("c", "meeting", "audio")]
    ]
    predictions = {
        "a": {"prediction": dict(gold)},
        "b": {"prediction": {"advance": 0, "units": None, "saving": 0}},
        "c": {"prediction": {}},
    }
    t = tally(rows, predictions)
    assert (t["gold nulls", "hit"], t["gold nulls", "all"]) == (1, 2)
    assert (t["unit sums", "hit"], t["unit sums", "all"]) == (1, 2)
    assert (t["zero if none", "hit"], t["zero if none", "all"]) == (2, 2)
    assert t["wrong nulls"] == 1 and t["exact"] == 1
