import json
from dataclasses import replace
from datetime import date
from decimal import Decimal

from sys1.bank import (
    SPECS,
    TEST,
    TRAIN,
    Entry,
    calculations,
    curriculum,
    render,
    simulate,
    statement,
    totals,
    transfer,
)
from sys1.vendor.evaluate import flatten_leaf_paths


def test_inclusive_signed_totals_and_december_boundary():
    doc = simulate(121, 6)
    rows = (
        Entry(date(2025, 12, 1), "UPI", "UPI/02", "02", -500000, 500000),
        Entry(date(2025, 12, 2), "UPI", "UPI/03", "03", 1000000, 1500000),
        Entry(date(2025, 12, 3), "SMS", "SMS ALERT FEE", "", -1234, 1498766),
        Entry(date(2026, 1, 1), "ATM", "ATM WDL/24", "07", -1000000, 498766),
        Entry(date(2026, 1, 2), "NEFT", "NEFT CR", "N0", 499999, 998765),
        Entry(date(2026, 2, 1), "IMPS", "IMPS/200", "200", 750001, 1748766),
    )
    doc = replace(doc, start=date(2025, 12, 1), end=date(2026, 2, 28), opening=1000000, rows=rows)
    assert totals(doc) == (1000000, 3, 3, 1501234, 2250000, 1748766)
    assert calculations(doc) == {
        "upi": 5000,
        "other": 10012.34,
        "first": 5012.34,
        "second": 4999.99,
        "atm": 10000,
        "fees": 12.34,
        "debits": 2,
        "large": 2,
        "delta": 7487.66,
        "credit": 10000,
        "big_date": "2026-01-01",
        "low": 4987.66,
        "low_date": "2026-01-01",
    }
    assert calculations(doc, 5001, 10001)["debits"] == 1
    assert calculations(doc, 5001, 10001)["large"] == 0


def test_every_reference_and_movement_survives_each_renderer():
    for i, layout in enumerate(TRAIN + TEST):
        doc = simulate(8895 + i, 124)
        text = render(doc, layout)
        last = doc.opening
        for entry in doc.rows:
            assert entry.ref in text and entry.narration in text
            assert last + entry.change == entry.after
            last = entry.after
        assert "Page No. 2" in text
        before, _, _, dr, cr, end = totals(doc)
        assert end == before - dr + cr
        targets = calculations(doc)
        assert set(targets) == set(SPECS)
        assert (Decimal(str(targets["upi"])) + Decimal(str(targets["other"]))) * 100 == dr


def test_transfer_has_two_independent_layouts_per_case():
    datasets = list(transfer())
    assert len(datasets) == 64
    for x, y in zip(datasets[::2], datasets[1::2], strict=True):
        assert x["case_seed"] == y["case_seed"]
        assert x["layout"] != y["layout"]
        assert x["messages"][1] != y["messages"][1]
        assert x["messages"][-1] == y["messages"][-1]
        assert x["operations"] == y["operations"]
        flat = flatten_leaf_paths(json.loads(x["messages"][-1]["content"]))
        assert set(flat) == set(x["operations"])
        assert len(set(x["operations"].values()) & set(SPECS)) == 8
    assert {x["case_seed"] for x in datasets}.isdisjoint(x["case_seed"] for x in curriculum(5))


def test_focus_ties_balance_and_direction_to_exact_reference():
    row = statement(144, n=26, layout="ocr", focus=True)
    prompt = row["messages"][1]["content"]
    obj = flatten_leaf_paths(json.loads(row["messages"][2]["content"]))
    vals = {row["operations"][k]: v for k, v in obj.items()}
    t = next(
        t for t in simulate(144, 26).rows if t.ref and ("reference " + t.ref + " from") in prompt
    )
    assert vals["direction"] == ("Debit" if t.change < 0 else "Credit")
    assert vals["after_ref"] == t.after / 100


def test_transfer_worker_and_grader_stay_separate():
    from copy import deepcopy

    import pytest

    from research.bank_transfer import score, task

    rows = list(transfer())
    sample = deepcopy(rows[0])
    chat, schema = task(sample)
    assert [m["role"] for m in chat] == ["system", "user"]
    sample["messages"][-1]["content"] = "unused reference"
    sample["private"] = "unused metadata"
    assert task(sample) == (chat, schema)
    outputs = [
        {"index": i, "raw": r["messages"][2]["content"], "finish": "stop"}
        for i, r in enumerate(rows)
    ]
    report = score(rows, outputs)
    assert report["counts"]["all"]["whole"] == 64
    assert report["counts"]["all"]["calculated_correct"] == 512
    assert report["pairs"] == {
        "both_whole": 32,
        "accounts": 32,
        "stable": 256,
        "both_correct": 256,
        "calculated": 256,
    }
    outputs[0]["finish"] = "length"
    outputs[1]["raw"] = "{"
    report = score(rows, outputs)
    assert report["counts"]["all"]["valid"] == 62
    assert report["pairs"]["both_correct"] == 248
    with pytest.raises(ValueError, match="Incomplete"):
        score(rows, outputs[:-1])
    with pytest.raises(ValueError, match="reordered"):
        score(rows, outputs[::-1])


def test_balanced_replay_and_no_repeated_reference_seed():
    import pytest

    from sys1.bank import mixed

    with pytest.raises(ValueError, match="original broad"):
        list(mixed(b"untrusted dataset", steps=5))
    assert len(list(curriculum(5))) == 28
    with pytest.raises(ValueError, match="multiples"):
        list(curriculum(7))
