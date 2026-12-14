import json
import random

from jsonschema import Draft7Validator

from sys1.contrast_mix import build
from sys1.contrast_pairs import bank_facts, carries, document, indian, pairs
from sys1.curriculum import generate
from sys1.vendor.evaluate import flatten_leaf_paths


def test_footer_changes_only_invoice_inputs():
    base = list(generate(48, 71, False))
    rows = build("footer")
    assert len(rows) == len(base) == 384
    for old, new in zip(base, rows, strict=True):
        assert old["messages"][0] == new["messages"][0]
        assert old["messages"][2] == new["messages"][2]
        changed = old["messages"][1] != new["messages"][1]
        assert changed == (old["family"] == "invoice")
        if changed:
            assert "Round Off" in new["messages"][1]["content"]


def test_flip_pairs_move_exactly_one_label():
    mix = [("bank", "flip", 6), ("invoice", "flip", 6), ("email", "flip", 6)]
    for _, rows, meta, _, _ in pairs("t", mix, 5):
        a, b = rows
        assert document(a["messages"]) == document(b["messages"])
        gold = [flatten_leaf_paths(json.loads(r["messages"][2]["content"])) for r in rows]
        moved = [k for k in gold[0] if gold[0][k] != gold[1][k]]
        assert moved == meta["changed"] == [meta["flipped_path"]]
        assert meta["gold"]["a"] != meta["gold"]["b"]
        for row in rows:
            Draft7Validator(row["schema"]).validate(json.loads(row["messages"][2]["content"]))
            assert [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
            # The request must carry the description that decides the answer.
            assert meta["descriptions"][row["side"]] in row["messages"][1]["content"]


def test_layout_pairs_keep_labels_and_control_uses_new_documents():
    mix = [("bank", "layout", 3), ("invoice", "flip", 3), ("email", "layout", 3)]
    seen = {"t": [], "control": []}
    for name, rows, meta, _, _ in pairs("t", mix, 9, control=True):
        seen[name].append((rows, meta))
    for (rows, meta), (other, extra) in zip(seen["t"], seen["control"], strict=True):
        assert other[0]["messages"] == rows[0]["messages"]
        assert document(other[0]["messages"]) != document(other[1]["messages"])
        assert extra["kind"] == "independent" and extra["gold"] is None
        if meta["kind"] == "layout":
            assert rows[0]["messages"][2] == rows[1]["messages"][2]
            assert rows[0]["schema"] == rows[1]["schema"] and meta["changed"] == []
            assert document(rows[0]["messages"]) != document(rows[1]["messages"])


def test_bank_balances_reconcile_and_amounts_are_exact():
    f = bank_facts(random.Random(3), 9)
    balance = f["opening"]
    for r in f["rows"]:
        balance -= r["sign"] * r["paise"]
        assert balance == r["balance"] and type(r["paise"]) is int
    assert balance == f["closing"]
    assert indian(111986196) == "11,19,861.96" and indian(86196) == "861.96"
    assert carries([1250, 1250]) and not carries([1234, 4321]) and not carries([999])
