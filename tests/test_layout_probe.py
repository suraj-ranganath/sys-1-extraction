import hashlib
import json
import re
import sys
from collections import Counter
from datetime import date, datetime
from decimal import Decimal

import pytest
from jsonschema import Draft7Validator

from sys1 import layout_probe
from sys1.mining import requests

TEMPLATE = """Seller {quote}
{original}
Buyer {po} for {old_date}
Cancel only {drop}
Renegotiate {deal} to INR {rate}
Confirmed lines
{final}
Ship to {city} on {new_date}"""


@pytest.fixture
def path(tmp_path):
    file = tmp_path / "neon.json"
    file.write_text(json.dumps([f"Conversation {i}\n{TEMPLATE}" for i in range(8)]))
    return file


def read_items(block):
    items = {}
    for line in block.splitlines():
        name, qty, price = line.split(" | ")
        items[name] = int(qty.split()[0]), Decimal(price.split()[1].replace(",", ""))
    assert len(items) == len(block.splitlines())
    return items


def as_date(raw):
    return date.fromisoformat(raw) if "-" in raw else datetime.strptime(raw, "%d %b %Y").date()


def test_fresh_probe_and_recompute_from_rendered_documents(path):
    rows = list(layout_probe.probe(path))
    assert rows == list(layout_probe.probe(path))
    assert len({r["case_seed"] for r in rows}) == len(rows) == 48
    assert len({r["messages"][1]["content"] for r in rows}) == 48
    assert Counter((r["layout"], r["difficulty"]) for r in rows) == {
        (f"layout-{i}", d): 2 for i in range(1, 9) for d in ("easy", "medium", "hard")
    }
    for row, (key, chat) in zip(rows, requests(rows), strict=True):
        assert key == row["case_seed"]
        assert [m["role"] for m in chat] == ["system", "user"]
        context = chat[1]["content"].split("\n\nQuestion:")[0]
        assert "{" not in context and "}" not in context
        schema = json.loads(
            chat[1]["content"].split("matching this schema:\n")[1].split("\n\nReturn ONLY")[0]
        )
        answer = row["messages"][2]["content"]
        assert row["messages"][2]["role"] == "assistant" and answer not in chat[1]["content"]
        Draft7Validator(schema).validate(json.loads(answer))
        gold = json.loads(answer, parse_float=Decimal)
        m = re.fullmatch(
            r"Context:\nConversation \d\nSeller QT-\d+\n(.+?)\nBuyer (PO-\d+) for ([^\n]+)"
            r"\nCancel only ([^\n]+)\nRenegotiate (.+?) to INR ([\d,.]+)"
            r"\nConfirmed lines\n(.+?)\nShip to (.+?) on (.+)",
            context,
            re.DOTALL,
        )
        before, po, old, drop, deal, rate, after, city, new = m.groups()
        orig, final = read_items(before), read_items(after)
        assert set(orig) - {drop} == set(final)
        assert {k for k in final if final[k] != orig[k]} == {deal}
        assert all(final[k][0] == orig[k][0] for k in final)
        assert orig[deal][1] > final[deal][1] == Decimal(rate.replace(",", ""))
        assert as_date(old) < as_date(new)
        value = sum(q * p for q, p in final.values())
        removed = orig[drop][0] * orig[drop][1]
        assert gold == {
            "active_po": po,
            "superseded_po": None,
            "delivery_city": city,
            "original_delivery_date": as_date(old).isoformat(),
            "final_delivery_date": as_date(new).isoformat(),
            "advance_percent": None,
            "computed_figures": {
                "final_units": sum(q for q, _ in final.values()),
                "final_value": value,
                "removed_line_value": removed,
                "savings": sum(q * p for q, p in orig.values()) - removed - value,
            },
        }


@pytest.mark.parametrize("bad", ["{city}", "{other}", "{po!s}", "{drop.__class__}", "{{}}", "{"])
def test_refuse_extra_or_malformed_fields_before_yield(path, bad):
    items = json.loads(path.read_text())
    items[-1] += bad
    path.write_text(json.dumps(items))
    with pytest.raises(ValueError, match="placeholder"):
        next(layout_probe.probe(path))


def test_bad_template_set(path):
    items = json.loads(path.read_text())
    for invalid in (
        items[:-1],
        items + [TEMPLATE],
        [TEMPLATE] * 8,
        items[:-1] + [None],
        items[:-1] + [TEMPLATE.replace("{quote}", "")],
    ):
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            list(layout_probe.probe(path))


def test_scoring_cli_validates_source_fingerprint_and_null_fields(
    path, tmp_path, monkeypatch, capsys
):
    rows = list(layout_probe.probe(path))
    meta = {
        "checkpoint": "example",
        "source": "layout",
        "n": 48,
        "sha256": hashlib.sha256(json.dumps(requests(rows)).encode()).hexdigest(),
    }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(meta))
    with (tmp_path / "outputs.jsonl").open("w") as out:
        for i, row in enumerate(rows):
            result = json.loads(row["messages"][-1]["content"])
            if i == 0:
                result["computed_figures"]["savings"] += 1
                result["superseded_po"] = result["active_po"]
            if i == 1:
                del result["advance_percent"]
            finish = "length" if i == 2 else "stop"
            print(json.dumps([row["case_seed"], json.dumps(result), finish, 10]), file=out)
    monkeypatch.setattr(
        sys, "argv", ["layout_probe", str(tmp_path), "example", "--templates", str(path)]
    )
    layout_probe.main()
    report = json.loads(capsys.readouterr().out)
    assert report["total"] == {
        "records": 48,
        "valid": 46,
        "truncated": 1,
        "tokens": 480,
        "direct_hits": 275,
        "direct_total": 288,
        "calculated_hits": 183,
        "calculated_total": 192,
        "all_correct": 45,
    }
    assert report["field_hits"]["superseded_po"] == report["field_hits"]["savings"] == 45
    assert report["field_hits"]["advance_percent"] == 46
    assert report["by_layout"]["layout-1"]["all_correct"] == 5
    assert report["by_difficulty"]["easy"]["all_correct"] == 13
    with pytest.raises(ValueError, match="checkpoint"):
        layout_probe.evaluate(tmp_path, "wrong", path)
    config.write_text(json.dumps({**meta, "source": "probe"}))
    with pytest.raises(ValueError, match="layout"):
        layout_probe.evaluate(tmp_path, "example", path)
    config.write_text(json.dumps(meta))
    path.write_text(path.read_text().replace("Conversation", "Negotiation"))
    with pytest.raises(ValueError, match="prompts"):
        layout_probe.evaluate(tmp_path, "example", path)
