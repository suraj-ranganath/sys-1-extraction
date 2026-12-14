import hashlib
import json
import random
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

import pytest

from sys1 import ocr
from sys1.vendor.evaluate import flatten_leaf_paths


def values(chat):
    gold = flatten_leaf_paths(json.loads(chat[-1]["content"], parse_float=Decimal))
    return {
        re.sub("^(analysis|computedfigures)", "", k.lower().replace("_", "").replace(".", "")): v
        for k, v in gold.items()
    }


def number(s):
    return Decimal(s.replace(",", ""))


def test_approved_amounts_and_fy_are_independent():
    seen = Counter()
    for seed in range(80):
        chat = ocr.salary(random.Random(seed), "revision")
        doc = chat[1]["content"].split("\n\nQuestion:")[0]
        rows = re.findall(
            r"^([\d,.]+)[\t |]+(CR|DR)[\t |]+(.+?)[\t |]+([\d,.]+)[\t |]+([\d,.]+)$",
            doc,
            re.MULTILINE,
        )
        assert 4 <= len(rows) <= 14
        credits = [row for row in rows if row[1] == "CR"]
        debits = [row for row in rows if row[1] == "DR"]
        earned = sum(number(row[3]) for row in credits)
        held = sum(number(row[3]) for row in debits)
        old = sum(number(row[0]) for row in credits)
        assert old < earned
        assert old == number(re.search(r"former gross Rs ([\d,]+(?:\.\d{2})?)", doc)[1])
        rounding = re.search(r"Round off to net wage ([-\d,.]+)", doc)
        roster, loss = map(int, re.search(r"Roster (\d+) days  Loss of pay (\d+)", doc).groups())
        expected = {
            "periodearnings": earned,
            "withheld": held,
            "amountpaid": earned - held + (number(rounding[1]) if rounding else 0),
            "revisiongain": earned - old,
            "paydays": roster - loss,
            "debitheads": sum(number(v[3]) > 0 for v in debits),
            "creditheads": sum(number(v[3]) > 0 for v in credits),
            "leadingdeduction": min(debits, key=lambda x: (-number(x[3]), x[2]))[2],
            "fyearnings": sum(number(v[4]) for v in credits),
            "fyrecoveries": sum(number(v[4]) for v in debits),
        }
        gold = values(chat)
        assert "revisiongain" in gold
        for k, v in expected.items():
            if k in gold:
                assert gold[k] == v
                seen[k] += 1
        for x in re.findall(r"Month gross ([\d,.]+)   Employee deductions ([\d,.]+)", doc):
            assert list(map(number, x)) == [earned, held]
    assert len(seen) == 10 and min(seen.values()) > 12


def test_invoice_money_from_ocr():
    for seed in range(60):
        chat = ocr.invoice(random.Random(seed), "counter", 10)
        doc = chat[1]["content"].split("\n\nQuestion:")[0]
        rows = re.findall(
            r"^\d+\) .+? \(\d+\)    (\d+) x ([\d,.]+)\n(?:  Price reduction ([\d,.]+)\n)?"
            r"  Net base ([\d,.]+)    (?:IGST|CGST \+ SGST) @ combined (\d+)%  ([\d,.]+)(?: \+ ([\d,.]+))?$",
            doc,
            re.MULTILINE,
        )
        assert len(rows) == 10
        rebates = Decimal(0)
        bases, rates, taxes = [], [], []
        for qty, price, reduction, base, rate, tax, half in rows:
            discount = int(qty) * number(price) - number(base)
            assert discount >= 0
            if reduction:
                assert discount == number(reduction)
            rebates += discount
            bases.append(number(base))
            rates.append(int(rate))
            divisor = 200 if half else 100
            piece = (number(base) * int(rate) / divisor).quantize(
                Decimal(".01"), rounding=ROUND_HALF_UP
            )
            assert piece == number(tax)
            if half:
                assert piece == number(half)
            taxes.append(piece * (2 if half else 1))
        adjustment = re.search(r"Round off ([-\d,.]+)", doc)
        assert sum(bases) + sum(taxes) + (number(adjustment[1]) if adjustment else 0) == number(
            re.search(r"Grand total INR ([\d,.]+)", doc)[1]
        )
        gold = values(chat)
        expected = {
            "rebates": rebates,
            "aggregatetax": sum(taxes),
            "taxbase": sum(bases),
            "smallratesales": sum(v for v, p in zip(bases, rates, strict=True) if p <= 5),
            "topslabsales": sum(v for v, p in zip(bases, rates, strict=True) if p == max(rates)),
            "standardtax": sum(v for v, p in zip(taxes, rates, strict=True) if p == 18),
        }
        for k, v in expected.items():
            if k in gold:
                assert gold[k] == v


def test_replay_is_pinned_and_excludes_payroll(tmp_path, monkeypatch):
    path = tmp_path / "sample.jsonl"
    path.write_text(
        "".join(
            json.dumps(
                {
                    "family": family,
                    "case_seed": j * 10 + i,
                    "messages": [{}, {"content": f"sample {j} {i}"}],
                }
            )
            + "\n"
            for j, family in enumerate(
                ["order", "statement", "meeting", "call", "payroll", "invoice"]
            )
            for i in range(4)
        )
    )
    with pytest.raises(ValueError, match="synthetic"):
        list(ocr.generate(5, replay=path))
    monkeypatch.setattr(ocr, "SOURCE", hashlib.sha256(path.read_bytes()).hexdigest())
    rows = list(ocr.generate(5, replay=path))
    assert rows == list(ocr.generate(5, replay=path))
    assert Counter(x["family"] for x in rows) == {
        "payroll": 15,
        "invoice": 13,
        "order": 4,
        "statement": 3,
        "meeting": 3,
        "call": 2,
    }
    assert {x["layout"] for x in rows} == {"replay", *ocr.SALARY_LAYOUTS, *ocr.BILL_LAYOUTS}
    assert not any(x["layout"] == "replay" and x["family"] in {"invoice", "payroll"} for x in rows)
