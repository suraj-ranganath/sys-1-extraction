"""Audit numerical labels against rendered text, independently of generator internals."""

import json
import re
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal

import pytest

from sys1.curriculum import generate
from sys1.vendor.evaluate import flatten_leaf_paths


@pytest.fixture(scope="module", params=[True, False], ids=["paired", "independent"])
def rows(request):
    return list(generate(48, 71, request.param))


def context(r):
    return r["messages"][1]["content"].split("\n\nQuestion:")[0].removeprefix("Context:\n")


def values(r):
    js = json.loads(r["messages"][-1]["content"], parse_float=Decimal)
    return {
        k.lower()
        .replace("_", "")
        .replace(".", "")
        .removeprefix("analysis")
        .removeprefix("computedfigures"): v
        for k, v in flatten_leaf_paths(js).items()
    }


def test_design():
    a, b = [list(generate(48, 71, mode)) for mode in (True, False)]
    counts = Counter(x["family"] for x in a)
    assert counts == {"invoice": 144, "purchase": 96, "statement": 48, "meeting": 48, "call": 48}
    assert len(a) == len(b) == 384
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        assert x["step"] == y["step"] == i // 8
        assert x["family"] == y["family"]
        if not i % 2 or x["family"] == "meeting":
            assert x == y
            continue
        assert x["case_seed"] == a[i - 1]["case_seed"] != y["case_seed"]
        assert values(x) != values(a[i - 1])
        assert context(x) != context(a[i - 1])
        schemas = {
            row["messages"][1]["content"].split("matching this schema:")[1]
            for row in (x, y, a[i - 1])
        }
        assert len(schemas) == 1


def cents(v):
    return v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def test_tax_rows(rows):
    for x in rows:
        if x["family"] != "invoice":
            continue
        v = values(x)
        raw = context(x).replace(",", "").split("Total taxable INR")[0]
        taxable = []
        for line in raw.splitlines():
            if not re.match(r"^\d+ ", line):
                continue
            _, qty, price, discount, net, rate, tax = line.replace("|", " ").rsplit(None, 6)
            rate = int(rate.strip("%"))
            gross = int(qty) * Decimal(price)
            assert cents(gross * (100 - int(discount)) / 100) == Decimal(net)
            assert cents(Decimal(net) * rate / 100) == Decimal(tax)
            taxable.append((rate, Decimal(net), Decimal(tax), gross))
        assert v["itemcount"] == len(taxable)
        top = max(r for r, *_ in taxable)
        assert v["taxableattoprate"] == sum(net for r, net, _, _ in taxable if r == top)
        assert v["lowratecount"] == sum(r <= 5 for r, *_ in taxable)
        assert v["lowratetotal"] == sum(net for r, net, _, _ in taxable if r <= 5)
        assert v["largeitems"] == sum(net >= 10000 for _, net, _, _ in taxable)
        assert v["gsttotal"] == sum(tax for _, _, tax, _ in taxable)
        assert v["discounttotal"] == sum(gross - net for _, net, _, gross in taxable)


def test_order_revisions(rows):
    for x in rows:
        if x["family"] not in ("purchase", "call"):
            continue
        v = values(x)
        doc = context(x).replace(",", "")
        opening = {
            item: (int(qty), Decimal(price))
            for item, qty, price in re.findall(
                r"\d+\. (.+?) - (\d+) units at Rs ([\d.]+) each", doc
            )
        }
        final = {
            item: (int(qty), Decimal(price))
            for item, qty, price in re.findall(r"\d+\. (.+?) - (\d+) Nos @ Rs\. ([\d.]+)", doc)
        }
        assert len(opening) - len(final) == v["cancelledlines"] == x["side"]
        assert v["totalunits"] == sum(q for q, _ in final.values())
        assert v["netorderamount"] == sum(q * p for q, p in final.values())
        assert v["discountwon"] == sum(q * (opening[k][1] - p) for k, (q, p) in final.items())
        assert v["cancelleditemsvalue"] == sum(
            q * p for k, (q, p) in opening.items() if k not in final
        )
        if x["family"] == "call":
            percent = int(re.search(r"Please pay (\d+)%", doc)[1])
            assert v["advancedue"] == cents(Decimal(v["netorderamount"]) * percent / 100)


def test_bank_from_running_balances(rows):
    for x in rows:
        if x["family"] != "statement":
            continue
        v = values(x)
        doc = context(x).replace(",", "")
        opening, deb, cred, end = map(Decimal, doc.splitlines()[-1].split())
        changes = []
        prev = opening
        for kind, amt, bal in re.findall(
            r"\d{2}/\d{2}/\d{4} ([A-Z ]+)/\d+ [\d/]+  ([\d.]+)\s+([\d.]+)", doc
        ):
            next_balance = Decimal(bal)
            d = prev - next_balance
            assert abs(d) == Decimal(amt)
            changes.append((kind, d, next_balance))
            prev = next_balance
        assert prev == end
        assert deb == sum(max(d, 0) for _, d, _ in changes)
        assert cred == sum(max(-d, 0) for _, d, _ in changes)
        assert v["netchange"] == end - opening
        assert v["lowestbalance"] == min(b for _, _, b in changes)
        assert v["countlarge"] == sum(abs(d) >= 10000 for _, d, _ in changes)
        assert v["largewithdrawals"] == sum(d >= 5000 for _, d, _ in changes)
        for k, p in [("ATM WDL", "atmtotal"), ("UPI", "upitotal")]:
            assert v[p] == sum(d for c, d, _ in changes if c == k)
