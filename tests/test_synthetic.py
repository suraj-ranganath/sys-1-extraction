import json
import random
import re
from decimal import Decimal

import pytest

from sys1.synthetic import generate, invoice, pair, statement
from sys1.vendor.evaluate import flatten_leaf_paths


@pytest.mark.parametrize("family", ["statement", "invoice", "email"])
def test_minimal_pairs(family):
    for seed in range(50):
        a, b = pair(family, seed, 7)
        assert a["messages"][1] != b["messages"][1]
        assert a["pair_id"] == b["pair_id"]
        first, second = [
            flatten_leaf_paths(json.loads(x["messages"][-1]["content"])) for x in (a, b)
        ]
        changed = {k for k in first if first[k] != second[k]}
        assert changed == set(a["changed_paths"]) == set(b["changed_paths"])
        assert 0 < len(changed) < len(first)


def test_statement_from_balances():
    for seed in range(50):
        docs, fields = statement(random.Random(seed), 12)
        for side, doc in enumerate(docs):
            values = {
                f.key: Decimal(str(f.values[side])) for f in fields if f.values[side] is not None
            }
            lines = doc.replace(",", "").splitlines()
            start = last = Decimal(lines[1].split()[-1])
            upi = other = atm = Decimal(0)
            for line in lines[3:-1]:
                balance = Decimal(line.split()[-1])
                debit = last - balance
                last = balance
                if "UPI/" in line:
                    upi += debit
                elif debit > 0:
                    other += debit
                    if "ATM/" in line:
                        atm += debit
            assert (upi, other, atm, last, last - start) == tuple(
                values[k]
                for k in [
                    "upi_debits",
                    "other_debits",
                    "cash_out",
                    "closing_amount",
                    "balance_change",
                ]
            )


def test_invoice_from_lines():
    for seed in range(50):
        docs, fields = invoice(random.Random(seed), 10)
        for side, doc in enumerate(docs):
            discount = Decimal(0)
            for line in doc.splitlines()[2:-2]:
                _, _, q, p, d, net, rate, tax = re.split(
                    r"[ |]+", line.replace(",", "").replace("%", "")
                )
                gross = Decimal(q) * Decimal(p)
                assert gross * (100 - int(d)) / 100 == Decimal(net)
                assert Decimal(net) * int(rate) / 100 == Decimal(tax)
                discount += gross - Decimal(net)
            assert discount == next(f for f in fields if f.key == "discount").values[side]
        assert docs[0].splitlines()[-1] == docs[1].splitlines()[-1]


def test_controls():
    assert list(generate(8, 1)) == list(generate(8, 1))
    assert len({r["pair_id"] for r in generate(8, 1, True)}) == 16
