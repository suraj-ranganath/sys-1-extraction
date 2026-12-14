import json
import random
import re
from collections import Counter
from decimal import Decimal

import pytest

from sys1 import contracts


def dec(s):
    return Decimal(s.replace(",", ""))


def test_fresh_schemas_no_reference_records():
    from sys1.practice import RAW, panels

    if not (RAW / "manifest.json").exists():
        pytest.skip("No local practice snapshot")
    rows = list(contracts.generate_rows(1))
    assert Counter(x["family"] for x in rows) == {
        "invoice": 25,
        "statement": 20,
        "email": 26,
        "call": 13,
    }
    assert len({x["case_seed"] for x in rows}) == len(rows)
    for example in panels()["all"]:
        assert all(example.context not in x["messages"][1]["content"] for x in rows)
    assert all(json.loads(row["messages"][-1]["content"]) for row in rows)
    with pytest.raises(ValueError, match="Expected one"):
        contracts.fill({"description": "Unseen operation"}, {})


def test_recalculate_bills_and_statement_summaries():
    for i in range(80):
        rng = random.Random(i)
        lines, fields = contracts.invoice(rng)
        subtotal = next(dec(line.split()[-1]) for line in lines if line.startswith("Sub Total "))
        taxes = sum(
            dec(line.split()[1]) for line in lines if line.startswith(("IGST ", "CGST ", "SGST "))
        )
        adjustment = sum(dec(line.split()[-1]) for line in lines if line.startswith("Round off "))
        assert dec(str(fields["Total GST across"])) == taxes
        assert subtotal + taxes + adjustment == dec(str(fields["Final invoice"]))
        assert fields["has_ship"] == any(line.startswith("Consignee:") for line in lines)
        assert fields["has_bank"] == any(line.startswith("Plains Bank A/c") for line in lines)
        lines, fields = contracts.statement(rng)
        start, dc, dr, cc, cr, end = map(dec, lines[-1].split())
        assert start + cr - dr == end
        assert dc + cc in (12, 20, 28, 40, 54, 68)
        assert end - start == dec(str(fields["Closing balance minus"]))
        assert dr == dec(str(fields["Sum of all debits that"])) + dec(str(fields["Sum of all UPI"]))


def test_final_ledger_independently():
    for seed in range(80):
        lines, fields = contracts.order(random.Random(seed), False)
        idx = lines.index("Confirmed order as amended:")
        cells = [
            re.fullmatch(r"(.+) - (\d+) units @ INR ([\d,.]+) each", line)
            for line in lines[idx + 1 : -1]
        ]
        assert cells and all(cells)
        cost = sum(int(m[2]) * dec(m[3]) for m in cells)
        assert cost == dec(str(fields["Value of the final"]))
        assert sum(int(m[2]) for m in cells) == fields["Sum of the final quantities"]
        assert max(cells, key=lambda x: dec(x[3]))[1] == fields["Description, exactly"]
