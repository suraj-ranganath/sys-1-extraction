import json
import random
import re
from collections import Counter
from decimal import Decimal

from sys1.documents import generate, indian, invoice, statement
from sys1.vendor.evaluate import flatten_leaf_paths


def test_inr_format():
    assert [indian(n) for n in (0, -5, 100200, 199000001, 1034567129)] == [
        "0.00",
        "-0.05",
        "1,002.00",
        "19,90,000.01",
        "1,03,45,671.29",
    ]


def test_recipe_repeatability():
    rows = list(generate(2, 329))
    assert rows == list(generate(2, 329))
    assert len({r["case_seed"] for r in rows}) == 16
    assert Counter(r["family"] for r in rows) == {
        "invoice": 5,
        "order": 3,
        "meeting": 2,
        "statement": 3,
        "call": 1,
        "payroll": 2,
    }


def test_footer_reconciliation():
    seen = Counter()
    for seed in range(20):
        for render in [invoice, statement]:
            chat = render(random.Random(seed), 10)
            doc = chat[1]["content"].split("\n\nQuestion:")[0]
            target = flatten_leaf_paths(json.loads(chat[-1]["content"], parse_float=Decimal))
            if render is invoice:
                footer = doc.split("Taxable total\n")[1].split("Grand Total")[0]
                amounts = re.findall(r"[-\d,]+\.\d\d", footer.replace("Rounding adjustment", ""))
                vals = [Decimal(n.replace(",", "")) for n in amounts]
                final = Decimal(doc.split("Grand Total ₹ ")[1].splitlines()[0].replace(",", ""))
                assert sum(vals) == final
                expected = sum(vals[1:-1] if "Rounding adjustment" in footer else vals[1:])
                suffix = "alltax"
            else:
                summary = doc.split("Closing Bal\n")[1].replace(",", "").split()
                start, dr, cr, out, inc, close = map(Decimal, summary)
                assert dr + cr == 10 and close == start + inc - out
                expected = close - start
                suffix = "balancedelta"
            for path, value in target.items():
                if path.lower().replace("_", "").endswith(suffix):
                    assert value == expected
                    seen[suffix] += 1
    assert min(seen["balancedelta"], seen["alltax"]) > 8


def test_followup_distinct_and_integral():
    from sys1.corrections import generate as corrections
    from sys1.vendor.evaluate import flatten_leaf_paths

    new = list(corrections(6))
    assert len(new) == 48
    assert len({row["case_seed"] for row in new}) == 48
    assert not {row["case_seed"] for row in generate(8, 329)} & {row["case_seed"] for row in new}
    for row in new:
        text = row["messages"][-1]["content"]
        assert text.startswith("{\n")
        for v in flatten_leaf_paths(json.loads(text)).values():
            assert not (isinstance(v, float) and v.is_integer())


def test_corrected_order_numbers():
    from sys1.corrections import balance, revision

    for seed in range(24):
        for render in [balance, revision]:
            chat = render(random.Random(seed))
            doc = chat[1]["content"].split("\n\nQuestion:")[0]
            values = {
                p.lower().replace("_", ""): v
                for p, v in flatten_leaf_paths(
                    json.loads(chat[-1]["content"], parse_float=Decimal)
                ).items()
            }
            if render is balance:
                start, dr, cr, out, inc, close = map(
                    Decimal,
                    doc.split("Closing Balance\n")[1].replace(",", "").replace("|", " ").split(),
                )
                expected = {
                    "netchange": close - start,
                    "totalcount": dr + cr,
                    "movement": out + inc,
                }
            else:
                rows = doc.split("No substitutions.\n")[1].splitlines()[:-1]
                items = [
                    (int(s.split()[-5]), Decimal(s.split()[-1].replace(",", ""))) for s in rows
                ]
                expected = {
                    "finalunits": sum(q for q, _ in items),
                    "gross": sum(q * p for q, p in items),
                }
            for suffix, amount in expected.items():
                assert [v for k, v in values.items() if k.endswith(suffix)] == [amount]
