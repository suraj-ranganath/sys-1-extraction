import json
import re
from decimal import Decimal

from sys1.mining import focus, pool, requests
from sys1.payroll import DEDUCT, EARN, payslip, probe
from sys1.vendor.evaluate import flatten_leaf_paths


def doc(row):
    return (
        row["messages"][1]["content"]
        .split("\n\nQuestion:")[0]
        .removeprefix("Context:\n")
        .replace(",", "")
    )


def test_payroll_reconstruct_printed_amounts():
    cases = list(probe()) + [payslip(820000 + i, ("columns", "ytd")[i % 2]) for i in range(64)]
    assert len({r["case_seed"] for r in cases}) == len(cases)
    for r in cases:
        text = doc(r)
        fields = flatten_leaf_paths(json.loads(r["messages"][-1]["content"], parse_float=Decimal))
        values = {
            p.lower()
            .replace("_", "")
            .replace(".", "")
            .removeprefix("analysis")
            .removeprefix("computedfigures"): v
            for p, v in fields.items()
        }

        def current(label, text=text, layout=r["layout"]):
            part = text.split(label)[1].strip().splitlines()[0]
            numbers = re.findall(r"[0-9]+\.\d\d", part)
            return Decimal(numbers[1 if layout == "comparison" else 0])

        earned = [current(label) for label in EARN]
        withheld = [current(label) for label in DEDUCT]
        for a, b, y in [
            ("gross", "paybeforedeductions", sum(earned)),
            ("deductions", "employeewithholding", sum(withheld)),
            ("netsalary", "takehome", sum(earned) - sum(withheld)),
            ("taxwithheld", "combinedtaxes", sum(withheld[1:3])),
            ("extrapay", "backpayandot", sum(earned[-2:])),
            ("deductioncount", "positivedebits", sum(x > 0 for x in withheld)),
            (
                "largestdeduction",
                "topdebit",
                min(label for label in DEDUCT if current(label) == max(withheld)),
            ),
        ]:
            assert values.get(a, values.get(b)) == y
        assert values["staffcode"] in text and values["name"] in text and values["period"] in text


def test_generated_footers_and_no_worker_answers():
    cases = list(pool(100))
    for r, (_, chat) in zip(cases, requests(cases), strict=True):
        assert [x["role"] for x in chat] == ["system", "user"]
        assert focus(r)
        if r["family"] != "invoice":
            continue
        text = doc(r)
        net = Decimal(re.search(r"Total taxable INR ([.\d]+)", text)[1])
        tax = sum(Decimal(x) for x in re.findall(r"^[CIS]GST ([.\d]+)", text, re.MULTILINE))
        adjustment = Decimal(re.search(r"Round Off ([-.\d]+)", text)[1])
        total = Decimal(re.search(r"Amount due ([.\d]+)", text)[1])
        assert net + tax + adjustment == total
        assert -Decimal("0.50") < adjustment <= Decimal("0.50")
        assert any(
            p.lower().replace("_", "").endswith("gsttotal") and Decimal(str(y)) == tax
            for p, y in focus(r).items()
        )


def test_eligible_corrections_must_match_types_and_values():
    import pytest

    from sys1.selective import replace, verified

    row = next(pool(1))
    expected = json.loads(row["messages"][2]["content"])
    values = focus(row)
    assert verified(row, expected, {"missing": 0}) == values
    assert verified(row, expected, expected) == {}
    assert verified(row, None, expected) == {}
    assert replace(row, values)["messages"] == row["messages"]
    with pytest.raises(ValueError):
        replace(row, dict.fromkeys(values, False))


def test_practice_timing_stays_anchored_and_capped():
    from sys1.calibrate import scenarios

    baseline = {"quality": 71, "seconds": 2, "mean_tokens": 200}
    variants = scenarios(baseline, baseline)
    assert all(s == {"seconds": 2, "delta": 0, "projected": 73.2333} for s in variants.values())
    variants = scenarios(baseline, {"quality": 72, "seconds": 1, "mean_tokens": 4000})
    assert variants["fixed"]["delta"] == 0.9
    assert variants["measured"]["seconds"] == 1
    assert variants["measured"]["delta"] == 1.2333
    assert variants["token_ratio"]["delta"] == -8.4333


def test_incomplete_or_mismatched_pool_cannot_train(tmp_path):
    import hashlib

    import pytest

    from sys1.selective import outputs

    rows = list(pool(2))
    meta = {
        "sha256": hashlib.sha256(json.dumps(requests(rows)).encode()).hexdigest(),
        "checkpoint": "teacher",
    }
    (tmp_path / "config.json").write_text(json.dumps(meta))
    (tmp_path / "outputs.jsonl").write_text("")
    with pytest.raises(ValueError, match="Incomplete"):
        outputs(tmp_path, rows, "teacher")
    with pytest.raises(ValueError, match="Unexpected"):
        outputs(tmp_path, rows, "student")


def test_break_even_uses_measured_speed_and_saturation():
    from sys1.calibrate import break_even

    base = {"quality": 72, "seconds": 4}
    assert break_even(base, {"quality": 71})["seconds"] == 1.3
    assert break_even(base, {"quality": 73})["seconds"] == 6.7
    assert break_even(base, {"quality": 68})["status"] == "unreachable"
    assert break_even(base, {"quality": 82})["status"] == "any latency"
    assert break_even({"quality": 72, "seconds": 35}, {"quality": 71})["seconds"] == 27.3
