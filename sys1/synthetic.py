"""Create paired or independent chat SFT records from integer-paise source data."""

import argparse
import json
import random
import re
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from jsonschema import Draft7Validator

from .infer import messages


def money(paise: int):
    return paise // 100 if paise % 100 == 0 else paise / 100


def amount(paise: int):
    return f"{paise / 100:,.2f}"


@dataclass(frozen=True)
class Field:
    key: str
    description: str
    values: tuple
    kind: str = "number"


def statement(rng, n):
    start = rng.randint(30_000_000, 90_000_000)
    pivot = rng.randrange(n)
    threshold = rng.choice([5000, 7500, 10000])
    rows = []
    for i in range(n):
        channel = rng.choice(["UPI", "ATM", "NEFT DR", "NEFT CR", "SMS ALERT CHARGES"])
        units = rng.randrange(1_000, 1_500_001)
        if channel == "SMS ALERT CHARGES":
            units = rng.randint(500, 3500)
        if i == pivot:
            channel = "UPI"
            units = threshold * 100
        if channel == "NEFT CR":
            units = -units
        rows.append((channel, units, rng.randint(100000, 999999)))
    opening = date(2026, rng.randint(1, 10), rng.randint(1, 25))
    sep = rng.choice([" ", " | ", "   "])
    label = rng.choice(["Statement of account", "Savings account activity", "Transaction details"])
    missing = rng.random() < 0.35

    def render(variant):
        lines = [
            label,
            f"Opening balance INR {amount(start)}",
            sep.join(["Date", "Narration", "Withdrawal", "Deposit", "Running balance"]),
        ]
        balance = start
        for i, (channel, units, ref) in enumerate(rows):
            balance -= units
            if i == pivot and variant:
                channel = "ATM"
            dt = (opening + timedelta(days=i)).strftime("%d/%m/%Y")
            printed = "" if missing and i == pivot else amount(abs(units))
            lines.append(
                sep.join(
                    [
                        dt,
                        f"{channel}/{ref}",
                        printed if units > 0 else "",
                        printed if units < 0 else "",
                        amount(balance),
                    ]
                )
            )
        return "\n".join(lines + [f"Closing balance INR {amount(balance)}"])

    move = rows[pivot][1]
    upi = sum(v for k, v, _ in rows if k == "UPI")
    atm = sum(v for k, v, _ in rows if k == "ATM")
    debits = sum(max(v, 0) for _, v, _ in rows)
    net = -sum(v for _, v, _ in rows)
    count = sum(v >= threshold * 100 for _, v, _ in rows)
    fields = [
        Field(
            "upi_debits",
            "Sum of withdrawals whose narration starts with UPI/.",
            (money(upi), money(upi - move)),
        ),
        Field("cash_out", "Total withdrawn at ATMs in INR.", (money(atm), money(atm + move))),
        Field(
            "other_debits",
            "Sum of all withdrawals except UPI payments.",
            (money(debits - upi), money(debits - upi + move)),
        ),
        Field(
            "large_debits",
            f"Count withdrawals of at least INR {threshold:,}.",
            (count, count),
            "integer",
        ),
        Field("closing_amount", "Balance after the final transaction.", (money(start + net),) * 2),
        Field("balance_change", "Closing balance less opening balance.", (money(net),) * 2),
        Field(
            "joint_owner",
            "Second account holder if listed, otherwise null.",
            (None, None),
            "string",
        ),
    ]
    return [render(False), render(True)], fields


def invoice(rng, n):
    pivot = rng.randrange(n)
    code = f"TX/{rng.randint(10000, 99999)}"
    lines = []
    # Whole rupee prices divisible by four give exact tax and discount arithmetic.
    for i in range(n):
        name = (
            f"{rng.choice(['Cable', 'Valve', 'Bracket', 'Coupler', 'Panel', 'Relay'])} {i + 1:03}"
        )
        lines.append(
            (name, rng.randint(1, 9), rng.randint(1, 300) * 400, rng.choice([5, 12, 18, 28]))
        )
    name, _, price, rate = lines[pivot]
    lines[pivot] = (name, 2, price * 2, rate)
    taxable = [q * p for _, q, p, _ in lines]
    tax = [v * r // 100 for v, (_, _, _, r) in zip(taxable, lines, strict=True)]
    sep = rng.choice(["  ", " | ", " "])
    heading = sep.join(["Item", "Qty", "Rate", "Discount %", "Taxable", "GST %", "Tax"])

    def render(variant):
        text = [f"Tax invoice {code}", heading]
        for i, (title, q, p, r) in enumerate(lines):
            discounted = i == pivot and variant
            if discounted:
                q, p = 1, price * 5
            text.append(
                sep.join(
                    [
                        title,
                        str(q),
                        amount(p),
                        "20" if discounted else "0",
                        amount(taxable[i]),
                        f"{r}%",
                        amount(tax[i]),
                    ]
                )
            )
        text.extend(
            [f"GST {amount(sum(tax))}", f"Total payable INR {amount(sum(tax) + sum(taxable))}"]
        )
        return "\n".join(text)

    highest = max(x[-1] for x in lines)
    high_total = sum(v for v, x in zip(taxable, lines, strict=True) if x[-1] == highest)
    fields = [
        Field("invoice_no", "Invoice reference including punctuation.", (code, code), "string"),
        Field("discount", "Total pre-tax discount given, in rupees.", (0, money(price))),
        Field(
            "units",
            "Total quantity of goods billed.",
            (sum(x[1] for x in lines), sum(x[1] for x in lines) - 1),
            "integer",
        ),
        Field(
            "highest_slab",
            "Taxable amount summed over lines in the highest GST bracket present.",
            (money(high_total),) * 2,
        ),
        Field("total_gst", "Total GST before rounding.", (money(sum(tax)),) * 2),
        Field("line_count", "How many lines of goods appear?", (n, n), "integer"),
        Field("smallest", "Minimum taxable line value.", (money(min(taxable)),) * 2),
    ]
    return [render(False), render(True)], fields


def email(rng, n):
    ref = f"PO-{rng.randint(10000, 99999)}"
    pivot = rng.randrange(n)
    items = [
        (f"Assembly {i + 1:02}", rng.randint(1, 12), rng.randint(501, 95001)) for i in range(n)
    ]
    name, qty, price = items[pivot]
    initial = [f"From: Supplier\nSubject: Quote for {ref}\nAll rates in INR, per unit."]
    initial.extend(f"{label} x {q} @ {amount(p)}" for label, q, p in items)
    new = price - 100
    initial.extend(
        [
            f"\nFrom: Purchasing\nPlease reduce {name} to {amount(new)} per unit.",
            f"\nFrom: Supplier\nConfirmed. Other prices stand. Shall we cancel {name} as discussed?",
        ]
    )
    contexts = [
        "\n".join(
            initial + [f"\nFrom: Purchasing\n{decision} {name}. Retain all other lines as quoted."]
        )
        for decision in ("Keep", "Cancel")
    ]
    total = sum(q * p for _, q, p in items)
    count = sum(q for _, q, _ in items)
    fields = [
        Field("order_code", "Purchase order identifier.", (ref, ref), "string"),
        Field("cancelled", "Number of cancelled lines.", (0, 1), "integer"),
        Field("units", "Final quantity across active lines.", (count, count - qty), "integer"),
        Field("saving", "Saving from renegotiated prices for retained lines in INR.", (qty, 0)),
        Field(
            "total",
            "Final order value after revisions, excluding cancelled items.",
            (money(total - 100 * qty), money(total - qty * price)),
        ),
        Field(
            "cancelled_value",
            "Cancelled value at the last agreed unit price.",
            (0, money(new * qty)),
        ),
    ]
    return contexts, fields


BUILDERS = {"invoice": invoice, "statement": statement, "email": email}


def obj(properties):
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def pair(family: str, seed: int, n: int):
    rng = random.Random(seed)
    contexts, fields = BUILDERS[family](rng, n)
    rng.shuffle(fields)
    group = rng.choice(["", "analysis", "computedFigures"])
    style = rng.choice(["snake", "camel", "opaque"])
    props = {}
    outputs = [{}, {}]
    changed = []
    for i, field in enumerate(fields):
        key = field.key
        if style == "camel":
            key = re.sub(r"_([a-z])", lambda m: m[1].upper(), key)
        if style == "opaque":
            key = f"field_{i}"
        props[key] = {"type": [field.kind, "null"], "description": field.description}
        for output, value in zip(outputs, field.values, strict=True):
            output[key] = value
        if field.values[0] != field.values[1]:
            changed.append(f"{group}.{key}" if group else key)
    schema = obj({group: obj(props)}) if group else obj(props)
    validator = Draft7Validator(schema)
    for side, (context, gold) in enumerate(zip(contexts, outputs, strict=True)):
        if group:
            gold = {group: gold}
        validator.validate(gold)
        text = json.dumps(gold, ensure_ascii=False, separators=(",", ":"))
        chat = messages(context, "Extract the requested fields from this document.", schema)
        yield {
            "pair_id": f"{family}-{seed}-{n}",
            "side": side,
            "family": family,
            "changed_paths": changed,
            "messages": chat + [{"role": "assistant", "content": text}],
        }


def generate(pairs: int, seed: int, independent=False):
    rng = random.Random(seed)
    for i in range(pairs):
        family = list(BUILDERS)[i % len(BUILDERS)]
        n = rng.choice([3, 5, 8, 12, 18])
        if independent:
            for side in (0, 1):
                yield list(pair(family, rng.getrandbits(64), n))[side]
        else:
            yield from pair(family, rng.getrandbits(64), n)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--pairs", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--independent", action="store_true")
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        for row in generate(args.pairs, args.seed, args.independent):
            print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
