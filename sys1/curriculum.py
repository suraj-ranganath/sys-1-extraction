"""Matched arithmetic trials. Generate all documents, schemas and targets from scratch."""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from jsonschema import Draft7Validator

from .infer import messages
from .synthetic import amount, money, obj

PRODUCTS = [
    "Duct insulation roll 30 mm",
    "PVC gasket set",
    "Annual calibration service",
    "Inspection fee",
    "Network switch 16 port",
    "Shipping carton bundle",
    "Printer cable 2 metre",
    "Scanning service",
    "Copper winding kit",
    "Packing tape 48 mm",
    "Cafeteria supplies",
    "Pump repair labour",
    "Cotton sheets grade B",
    "Office cleaning session",
    "Lamp installation",
    "Brass connectors",
    "Cotton thread set",
    "Pallet hire",
    "Door closer kit",
    "Capacitor type C",
    "Pipe assembly",
    "Vinyl signage 6 ft",
    "Wire mesh pack",
    "Rubber mounting block",
    "Dispatch labour",
]
TOWNS = ["Patna", "Agra", "Surat", "Thane", "Nashik", "Indore", "Bengaluru", "Mysuru"]
NAMES = [
    "Meera",
    "Leela",
    "Abhay",
    "Nishant",
    "Zoya",
    "Varun",
    "Aditya",
    "Ila",
    "Nisha",
    "Tanvi",
    "Harsh",
    "Veda",
]


def leaf(description, kind="number", choices=None):
    schema = {"type": [kind, "null"], "description": description}
    if choices:
        schema["enum"] = [*choices, None]
    return schema


def camel(s):
    first, *rest = s.split("_")
    return first + "".join(w.title() for w in rest)


def package(context, question, direct, calcs, style):
    """Shuffle both schema and target together. Descriptions carry the units and thresholds."""
    rng = random.Random(style)
    key = camel if rng.randrange(2) else str
    group = rng.choice(["analysis", "computed_figures"])
    items = list(calcs.items())
    rng.shuffle(items)
    if rng.random() < 0.35:
        direct.update({group + "_" + k: v for k, v in items})
    else:
        direct[group] = (
            obj({key(k): s for k, (s, _) in items}),
            {key(k): v for k, (_, v) in items},
        )
    outer = list(direct.items())
    rng.shuffle(outer)
    return format_chat(
        context,
        question,
        obj({key(k): s for k, (s, _) in outer}),
        {key(k): v for k, (_, v) in outer},
    )


def format_chat(context, question, schema, target):
    Draft7Validator(schema).validate(target)
    return messages(context, question, schema) + [
        {"role": "assistant", "content": json.dumps(target, indent=2, ensure_ascii=False)}
    ]


def invoice(rng, style, n, side):
    inv = f"SI/{rng.randrange(1000, 9999)}"
    city = rng.choice(TOWNS)
    issued = date(2026, rng.randrange(1, 12), rng.randrange(1, 27))
    days = rng.choice([0, 7, 15, 30, 45, 60])
    due = issued + timedelta(days=days)
    tax_rates = [5, 12, 18, 28]
    prices = rng.sample(range(101, 99999), n)
    quantities = [rng.choice([1, 2, 4, 10, 25, 50, 100, 200]) for _ in prices]
    names = rng.sample(PRODUCTS, n)
    rates = rng.choices(tax_rates[:-1], k=n)
    # One or two lines at the highest rate. The edited item keeps its own taxable value.
    first, pivot = rng.sample(range(n), 2)
    rates[first] = 28
    rates[pivot] = 28 if side else 5
    discounts = [0] * n
    if rng.random() < 0.65:
        discounts[rng.randrange(n)] = rng.choice([5, 10, 20])

    def percent(v, p):
        return (v * p + 50) // 100

    gross = [q * p for q, p in zip(quantities, prices, strict=True)]
    net = [percent(v, 100 - d) for v, d in zip(gross, discounts, strict=True)]
    taxes = [percent(v, t) for v, t in zip(net, rates, strict=True)]
    sep = rng.choice(["  ", " | ", " "])
    heading = sep.join(
        ["S.No", "Item", "Quantity", "Unit rate", "Discount %", "Taxable", "GST rate", "Tax"]
    )
    text = [
        "Tax invoice",
        f"Invoice number {inv}   Issued {issued:%d-%m-%Y}   Due {due:%d-%m-%Y}",
        f"Ship to {city}",
        heading,
    ]
    codes = [rng.randint(1000, 9999) for _ in net]
    for i, v in enumerate(net):
        if i == 10:
            text.extend([f"Amount carried over {amount(sum(net[:i]))}", f"Page 2   {inv}", heading])
        text.append(
            sep.join(
                [
                    str(i + 1),
                    names[i],
                    str(quantities[i]),
                    amount(prices[i]),
                    str(discounts[i]),
                    amount(v),
                    f"{rates[i]}%",
                    amount(taxes[i]),
                ]
            )
        )
    text.extend(
        [
            f"Total taxable INR {amount(sum(net))}",
            f"IGST {amount(sum(taxes))}",
            f"Amount due {amount(sum(net) + sum(taxes))}",
        ]
    )
    if rng.random() < 0.45:
        text.append("Tax schedule by goods code  |  Taxable cost  |  Rate  |  Tax paid")
        text.extend(
            f"{codes[i]}   {amount(net[i])} {rates[i]}%  {amount(taxes[i])}" for i in range(n)
        )
    direct = {
        "invoice_no": (leaf("Invoice identifier as printed.", "string"), inv),
        "delivery_city": (leaf("Delivery city.", "string"), city),
        "order_ref": (leaf("Related purchase order number if present.", "string"), None),
    }
    calculations = {
        "taxable_at_top_rate": (
            leaf("Sum taxable values for all lines sharing the highest GST rate present."),
            money(sum(v for v, t in zip(net, rates, strict=True) if t == max(rates))),
        ),
        "low_rate_count": (
            leaf("Count line items taxed at 5% or less.", "integer"),
            sum(t <= 5 for t in rates),
        ),
        "low_rate_total": (
            leaf("Combined taxable value at GST rates up to 5%, or zero if none."),
            money(sum(v for v, t in zip(net, rates, strict=True) if t <= 5)),
        ),
        "large_items": (
            leaf("How many rows have taxable amount at least 10,000?", "integer"),
            sum(v >= 1_000_000 for v in net),
        ),
        "discount_total": (
            leaf("Total discount before GST for all items, zero if none."),
            money(sum(gross) - sum(net)),
        ),
        "gst_total": (leaf("Total GST before rounding the invoice."), money(sum(taxes))),
        "tax_on_18": (
            leaf("Tax charged on lines in the 18% bracket only, zero if absent."),
            money(sum(v for v, t in zip(taxes, rates, strict=True) if t == 18)),
        ),
        "smallest_taxable": (leaf("Lowest taxable amount on a single item."), money(min(net))),
        "credit_days": (leaf("Number of days between issue and due date.", "integer"), days),
        "item_count": (leaf("Number of billed items, excluding the tax schedule.", "integer"), n),
        "largest_item": (
            leaf("Name of first item with maximum taxable value.", "string"),
            names[net.index(max(net))],
        ),
    }
    return package(
        "\n".join(text), "Extract these GST invoice fields.", direct, calculations, style
    )


def purchase(rng, style, n, side, call=False):
    names = rng.sample(PRODUCTS, n)
    ref = f"PO/26/{rng.randrange(1000, 9999)}"
    original = rng.sample(range(1001, 99999), n)
    city = rng.choice(TOWNS)
    quantities = [
        rng.choice([1, 2, 5, 10, 12, 20, 25, 30, 40, 50, 60, 100, 125, 150, 200]) for _ in names
    ]
    pivot, renegotiated = rng.sample(range(n), 2)
    reduction = rng.choice([0, 0, 100, 250, 500])
    final = original.copy()
    final[renegotiated] -= reduction
    indices = [i for i in range(n) if i != pivot or not side]
    subtotal = sum(quantities[i] * final[i] for i in indices)
    discount = quantities[renegotiated] * reduction
    start = date(2026, rng.randrange(1, 12), rng.randrange(1, 28))
    gap = rng.choice([7, 10, 14, 21, 28, 30])
    advance = rng.choice([10, 20, 25, 50])
    buyer, seller = rng.sample(NAMES, 2)

    def turn(person, minute):
        if call:
            return f"[{minute:02}:00] {person}: "
        return f"\nFrom: {person}\nDate: {start:%d %b %Y} 10:{minute:02}\nRe: {ref}\n"

    text = [
        f"Order conversation on {start:%d/%m/%Y}",
        turn(seller, 0) + "Initial quotation in rupees",
    ]
    text.extend(
        f"{i + 1}. {name} - {quantities[i]} units at Rs {amount(original[i])} each"
        for i, name in enumerate(names)
    )
    text.append(
        turn(buyer, 2)
        + f"Please deliver in {city}. Can you allow any further discount on {names[renegotiated]}?"
    )
    text.append(
        turn(seller, 4)
        + f"Our final price on that item is INR {amount(final[renegotiated])} per unit. Leave the other prices as quoted."
    )
    text.append(
        turn(buyer, 6)
        + f"Under order {ref}, {'cancel' if side else 'keep'} the full line for {names[pivot]}. No other changes."
    )
    text.append(
        turn(seller, 8)
        + f"Here is the final order for {city}, delivery {(start + timedelta(days=gap)):%d/%m/%Y}. Please pay {advance}% in advance."
    )
    text.extend(
        f"{j}. {names[i]} - {quantities[i]} Nos @ Rs. {amount(final[i])}"
        for j, i in enumerate(indices, 1)
    )
    text.append(turn(buyer, 9) + "Confirmed. Please proceed with this list.")
    direct = {
        "order_number": (leaf("Purchase order reference.", "string"), ref),
        "ship_to": (leaf("Final delivery city.", "string"), city),
        "contact_phone": (leaf("Phone number only if provided.", "string"), None),
    }
    calculations = {
        "total_units": (
            leaf("Sum final quantities across the active order lines."),
            sum(quantities[i] for i in indices),
        ),
        "net_order_amount": (
            leaf("Sum of final quantity times final unit price for each active line in INR."),
            money(subtotal),
        ),
        "discount_won": (
            leaf("Savings from negotiated rates on the final quantities."),
            money(discount),
        ),
        "cancelled_items_value": (
            leaf("Value removed through cancellation at the last agreed rate."),
            money(side * quantities[pivot] * original[pivot]),
        ),
        "cancelled_lines": (leaf("Total number of cancelled lines.", "integer"), side),
        "most_expensive_item": (
            leaf("Name of remaining item with highest unit cost, first if tied.", "string"),
            names[max(indices, key=lambda i: final[i])],
        ),
        "days_to_delivery": (leaf("Calendar days from order to delivery.", "integer"), gap),
    }
    if call:
        calculations["advance_due"] = (
            leaf("Advance amount in INR, round half up to two decimals."),
            money((subtotal * advance + 50) // 100),
        )
    return package(
        "\n".join(text), "What did the parties finally agree?", direct, calculations, style
    )


def statement(rng, style, n, side):
    opening = rng.randrange(80_000_000, 95_000_000)
    ref = str(rng.randrange(10**10, 10**11))
    start = date(2026, rng.randrange(1, 11), 1)
    kind = rng.choice(["Savings", "Current"])
    lines = [
        f"Account no. {ref} | {kind.upper()} ACCOUNT",
        f"Period from {start:%d/%m/%Y}",
        "Date   Narration   Withdrawal   Deposit   Closing Balance",
    ]
    pivot = rng.randrange(n)
    transactions = []
    for i in range(n):
        if i and i % 16 == 0:
            lines.extend([f"Page {i // 16 + 1} | Account {ref}", lines[2]])
        channel = rng.choice(["UPI", "ATM WDL", "NEFT CR", "SMS ALERT", "IMPS", "SALARY CR"])
        if i == pivot:
            channel = "ATM WDL" if side else "UPI"
        amount_in_paise = (
            rng.randint(1200, 1_800_000) if channel != "SMS ALERT" else rng.randint(971, 5729)
        )
        if channel.endswith("CR"):
            amount_in_paise *= -1
        balance = (transactions[-1][-1] if transactions else opening) - amount_in_paise
        if balance < 0:
            amount_in_paise = -abs(amount_in_paise)
            channel = "NEFT CR"
            balance = (transactions[-1][-1] if transactions else opening) - amount_in_paise
        dt = start + timedelta(days=i)
        transactions.append((dt, channel, amount_in_paise, balance))
        gap = rng.choice([" ", "\n", "    "])
        lines.append(
            f"{dt:%d/%m/%Y} {channel}/{rng.randrange(10**9, 10**10)} {dt:%d/%m/%Y}  {amount(abs(amount_in_paise))}{gap}{amount(balance)}"
        )
    debit = sum(max(t[2], 0) for t in transactions)
    credit = sum(max(-t[2], 0) for t in transactions)
    closing = transactions[-1][-1]
    lines.extend(
        [
            "STATEMENT SUMMARY",
            "Opening Balance    Debits   Credits   Closing Balance",
            "   ".join(amount(v) for v in (opening, debit, credit, closing)),
        ]
    )
    low = min(transactions, key=lambda t: t[-1])
    direct = {
        "account_no": (leaf("Account number, digits only.", "string"), ref),
        "account_type": (leaf("Account product.", "string", ["Savings", "Current"]), kind),
        "joint_owner": (leaf("Joint holder's name, if stated.", "string"), None),
        "total_credit": (leaf("Total credits over the period."), money(credit)),
    }
    values = [t[2] for t in transactions]
    calculations = {
        "lowest_balance": (leaf("Minimum balance following any transaction."), money(low[3])),
        "date_of_minimum": (
            leaf(
                "First date with minimum closing balance after a transaction. Use YYYY-MM-DD.",
                "string",
            ),
            low[0].isoformat(),
        ),
        "biggest_credit": (
            leaf("Amount of the largest credit, zero if no credits."),
            money(max(0, -min(values))),
        ),
        "net_change": (
            leaf("Subtract opening balance from closing balance, including the sign."),
            money(closing - opening),
        ),
        "count_large": (
            leaf("Count transactions in either direction of INR 10,000 or more.", "integer"),
            sum(abs(v) >= 1_000_000 for v in values),
        ),
        "large_withdrawals": (
            leaf("Count debits of at least INR 5,000.", "integer"),
            sum(v >= 500_000 for v in values),
        ),
        "atm_total": (
            leaf("Amount withdrawn at ATMs in the period."),
            money(sum(v for _, k, v, _ in transactions if k == "ATM WDL")),
        ),
        "upi_total": (
            leaf("Total UPI withdrawals in the period."),
            money(sum(v for _, k, v, _ in transactions if k == "UPI")),
        ),
    }
    return package(
        "\n".join(lines),
        "Read the statement and fill the requested fields.",
        direct,
        calculations,
        style,
    )


def meeting(rng):
    """A retention example with discarded options, arrays, enums and nullable nested objects."""
    speakers = rng.sample(NAMES, 4)
    owner = speakers[0]
    project = rng.choice(
        ["clinic booking portal", "courier mobile app", "warehouse kiosk", "student help desk"]
    )
    topics = rng.sample(
        [
            "privacy",
            "legibility",
            "reliability",
            "cost",
            "training",
            "integration",
            "usability",
            "safety",
            "response time",
            "portability",
        ],
        6,
    )
    choices = rng.sample(PRODUCTS, 8)
    actions = [
        "test the prototype",
        "check the supplier quote",
        "draft the user guide",
        "confirm delivery",
        "run a pilot",
        "record customer feedback",
    ]
    rng.shuffle(actions)
    decisions = choices[: rng.randint(2, 5)]
    rejected = choices[len(decisions) :]
    scores = [{"criterion": t, "score": rng.randint(1, 5)} for t in topics]
    tasks = [
        {"owner": name, "action": actions[i]}
        for i, name in enumerate(speakers[: rng.randint(2, 4)])
    ]
    text = [
        f"{owner}: Today we're choosing equipment for the {project}. I am chairing the session."
    ]
    sections = [
        f"{speakers[1]}: We won't order these items, {', '.join(rejected)}.",
        f"{owner}: The agreed shopping list is {', '.join(decisions)}. Nothing else was approved.",
        f"{speakers[2]}: The final evaluation scores, each out of five, are "
        + ", ".join(f"{x['criterion']} {x['score']}" for x in scores)
        + ".",
    ]
    for section in sections:
        for _ in range(rng.randint(6, 14)):
            subject = rng.choice(topics)
            note = rng.choice(
                [
                    "still needs to be checked by the group",
                    "has come up a few times already",
                    "was discussed in the previous review",
                    "is important for the next version",
                    "can wait until the suppliers call us back",
                    "will depend on our users' feedback",
                ]
            )
            text.append(
                f"{rng.choice(speakers)}: I think {subject} {note}. Let's keep that in the minutes."
            )
        text.append(section)
    text.extend(f"{owner}: {x['owner']} will {x['action']}." for x in tasks)
    follow = rng.choice(
        [None, {"city": rng.choice(TOWNS), "day": rng.choice(["Thursday", "Friday", "Monday"])}]
    )
    if follow:
        text.append(f"{owner}: Our follow-up is in {follow['city']} on {follow['day']}.")
    else:
        text.append(f"{owner}: No further meeting was scheduled.")

    def array(item, description):
        return {"type": "array", "items": item, "description": description}

    follow_schema = obj({"city": {"type": "string"}, "day": {"type": "string"}})
    follow_schema.update(
        type=["object", "null"], description="Follow-up details if scheduled, otherwise null."
    )
    schema = obj(
        {
            "project": leaf("Name of the project.", "string"),
            "chair": leaf("Who chaired the meeting?", "string"),
            "equipment": obj(
                {
                    "approved": array({"type": "string"}, "Approved purchases in order."),
                    "excluded": array({"type": "string"}, "Rejected purchases in order."),
                }
            ),
            "evaluation": array(
                obj({"criterion": {"type": "string"}, "score": {"type": "integer"}}),
                "Final ratings in the order given.",
            ),
            "actionItems": array(
                obj({"owner": {"type": "string"}, "action": {"type": "string"}}),
                "Assignments in order. Use the exact verb phrase following will.",
            ),
            "nextMeeting": follow_schema,
        }
    )
    return format_chat(
        "\n".join(text),
        "Summarize the decisions and the actions agreed in this review.",
        schema,
        {
            "project": project,
            "chair": owner,
            "equipment": {"approved": decisions, "excluded": rejected},
            "evaluation": scores,
            "actionItems": tasks,
            "nextMeeting": follow,
        },
    )


def generate(steps, seed, paired):
    """Eight samples per optimizer step. Both arms share all side-zero cases and retention data."""
    rng = random.Random(seed)
    for step in range(steps):
        families = [
            "invoice",
            "purchase",
            ("statement" if step % 2 else "invoice"),
            "call" if step % 2 else "meeting",
        ]
        rng.shuffle(families)
        for family in families:
            a, b, style = [rng.getrandbits(64) for _ in range(3)]
            n = rng.choice(
                {
                    "invoice": [5, 8, 12, 14, 18],
                    "purchase": [3, 4, 5, 6, 8],
                    "statement": [10, 16, 24, 32, 40],
                    "meeting": [1],
                    "call": [3, 4, 5],
                }[family]
            )
            for side in range(2):
                case_seed = a if side == 0 or (paired and family != "meeting") else b
                source = random.Random(case_seed)
                if family == "meeting":
                    chat = meeting(source)
                elif family in {"purchase", "call"}:
                    chat = purchase(source, style, n, side, call=family == "call")
                else:
                    chat = {"statement": statement, "invoice": invoice}[family](
                        source, style, n, side
                    )
                yield {
                    "family": family,
                    "step": step,
                    "side": side,
                    "case_seed": case_seed,
                    "messages": chat,
                }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--paired", action="store_true")
    args = p.parse_args()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as out:
        for row in generate(args.steps, args.seed, args.paired):
            print(json.dumps(row, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
