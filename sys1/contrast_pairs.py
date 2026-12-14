"""Counterfactual twins. Python owns every fact and label in integer paise.

flip pair: identical document, question and keys. One description is flipped, so exactly one
label changes and the other twin's label is a plausible wrong answer.
layout pair: identical facts, schema and labels under a different rendering.
No practice record, prediction or SOB data is read.
"""

import argparse
import json
import random
from datetime import date, timedelta
from pathlib import Path

from jsonschema import Draft7Validator

from .curriculum import NAMES, PRODUCTS, TOWNS, camel, leaf
from .infer import messages
from .synthetic import money, obj
from .vendor.evaluate import flatten_leaf_paths

# Chance that a document names no superseded order or invoice. Zero keeps the first wave.
ABSENT = 0.0
SUPERSEDED = [
    "Purchase order number that was superseded.",
    "Number of a previous purchase order that the current one cancels and replaces.",
    "Order number that was withdrawn in favour of the current order.",
]
CANCELS = [
    "Kindly cancel the pre-dispatch inspection we had requested under {po}.",
    "Please cancel the separate freight booking against {po}, your vehicle can deliver.",
    "Note that the partial shipment planned under {po} is cancelled, send everything together.",
]
EXTRAS = ["Grade A", "Type 304", "Model X2", "Box of 50", "Heavy duty", "Size M", "12 V", "1 litre"]
PARTIES = [
    "GREEN GROCER",
    "CITY POWER",
    "METRO CARD",
    "BOOK NOOK",
    "RAIL TICKETS",
    "PHARMA PLUS",
    "TEA HOUSE",
    "CLOUD TV",
    "WATER BOARD",
    "FUEL POINT",
]
BANKS = ["Sahyadri Bank", "Coastal Union Bank", "Deccan Peoples Bank", "Northfield Bank"]
RANGE = {
    "UPI": (10_000, 2_500_000),
    "NEFT": (500_000, 15_000_000),
    "IMPS": (100_000, 5_000_000),
    "CHQ": (500_000, 8_000_000),
    "SALARY": (3_000_000, 15_000_000),
    "CHARGES": (590, 5_900),
    "INTEREST": (5_000, 90_000),
}
MIX = [
    ("UPI", 1),
    ("UPI", -1),
    ("NEFT", -1),
    ("IMPS", 1),
    ("IMPS", -1),
    ("ATM", 1),
    ("CHQ", 1),
    ("SALARY", -1),
    ("CHARGES", 1),
    ("INTEREST", -1),
]


def western(paise):
    return f"{paise / 100:,.2f}"


def indian(paise):
    whole, frac = divmod(abs(paise), 100)
    head, tail = str(whole)[:-3], str(whole)[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ("-" if paise < 0 else "") + ",".join([*groups, tail]) + f".{frac:02}"


FORMATS = {"western": western, "indian": indian}


def catalog(rng, n):
    return [
        f"{x} {rng.choice(EXTRAS)}" if rng.random() < 0.5 else x for x in rng.sample(PRODUCTS, n)
    ]


def none():
    return " Use null if the document names none." if ABSENT else ""


def both(make):
    return [make(0), make(1)]


# Bank statements. Direction is explicit in two layouts and only implied by balances in "ocr".
def bank_facts(rng, n):
    while True:
        opening = rng.randrange(30_000_000, 90_000_000)
        # One, two or three matching rows per direction separates finding rows from adding them.
        counts = {
            ("UPI", 1): rng.randint(1, 3),
            ("UPI", -1): rng.randint(1, 3),
            ("NEFT", 1): rng.randint(1, 2),
            ("NEFT", -1): rng.randint(1, 2),
        }
        plan = []
        for (kind, sign), k in counts.items():
            values = [rng.randrange(*RANGE[kind]) for _ in range(k)]
            if k == 2 and rng.random() < 0.5:
                # A second addend that never carries, as a contrast to ordinary sums.
                values[1] = int("".join(str(rng.randint(0, 9 - int(c))) for c in str(values[0])))
            plan += [(kind, sign, v) for v in values]
        for kind, sign in rng.choices(MIX[3:], k=max(0, n - len(plan))):
            plan.append(
                (
                    kind,
                    sign,
                    rng.randrange(4, 41) * 50_000 if kind == "ATM" else rng.randrange(*RANGE[kind]),
                )
            )
        rng.shuffle(plan)
        n = len(plan)
        day = date(2026, rng.randrange(1, 12), rng.randrange(1, 10))
        rows, balance = [], opening
        for kind, sign, paise in plan:
            day += timedelta(days=rng.randint(0, 3))
            balance -= sign * paise
            ref = rng.randrange(10**11, 10**12)
            who, person = rng.choice(PARTIES), rng.choice(NAMES).upper()
            text = {
                "UPI": f"UPI/{ref}/{rng.choice([who, person])}",
                "NEFT": f"NEFT-{rng.randrange(10000, 99999)}-{who} PVT LTD",
                "IMPS": f"IMPS/P2A/{ref}/{person}",
                "ATM": f"ATM WDL/{rng.choice(TOWNS).upper()}/{rng.randrange(1000, 9999)}",
                "CHQ": f"CHQ PAID-{rng.randrange(100000, 999999)}-{person}",
                "SALARY": f"SALARY/{who} LTD",
                "CHARGES": "SMS ALERT CHARGES",
                "INTEREST": "INT.PD",
            }[kind]
            rows.append(
                {
                    "date": day,
                    "kind": kind,
                    "sign": sign,
                    "paise": paise,
                    "balance": balance,
                    "ref": ref,
                    "text": text,
                }
            )
        paid = {r["paise"] for r in rows}
        if min(r["balance"] for r in rows) > 0 and len(paid) == n and min(paid) >= 100:
            break
    return {
        "rows": rows,
        "opening": opening,
        "closing": balance,
        "account": str(rng.randrange(10**11, 10**12)),
        "holder": " ".join(rng.sample(NAMES, 2)),
        "bank": rng.choice(BANKS),
        "ifsc": f"{rng.choice(['SAHY', 'CUBK', 'DPBL', 'NFBK'])}0{rng.randrange(100000, 999999)}",
        "summary": rng.random() < 0.6,
        "fmt": rng.choice(["indian", "western"]),
    }


def bank_fields(f):
    rows = f["rows"]
    side = [[r for r in rows if r["sign"] > 0], [r for r in rows if r["sign"] < 0]]
    one, many = ("debit", "credit"), ("debits", "credits")

    def total(s, kind=None):
        return money(sum(r["paise"] for r in side[s] if kind in (None, r["kind"])))

    def top(s):
        return max(side[s], key=lambda r: r["paise"])

    out = {
        "account_number": ("string", False, [("Account number as printed.", f["account"])]),
        "account_holder": ("string", False, [("Name of the account holder.", f["holder"])]),
        "joint_holder": (
            "string",
            False,
            [("Name of the joint holder. Use null if the document does not state it.", None)],
        ),
        "closing_balance": (
            "number",
            False,
            [("Balance after the last transaction.", money(f["closing"]))],
        ),
        "balance_change": (
            "number",
            True,
            [
                (
                    "Closing balance minus opening balance (negative if it fell).",
                    money(f["closing"] - f["opening"]),
                )
            ],
        ),
        "upi_total": (
            "number",
            True,
            both(lambda s: (f"Total of UPI {many[s]} in the period.", total(s, "UPI"))),
        ),
        "neft_total": (
            "number",
            True,
            both(lambda s: (f"Total of NEFT {many[s]} in the period.", total(s, "NEFT"))),
        ),
        "largest_transaction": (
            "number",
            True,
            both(lambda s: (f"Amount of the largest single {one[s]}.", money(top(s)["paise"]))),
        ),
        "largest_transaction_date": (
            "string",
            True,
            both(
                lambda s: (
                    f"Date of the largest single {one[s]}, ISO 8601 (YYYY-MM-DD).",
                    top(s)["date"].isoformat(),
                )
            ),
        ),
        "transaction_count": (
            "integer",
            True,
            both(lambda s: (f"Number of {one[s]} transactions.", len(side[s]))),
        ),
    }
    if f["summary"]:
        out["flow_total"] = (
            "number",
            True,
            both(lambda s: (f"Sum of all {many[s]} in the period.", total(s))),
        )
    return out


def bank_render(f, layout, noise):
    fmt = FORMATS[f["fmt"]]
    rows = f["rows"]
    rng = random.Random(noise)
    debit = [r["paise"] for r in rows if r["sign"] > 0]
    credit = [r["paise"] for r in rows if r["sign"] < 0]
    lines = [
        f["bank"],
        f"Account holder: {f['holder']}",
        f"Account No: {f['account']}   IFSC: {f['ifsc']}",
        f"Statement from {rows[0]['date']:%d/%m/%Y} to {rows[-1]['date']:%d/%m/%Y}",
        f"Opening balance {fmt(f['opening'])}",
    ]
    if layout == "columns":
        lines.append("Date | Narration | Ref No | Withdrawal | Deposit | Balance")
    elif layout == "tagged":
        lines.append("Date  Narration  Ref No  Amount  Dr/Cr  Balance")
    else:
        lines += ["Date Narration", "Chq/Ref No Value Dt Withdrawal Amt Deposit Amt Balance"]
    for r in rows:
        day, value, bal = f"{r['date']:%d/%m/%Y}", fmt(r["paise"]), fmt(r["balance"])
        if layout == "columns":
            cells = [day, r["text"], str(r["ref"])]
            cells += [value, "", bal] if r["sign"] > 0 else ["", value, bal]
            lines.append(" | ".join(cells))
        elif layout == "tagged":
            tag = "Dr" if r["sign"] > 0 else "Cr"
            lines.append(f"{day}  {r['text']}  {r['ref']}  {value} {tag}  {bal}")
        elif rng.random() < 0.5:
            lines += [f"{day} {r['text']}", f"{r['ref']} {day} {value}", bal]
        else:
            lines += [f"{day} {r['text']}", f"{r['ref']} {day}", f"{value} {bal}"]
    if not f["summary"]:
        lines.append(f"Closing balance {fmt(f['closing'])}")
    elif layout == "ocr":
        lines += [
            "STATEMENT SUMMARY",
            "Opening Balance  Dr Count  Cr Count  Debits  Credits  Closing Balance",
            f"{fmt(f['opening'])} {len(debit)} {len(credit)} {fmt(sum(debit))} {fmt(sum(credit))} {fmt(f['closing'])}",
        ]
    else:
        lines += [
            f"Summary: {len(debit)} debits totalling {fmt(sum(debit))}, {len(credit)} credits totalling {fmt(sum(credit))}",
            f"Closing balance {fmt(f['closing'])}",
        ]
    return "\n".join(lines)


# Invoices. The highest unit rate and the largest taxable line are always different lines.
def invoice_facts(rng, n):
    while True:
        names = catalog(rng, n)
        qty = [rng.choice([1, 2, 3, 5, 8, 10, 12, 20, 25, 40, 50]) for _ in names]
        price = [rng.randrange(5_000, 2_500_000) for _ in names]
        rates = [rng.choice([5, 12, 18, 28]) for _ in names]
        disc = [0] * n
        if rng.random() < 0.5:
            disc[rng.randrange(n)] = rng.choice([5, 10])
        taxable = [
            (q * p * (100 - d) + 50) // 100 for q, p, d in zip(qty, price, disc, strict=True)
        ]
        tax = [(t * r + 50) // 100 for t, r in zip(taxable, rates, strict=True)]
        unit, line = price.index(max(price)), taxable.index(max(taxable))
        distinct = len(set(price)) == n and len(set(taxable)) == n and len(set(rates)) > 1
        if unit != line and distinct:
            break
    amended = rng.randrange(n)
    grand = sum(taxable) + sum(tax)
    po, old_po, inv, old_inv = (
        f"{tag}/{rng.randrange(1000, 9999)}" for tag in ("PO/26", "PO/26", "SI", "SI")
    )
    earlier, wording = None, 0
    if ABSENT:
        wording = rng.randrange(len(SUPERSEDED))
    if ABSENT and rng.random() < ABSENT:
        # Half the time the second number stays in the text as a completed order.
        earlier, old_po = (old_po if rng.random() < 0.5 else None), None
    if ABSENT and rng.random() < ABSENT:
        old_inv = None
    return {
        "earlier": earlier,
        "wording": wording,
        "names": names,
        "qty": qty,
        "price": price,
        "rates": rates,
        "disc": disc,
        "taxable": taxable,
        "tax": tax,
        "unit": unit,
        "line": line,
        "amended": amended,
        "before": qty[amended] + rng.choice([1, 2, 5]),
        "grand": grand,
        "payable": (grand + 50) // 100 * 100,
        "po": po,
        "old_po": old_po,
        "inv": inv,
        "old_inv": old_inv,
        "city": rng.choice(TOWNS),
        "day": date(2026, rng.randrange(1, 12), rng.randrange(1, 27)),
        "outstanding": rng.randrange(1_000_000, 90_000_000),
        "split": rng.random() < 0.5,
        "schedule": rng.random() < 0.35,
        "fmt": rng.choice(["indian", "western"]),
    }


def invoice_fields(f):
    rates, taxable, names = f["rates"], f["taxable"], f["names"]
    item = names[f["amended"]]
    edge = (max(rates), min(rates))
    return {
        "invoice_number": (
            "string",
            False,
            [
                ("Number of this invoice.", f["inv"]),
                (
                    "Number of the earlier invoice that this invoice replaces." + none(),
                    f["old_inv"],
                ),
            ],
        ),
        "po_number": (
            "string",
            False,
            [
                ("Purchase order number currently in force.", f["po"]),
                (SUPERSEDED[f["wording"]] + none(), f["old_po"]),
            ],
        ),
        "place_of_supply": ("string", False, [("Place of supply.", f["city"])]),
        "eway_bill_number": (
            "string",
            False,
            [("E-way bill number. Use null if the document does not state it.", None)],
        ),
        "top_line": (
            "string",
            True,
            [
                (
                    "Description of the line item with the highest unit rate, exactly as printed.",
                    names[f["unit"]],
                ),
                (
                    "Description of the line item with the largest taxable value, exactly as printed.",
                    names[f["line"]],
                ),
            ],
        ),
        "top_amount": (
            "number",
            True,
            [
                ("Highest unit rate on the invoice.", money(f["price"][f["unit"]])),
                ("Largest taxable value of a single line.", money(taxable[f["line"]])),
            ],
        ),
        "invoice_total": (
            "number",
            True,
            [
                ("Total taxable value before GST.", money(sum(taxable))),
                ("Final amount payable after round-off.", money(f["payable"])),
            ],
        ),
        "rate_lines": (
            "integer",
            True,
            [
                ("Number of line items taxed at 18% or more.", sum(r >= 18 for r in rates)),
                ("Number of line items taxed below 18%.", sum(r < 18 for r in rates)),
            ],
        ),
        "rate_taxable": (
            "number",
            True,
            both(
                lambda s: (
                    f"Sum of taxable values for the lines at the {('highest', 'lowest')[s]} GST rate present.",
                    money(sum(t for t, r in zip(taxable, rates, strict=True) if r == edge[s])),
                )
            ),
        ),
        "item_quantity": (
            "integer",
            True,
            [
                (f"Quantity of {item} as finally billed.", f["qty"][f["amended"]]),
                (f"Quantity of {item} before the amendment.", f["before"]),
            ],
        ),
        "gst_total": (
            "number",
            True,
            [("Total GST before rounding the invoice.", money(sum(f["tax"])))],
        ),
    }


def invoice_render(f, layout, noise):
    fmt = FORMATS[f["fmt"]]
    n = len(f["names"])
    tax = sum(f["tax"])
    lines = [
        "TAX INVOICE",
        f"Invoice No: {f['inv']}   Date: {f['day']:%d-%m-%Y}",
        f"Place of supply: {f['city']}",
        f"Buyer's order: {f['po']}"
        + (
            f" (supersedes {f['old_po']}, which stands cancelled)"
            if f["old_po"]
            else (f". Earlier order {f['earlier']} was supplied in full." if f["earlier"] else "")
        ),
    ]
    if f["old_inv"]:
        lines.append(f"This invoice replaces {f['old_inv']}, which has been cancelled.")
    lines.append(f"Previous outstanding: {fmt(f['outstanding'])}")
    if layout == "table":
        lines.append(
            "# | Description | Qty | Unit rate | Disc % | Taxable value | GST % | GST amount"
        )
    elif layout == "ocr":
        lines += ["Sl Description of goods", "Qty Rate Disc% Taxable GST% GST"]
    for i in range(n):
        q, p, d = f["qty"][i], fmt(f["price"][i]), f["disc"][i]
        t, r, x = fmt(f["taxable"][i]), f["rates"][i], fmt(f["tax"][i])
        if layout == "table":
            lines.append(" | ".join([str(i + 1), f["names"][i], str(q), p, str(d), t, f"{r}%", x]))
        elif layout == "ocr":
            lines += [f"{i + 1} {f['names'][i]}", f"{q} {p} {d} {t} {r}% {x}"]
        else:
            less = f" less {d}%" if d else ""
            lines.append(f"{i + 1}) {f['names'][i]}: {q} x {p}{less} = {t}; GST {r}% = {x}")
    lines += [
        f"Amendment: quantity of {f['names'][f['amended']]} revised from {f['before']} to {f['qty'][f['amended']]} at the buyer's request.",
        f"Total taxable value {fmt(sum(f['taxable']))}",
    ]
    if f["split"]:
        lines += [f"CGST {fmt(tax // 2)}", f"SGST {fmt(tax - tax // 2)}"]
    else:
        lines.append(f"IGST {fmt(tax)}")
    lines += [f"Round off {fmt(f['payable'] - f['grand'])}", f"Amount payable {fmt(f['payable'])}"]
    if f["schedule"]:
        lines.append("Tax schedule: Rate | Taxable | Tax")
        for rate in sorted(set(f["rates"])):
            pick = [i for i in range(n) if f["rates"][i] == rate]
            lines.append(
                f"{rate}% | {fmt(sum(f['taxable'][i] for i in pick))} | {fmt(sum(f['tax'][i] for i in pick))}"
            )
    return "\n".join(lines)


# Order emails. A negotiated rate, a corrected quantity and a superseded order number.
def email_facts(rng, n):
    while True:
        names = catalog(rng, n)
        qty0 = [rng.choice([2, 5, 10, 12, 20, 25, 40, 50, 100]) for _ in names]
        quoted = [rng.randrange(200, 30_000) * 100 for _ in names]
        deal, fix = rng.sample(range(n), 2)
        cut = rng.choice([500, 1000, 2500, 5000, 10000])
        final, qty1 = quoted.copy(), qty0.copy()
        final[deal] -= cut
        qty1[fix] = rng.choice([q for q in (3, 6, 15, 30, 60, 80) if q != qty0[fix]])
        value = [q * p for q, p in zip(qty1, final, strict=True)]
        unit, line = final.index(max(final)), value.index(max(value))
        distinct = len(set(final)) == n and len(set(value)) == n and final[deal] > 0
        if unit != line and distinct:
            break
    buyer, seller = rng.sample(NAMES, 2)
    start = date(2026, rng.randrange(1, 12), rng.randrange(1, 27))
    facts = {
        "earlier": None,
        "wording": 0,
        "cancel": None,
        "names": names,
        "qty0": qty0,
        "qty1": qty1,
        "quoted": quoted,
        "final": final,
        "value": value,
        "deal": deal,
        "fix": fix,
        "cut": cut,
        "unit": unit,
        "line": line,
        "buyer": buyer,
        "seller": seller,
        "start": start,
        "due": start + timedelta(days=rng.choice([7, 10, 14, 21, 30])),
        "po": f"PO/26/{rng.randrange(1000, 9999)}",
        "old_po": f"PO/26/{rng.randrange(1000, 9999)}",
        "quote": f"Q-{rng.randrange(10000, 99999)}",
        "past": quoted[deal] - cut - rng.choice([1500, 3000, 7500]),
        "city": rng.choice(TOWNS),
        "fmt": rng.choice(["indian", "western"]),
    }
    if ABSENT:
        facts["wording"] = rng.randrange(len(SUPERSEDED))
    if ABSENT and rng.random() < ABSENT:
        # Only the active order remains. Something else is cancelled under it.
        facts["earlier"] = facts["old_po"] if rng.random() < 0.5 else None
        facts["old_po"] = None
        facts["cancel"] = rng.choice(CANCELS).format(po=facts["po"])
    return facts


def email_fields(f):
    names = f["names"]
    deal, fix = names[f["deal"]], names[f["fix"]]
    initial = sum(q * p for q, p in zip(f["qty0"], f["quoted"], strict=True))
    return {
        "po_number": (
            "string",
            False,
            [
                ("Purchase order number finally in force.", f["po"]),
                (SUPERSEDED[f["wording"]] + none(), f["old_po"]),
            ],
        ),
        "delivery_city": ("string", False, [("Delivery city.", f["city"])]),
        "contact_phone": (
            "string",
            False,
            [("Phone number. Use null if the document does not state it.", None)],
        ),
        "item_price": (
            "number",
            True,
            [
                (f"Final agreed unit price for {deal}.", money(f["final"][f["deal"]])),
                (f"Unit price first quoted for {deal}.", money(f["quoted"][f["deal"]])),
            ],
        ),
        "item_quantity": (
            "integer",
            True,
            [
                (f"Final quantity of {fix}.", f["qty1"][f["fix"]]),
                (f"Quantity of {fix} before the correction.", f["qty0"][f["fix"]]),
            ],
        ),
        "order_total": (
            "number",
            True,
            [
                ("Total value of the final order.", money(sum(f["value"]))),
                ("Total value of the initial quotation.", money(initial)),
            ],
        ),
        "top_item": (
            "string",
            True,
            [
                (
                    "Item with the highest unit price in the final order, exactly as written.",
                    names[f["unit"]],
                ),
                (
                    "Item with the highest line value (quantity times unit price) in the final order, exactly as written.",
                    names[f["line"]],
                ),
            ],
        ),
        "negotiated_saving": (
            "number",
            True,
            [
                (
                    "Saving from the negotiated rate on the final quantity.",
                    money(f["cut"] * f["qty1"][f["deal"]]),
                )
            ],
        ),
    }


def email_render(f, layout, noise):
    fmt = FORMATS[f["fmt"]]
    names = f["names"]

    def listing(qty, price):
        return [
            f"{i + 1}. {name} - {q} units at Rs {fmt(p)} each = Rs {fmt(q * p)}"
            for i, (name, q, p) in enumerate(zip(names, qty, price, strict=True))
        ]

    initial = sum(q * p for q, p in zip(f["qty0"], f["quoted"], strict=True))
    deal, fix = names[f["deal"]], names[f["fix"]]
    turns = [
        (
            f["seller"],
            [
                f"Quotation {f['quote']} for your enquiry:",
                *listing(f["qty0"], f["quoted"]),
                f"Quotation total Rs {fmt(initial)}",
            ],
        ),
        (
            f["buyer"],
            [
                (
                    f"Please book this against {f['old_po']}."
                    if f["old_po"]
                    else f"Please book this against {f['po']}."
                    + (
                        f" Our earlier order {f['earlier']} was delivered in full."
                        if f["earlier"]
                        else ""
                    )
                )
                + f" Can you improve the rate for {deal}? Last year we paid Rs {fmt(f['past'])} per unit."
            ],
        ),
        (
            f["seller"],
            [
                f"We can offer Rs {fmt(f['final'][f['deal']])} per unit for {deal}. All other rates stay as quoted."
            ],
        ),
        (
            f["buyer"],
            [
                f"Correction: we need {f['qty1'][f['fix']]} units of {fix}, not {f['qty0'][f['fix']]}."
                + (
                    f" Also note that {f['po']} supersedes {f['old_po']}, which is withdrawn."
                    if f["old_po"]
                    else (" " + f["cancel"] if f["cancel"] else "")
                )
            ],
        ),
        (
            f["seller"],
            [
                f"Final order against {f['po']}, delivery to {f['city']} by {f['due']:%d/%m/%Y}:",
                *listing(f["qty1"], f["final"]),
                f"Order total Rs {fmt(sum(f['value']))}",
            ],
        ),
        (f["buyer"], ["Confirmed. Please proceed."]),
    ]
    if layout == "thread":
        return "\n\n".join(
            f"From: {who}\nDate: {f['start']:%d %b %Y} 10:{4 * i:02}\nSubject: Re: Quotation {f['quote']}\n"
            + "\n".join(body)
            for i, (who, body) in enumerate(turns)
        )
    return f"Order conversation on {f['start']:%d/%m/%Y}\n" + "\n".join(
        f"[10:{4 * i:02}] {who}: " + " ".join(body) for i, (who, body) in enumerate(turns)
    )


def carries(values):
    carry, found = 0, False
    for column in range(max(len(str(v)) for v in values)):
        carry = (carry + sum(v // 10**column % 10 for v in values)) // 10
        found |= carry > 0
    return found


def bank_notes(f):
    """Per direction: how many rows feed the answer and whether adding them carries."""
    notes = {}
    for key, kind in (("upi_total", "UPI"), ("neft_total", "NEFT")):
        groups = [
            [r["paise"] for r in f["rows"] if r["kind"] == kind and r["sign"] == sign]
            for sign in (1, -1)
        ]
        notes[key] = [{"rows_matched": len(g), "carry": carries(g)} for g in groups]
    return notes


# name: (facts, fields, render, sizes, layouts with the explicit ones first, question, flip odds)
FAMILIES = {
    "bank": (
        bank_facts,
        bank_fields,
        bank_render,
        [7, 8, 9, 10, 12, 14],
        ["columns", "tagged", "ocr"],
        "Read the statement and fill the requested fields.",
        {"upi_total": 5, "largest_transaction": 2, "neft_total": 3},
    ),
    "invoice": (
        invoice_facts,
        invoice_fields,
        invoice_render,
        [4, 5, 6, 7, 8],
        ["table", "list", "ocr"],
        "Extract these GST invoice fields.",
        {"top_line": 5, "po_number": 3, "top_amount": 2},
    ),
    "email": (
        email_facts,
        email_fields,
        email_render,
        [3, 4, 5, 6],
        ["thread", "chat"],
        "What did the parties finally agree?",
        {"po_number": 4, "top_item": 3},
    ),
}


def plan(family, kind, rng, force=None):
    """Everything except the facts. A control row reuses the plan with fresh facts."""
    facts, fields, _, sizes, layouts, _, odds = FAMILIES[family]
    n = rng.choice(sizes)
    f = facts(random.Random(rng.getrandbits(64)), n)
    spec = fields(f)
    flippable = [k for k, v in spec.items() if len(v[2]) == 2]
    flip = None
    if kind == "flip":
        valid = [k for k in flippable if spec[k][2][0][1] != spec[k][2][1][1]]
        flip = rng.choices(valid, [odds.get(k, 1) for k in valid])[0]
        first = rng.choice(layouts)
        shown = (force or first, force or first)
    else:
        shown = (rng.choice(layouts[:-1]), layouts[-1])
    rest = [k for k in flippable if k != flip]
    keep = set(rng.sample(rest, min(len(rest), rng.randint(2, 3)))) | {flip}
    return f, {
        "family": family,
        "kind": kind,
        "n": n,
        "flip": flip,
        "layouts": shown,
        "keys": [k for k, v in spec.items() if len(v[2]) == 1 or k in keep],
        "variant": {k: rng.randrange(2) for k in flippable},
        "style": rng.getrandbits(32),
        "noise": rng.getrandbits(32),
    }


def realize(f, p, side):
    _, fields, render, _, _, question, _ = FAMILIES[p["family"]]
    spec = fields(f)
    rng = random.Random(p["style"])
    key = camel if rng.randrange(2) else str
    group = rng.choice(["analysis", "computed_figures", "summary"])
    nested = rng.random() < 0.7
    top, inner, paths = [], [], {}
    for k in p["keys"]:
        kind, computed, variants = spec[k]
        index = p["variant"].get(k, 0)
        if k == p["flip"] and side:
            index = 1 - index
        text, value = variants[index]
        if computed and nested:
            inner.append((key(k), leaf(text, kind), value))
            paths[k] = f"{key(group)}.{key(k)}"
        else:
            name = key(f"{group}_{k}") if computed else key(k)
            top.append((name, leaf(text, kind), value))
            paths[k] = name
    rng.shuffle(inner)
    if inner:
        top.append((key(group), obj({k: s for k, s, _ in inner}), {k: v for k, _, v in inner}))
    rng.shuffle(top)
    schema = obj({k: s for k, s, _ in top})
    target = {k: v for k, _, v in top}
    Draft7Validator(schema).validate(target)
    chat = messages(render(f, p["layouts"][side], p["noise"]), question, schema)
    chat.append({"role": "assistant", "content": json.dumps(target, indent=2, ensure_ascii=False)})
    return chat, schema, paths


def size(chat):
    return len(chat[1]["content"]) + len(chat[2]["content"])


def document(chat):
    return chat[1]["content"].split("\n\nQuestion: ")[0]


def pack(name, f, p, built, independent=False, source=None):
    """Rows and sidecar entry for one pair. Verifies that only the intended label moved."""
    family, kind, flip = p["family"], p["kind"], p["flip"]
    gold = [flatten_leaf_paths(json.loads(chat[2]["content"])) for chat, _, _ in built]
    changed = sorted(k for k in gold[0] if gold[0][k] != gold[1][k])
    path = built[0][2].get(flip)
    same = document(built[0][0]) == document(built[1][0])
    if not independent:
        if changed != ([path] if kind == "flip" else []) or set(gold[0]) != set(gold[1]):
            raise ValueError("A twin changed the wrong labels")
        if same != (kind == "flip") or built[0][0][1] == built[1][0][1]:
            raise ValueError("Unexpected document relation")
    rows = [
        {
            "id": f"{name}-{'ab'[side]}",
            "pair": name,
            "pair_id": name,
            "side": "ab"[side],
            "family": family,
            "kind": "independent" if independent else kind,
            "layout": p["layouts"][side],
            "messages": chat,
            "schema": schema,
        }
        for side, (chat, schema, _) in enumerate(built)
    ]
    first = p["variant"].get(flip, 0)
    variants = FAMILIES[family][1](f)[flip][2] if flip else None
    notes = bank_notes(f).get(flip) if family == "bank" else None
    meta = {
        "pair": name,
        "source_pair": source,
        "family": family,
        "kind": "independent" if independent else kind,
        "matched_kind": kind,
        "ids": [r["id"] for r in rows],
        "layouts": dict(zip("ab", p["layouts"], strict=True)),
        "flipped_key": flip,
        "flipped_path": path,
        "descriptions": {"ab"[s]: variants[first ^ s][0] for s in range(2)} if flip else None,
        "changed": [] if independent else changed,
        "unchanged": [] if independent else sorted(set(gold[0]) - set(changed)),
        "gold": None
        if independent
        else {"ab"[s]: {k: gold[s][k] for k in changed} for s in range(2)},
        "notes": {"ab"[s]: notes[first ^ s] for s in range(2)}
        if notes and not independent
        else None,
        "chars": [size(r["messages"]) for r in rows],
    }
    return rows, meta


def pairs(split, mix, seed, control=False, force=None):
    """Yield (file, rows, meta, facts, plan). With control, add a matched independent pair."""
    rng = random.Random(seed)
    slots = [(family, kind) for family, kind, count in mix for _ in range(count)]
    rng.shuffle(slots)
    for number, (family, kind) in enumerate(slots):
        f, p = plan(family, kind, rng, (force or {}).get(family) if kind == "flip" else None)
        built = [realize(f, p, side) for side in range(2)]
        name = f"{split}-{number:04}"
        yield (split, *pack(name, f, p, built), f, p)
        if control:
            # Same plan, new facts. Take the candidate closest in characters to the twin.
            facts, fields = FAMILIES[family][:2]
            options = []
            while len(options) < 8:
                g = facts(random.Random(rng.getrandbits(64)), p["n"])
                if set(p["keys"]) <= set(fields(g)):
                    options.append(realize(g, p, 1))
            fresh = min(options, key=lambda o: abs(size(o[0]) - size(built[1][0])))
            yield ("control", *pack(f"control-{number:04}", f, p, [built[0], fresh], True), f, p)


TRAIN = [
    ("bank", "flip", 40),
    ("bank", "layout", 8),
    ("invoice", "flip", 32),
    ("invoice", "layout", 8),
    ("email", "flip", 32),
    ("email", "layout", 8),
]
CHECK = [("bank", "flip", 16), ("invoice", "flip", 16), ("email", "flip", 16)]
EXTRA = [("bank", "layout", 16), ("invoice", "layout", 8), ("email", "layout", 8)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--absent", type=float, default=0.0)
    args = p.parse_args()
    global ABSENT
    ABSENT = args.absent
    if ABSENT:
        # The null cases come with more of the two contrasts that decide near-exact documents.
        FAMILIES["invoice"][-1].update(top_line=8, po_number=4)
        FAMILIES["email"][-1].update(po_number=6)
    args.folder.mkdir(parents=True, exist_ok=True)
    files, sidecar = {}, {}

    def add(name, rows, meta):
        files.setdefault(name, []).extend(rows)
        sidecar.setdefault(name, []).append(meta)

    # Check bank flips use the ambiguous rendering. The direction file repeats the same
    # sixteen pairs with an explicit Dr/Cr tag and identical schema and labels.
    explicit = []
    for name, rows, meta, f, q in pairs("check", CHECK, 930_001, force={"bank": "ocr"}):
        add(name, rows, meta)
        if q["family"] == "bank":
            explicit.append((meta["pair"], f, dict(q, layouts=("tagged", "tagged"))))
    for number, (source, f, q) in enumerate(explicit):
        built = [realize(f, q, side) for side in range(2)]
        add("direction_check", *pack(f"direction_check-{number:04}", f, q, built, source=source))
    for _, rows, meta, _, _ in pairs("direction_extra", EXTRA, 940_001):
        add("direction_check", rows, meta)
    for name, rows, meta, _, _ in pairs("train", TRAIN, 910_001, control=True):
        add(name, rows, meta)

    def documents(names):
        return {document(r["messages"]) for k in names for r in files[k]}

    if documents(["train", "control"]) & documents(["check", "direction_check"]):
        raise ValueError("Check documents overlap training")
    for name, rows in files.items():
        with (args.folder / f"{name}.jsonl").open("x") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
        total = sum(size(r["messages"]) for r in rows)
        print(
            name, len(rows), "rows", total, "chars", max(size(r["messages"]) for r in rows), "max"
        )
    (args.folder / "pairs.json").write_text(json.dumps(sidecar, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
