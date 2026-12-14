"""Reuse public task specifications on independently generated, exact-label documents.

No source contexts, record IDs, reference answers, meetings or reserved schemas
are passed to the generator. Unknown schema leaves fail closed.
"""

import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from .curriculum import NAMES, PRODUCTS, TOWNS, format_chat
from .documents import generate, indian
from .synthetic import money


def contracts():
    from .practice import panels

    return [
        (x.family, x.layout, x.question, x.schema)
        for x in panels()["dev"]
        if x.family in {"invoice", "statement", "email", "call"}
    ]


def fill(schema, values, path=""):
    desc = schema.get("description", "")
    if "properties" in schema:
        if (desc.startswith("The separate shipping") and not values["has_ship"]) or (
            desc.startswith("Seller bank") and not values["has_bank"]
        ):
            return None
        return {
            k: fill(v, values, path + k.lower().replace("_", "") + ".")
            for k, v in schema["properties"].items()
        }
    matches = [v for key, v in values.items() if desc.startswith(key)]
    if len(matches) != 1:
        raise ValueError(f"Expected one operation for {path}: {desc}")
    value = matches[0]
    if isinstance(value, dict):
        keys = {key for key in value if path.startswith(key)}
        if len(keys) != 1:
            raise ValueError(f"Ambiguous party in {path}")
        return value[keys.pop()]
    return value


def digits(rng, n):
    return str(rng.randrange(10 ** (n - 1), 10**n))


def invoice(rng):
    n = rng.choice([4, 5, 7, 9, 12, 16, 20])
    names = rng.sample(PRODUCTS, n)
    issue = date(2026, rng.randint(1, 12), rng.randint(1, 28))
    gap = rng.choice([7, 15, 21, 30, 45, 60])
    due = issue + timedelta(days=gap)
    no = "TX/" + digits(rng, 6)
    same = rng.randrange(2)
    state = "Karnataka" if same else "Gujarat"
    ship = rng.random() < 0.42
    bank = rng.random() < 0.75
    terms = rng.choice([None, f"Net {gap}", f"{gap} Days"])
    fields = {
        "has_ship": ship,
        "has_bank": bank,
        "The number of this": no,
        "Payment terms": terms,
        "Invoice date in": issue.isoformat(),
        "Payment due date": due.isoformat(),
        "Place of supply": state,
        "Which GST": "CGST_SGST" if same else "IGST",
        "Bank name": "Plains Bank",
        "Account number": digits(rng, 12),
        "11-character IFSC": "PLNS0" + digits(rng, 6),
    }
    lines = [
        "TAX INVOICE",
        f"Invoice No. {no}      Date {issue:%d-%b-%Y}",
        f"Due date {due:%d/%m/%Y}  Place of Supply {state}",
    ]
    if terms:
        lines.append(f"Payment terms: {terms}")
    for prefix, label, code, chance in (
        ("If this is a revised", "Replaces invoice", "INV-", 0.32),
        ("Buyer's purchase", "PO Ref", "PO/", 0.6),
        ("E-way", "E-way bill", "", 0.48),
    ):
        val = code + digits(rng, 5 if code else 12) if rng.random() < chance else None
        fields[prefix] = val
        if val:
            lines.append(f"{label}: {val}")
    parties = rng.sample(NAMES, 3)
    for i, (party, roles) in enumerate(
        (
            ("Seller", ["seller", "vendor", "supplier"]),
            ("Buyer", ["buyer", "customer"]),
            ("Consignee", ["delivery", "consignee", "shipto"]),
        )
    ):
        if i == 2 and not ship:
            continue
        loc = "Karnataka" if i == 0 else state
        city = rng.choice(["Mysuru", "Bengaluru"]) if loc == "Karnataka" else "Surat"
        name = parties[i] + " Instruments"
        gst = ("29" if loc == "Karnataka" else "24") + "AAKLT" + digits(rng, 4) + "B1ZQ"
        gst = gst if i == 0 or rng.random() < 0.67 else None
        pin = digits(rng, 6)
        mail = parties[i].lower() + "@example.org" if rng.random() < 0.65 else None
        phone = "9" + digits(rng, 9) if rng.random() < 0.63 else None
        lines += [f"{party}: {name}", f"{city} {pin}, {loc}"]
        for label, value in (("GSTIN", gst), ("Phone", phone), ("Email", mail)):
            if value:
                lines.append(f"{label}: {value}")
        fields[party + "'s 15"] = gst
        for key, value in (
            ("Name exactly", name),
            ("City name", city),
            ("State name", loc),
            ("Email address", mail),
            ("Six-digit", pin),
            ("Phone number", phone),
        ):
            fields.setdefault(key, {}).update(dict.fromkeys(roles, value))
    lines.append("Sr Description / Qty / Price / Disc % / Taxable / GST % / Tax")
    rates = rng.choices([5, 12, 18, 28], weights=[2, 3, 4, 1], k=n)
    bases, discounts, taxes = [], [], []
    disc = set(rng.sample(range(n), rng.choice([0, 0, 1, 1, 2, 3])))
    for j, name in enumerate(names):
        qty = rng.choice([1, 2, 3, 10, 50, 100, 250, rng.randint(2, 399)])
        price = rng.randrange(222, rng.choice([8500, 42900, 580000]))
        off = rng.choice([2, 5, 10, 15]) if j in disc else 0
        base = (price * qty * (100 - off) + 50) // 100
        tax = (base * rates[j] + 50) // 100
        discounts.append(price * qty - base)
        bases.append(base)
        taxes.append(tax)
        cells = [
            f"{j + 1} {name}",
            f"{qty} Nos",
            indian(price),
            str(off),
            indian(base),
            str(rates[j]),
            indian(tax),
        ]
        lines.append(rng.choice([" | ", "  ", "\n", " "]).join(cells))
    tax = sum(taxes)
    lines.append(f"Sub Total {indian(sum(bases))}")
    if same:
        lines += [f"CGST {indian(tax // 2)}", f"SGST {indian(tax - tax // 2)}"]
    else:
        lines.append(f"IGST {indian(tax)}")
    total = sum(bases) + tax
    adj = (total + 50) // 100 * 100 - total if rng.randrange(2) else 0
    if adj:
        lines.append(f"Round off {indian(adj)}")
    total += adj
    paid = rng.choice([0, 0, total // 5])
    lines += [
        f"Grand Total INR {indian(total)}",
        f"Received {indian(paid)}",
        f"Balance Payable {indian(total - paid)}",
    ]
    if bank:
        lines.append(
            f"Plains Bank A/c {fields['Account number']} IFSC {fields['11-character IFSC']}"
        )
    if rng.randrange(2):
        lines.append("Tax summary by rate")
        for rate in sorted(set(rates)):
            idx = [j for j in range(n) if rates[j] == rate]
            lines.append(
                f"{rate}% {indian(sum(bases[j] for j in idx))} {indian(sum(taxes[j] for j in idx))}"
            )
    fields.update(
        {
            "Number of billed": n,
            "Total discount": money(sum(discounts)),
            "Total GST on": money(sum(t for t, r in zip(taxes, rates, strict=True) if r == 18)),
            "Days from": gap,
            "Description, exactly": names[bases.index(max(bases))],
            "Total GST across": money(tax),
            "Taxable value": money(min(bases)),
            "Sum of the taxable values of lines": money(
                sum(b for b, r in zip(bases, rates, strict=True) if r <= 5)
            ),
            "Sum of the taxable values of the lines": money(
                sum(b for b, r in zip(bases, rates, strict=True) if r == max(rates))
            ),
            "Number of lines with a GST": sum(r <= 5 for r in rates),
            "Number of lines with a taxable": sum(b >= 1_000_000 for b in bases),
            "Total SGST": money(tax - tax // 2) if same else None,
            "Final invoice": money(total),
            "Balance still": money(total - paid),
        }
    )
    return lines, fields


def statement(rng):
    n = rng.choice([12, 20, 28, 40, 54, 68])
    start = date(2026, rng.randint(1, 10), 1)
    end = start + timedelta(days=rng.choice([26, 50, 54]))
    dates = sorted(start + timedelta(days=rng.randint(0, (end - start).days)) for _ in range(n))
    name, joint = rng.sample(NAMES, 2)
    acct = digits(rng, 13)
    if rng.random() < 0.4:
        acct = "X" * 8 + acct[8:]
    fields = {
        "9-digit": digits(rng, 9) if rng.random() < 0.55 else None,
        "First date": start.isoformat(),
        "Last date": end.isoformat(),
        "Primary account": name + " Rao",
        "Joint account": joint + " Pillai" if rng.random() < 0.35 else None,
        "Type of account": rng.choice(["Current", "Savings"]),
        "Nomination": rng.choice(["Registered", "Not registered"]),
        "Name of the bank": "Commercial Union Bank",
        "Branch name": rng.choice(TOWNS) + " Main",
        "11-character": "CUNI0" + digits(rng, 6),
        "Customer ID": digits(rng, 8),
        "Account number": acct,
    }
    lines = [
        "Commercial Union Bank",
        f"Branch {fields['Branch name']} IFSC {fields['11-character']}",
        f"{fields['Type of account']} account {acct}   CIF {fields['Customer ID']}",
        f"Holder: {fields['Primary account']}     Nomination: {fields['Nomination']}",
    ]
    if fields["Joint account"]:
        lines.append("Joint holder: " + fields["Joint account"])
    if fields["9-digit"]:
        lines.append("MICR: " + fields["9-digit"])
    lines += [
        f"Statement from {start:%d/%m/%Y} to {end:%d/%m/%Y}",
        "Date | Narration | Reference | Amount | Balance",
    ]
    opening = rng.randint(12400000, 65000000)
    balance = opening
    balances, debits, credits, channels = [], [], [], []
    dr_i, cr_i = rng.sample(range(n), 2)
    for i, day in enumerate(dates):
        if i and i % 24 == 0:
            lines += [
                f"Page {1 + i // 24}   Account {acct}",
                "Balance brought forward " + indian(balance),
                "Date | Narration | Reference | Amount | Balance",
            ]
        kind = rng.choice(
            ["UPI/", "UPI/", "UPI/", "ATM WDL/", "NEFT/", "IMPS/", "SMS ALERT FEE", "POS/"]
        )
        if i == dr_i:
            kind = "ATM WDL/"
        if i == cr_i or balance < 4000000:
            kind = "SALARY/"
        is_cr = kind == "SALARY/" or (kind in ("UPI/", "IMPS/", "NEFT/") and rng.random() < 0.37)
        value = rng.randint(1200, 2350000)
        if kind == "SMS ALERT FEE":
            value = rng.choice([590, 1180, 1770, 2360])
        if kind == "SALARY/":
            value = rng.randint(4000000, 10500000)
        if kind == "ATM WDL/":
            value = rng.randint(1, 20) * 100000
        debits.append(0 if is_cr else value)
        credits.append(value if is_cr else 0)
        channels.append(kind)
        balance += credits[-1] - debits[-1]
        balances.append(balance)
        suffix = "" if kind == "SMS ALERT FEE" else digits(rng, 8)
        mark = ("Cr" if is_cr else "Dr") if rng.random() < 0.75 else ""
        cells = [
            day.strftime("%d/%m/%Y"),
            kind + suffix,
            digits(rng, 10),
            indian(value) + mark,
            indian(balance),
        ]
        lines.append(rng.choice([" | ", "  ", "\n"]).join(cells))
    dc = sum(v > 0 for v in debits)
    assert balance == opening + sum(credits) - sum(debits)
    lines.extend(
        [
            "Opening | Debit Count | Debit Total | Credit Count | Credit Total | Closing",
            f"{indian(opening)} {dc} {indian(sum(debits))} {n - dc} {indian(sum(credits))} {indian(balance)}",
        ]
    )

    def by(prefix):
        return sum(v for v, c in zip(debits, channels, strict=True) if c.startswith(prefix))

    fields.update(
        {
            "Sum of all UPI": money(by("UPI/")),
            "Sum of all ATM": money(by("ATM")),
            "Number of transactions": sum(
                d + c >= 1000000 for d, c in zip(debits, credits, strict=True)
            ),
            "Closing balance minus": money(balance - opening),
            "Date of the single": dates[debits.index(max(debits))].isoformat(),
            "Number of debits of": sum(d >= 500000 for d in debits),
            "Sum of SMS": money(by("SMS")),
            "Date of the transaction": dates[balances.index(min(balances))].isoformat(),
            "Balance at the end": money(balance),
            "Sum of all credits": money(sum(credits)),
            "Sum of debits dated": money(
                sum(v for v, d in zip(debits, dates, strict=True) if d.month == start.month)
            ),
            "Sum of credits dated": money(
                sum(v for v, d in zip(credits, dates, strict=True) if d.month != start.month)
            ),
            "Lowest running": money(min(balances)),
            "Balance at the start": money(opening),
            "Amount of the single": money(max(credits)),
            "Sum of all debits that": money(sum(debits) - by("UPI/")),
            "Number of debit transactions": dc,
            "Number of credit transactions": n - dc,
            "Sum of all debits in": money(sum(debits)),
        }
    )
    return lines, fields


def support(rng):
    day = date(2026, rng.randint(1, 11), rng.randint(1, 27))
    wait, age = rng.randint(1, 18), rng.randint(2, 54)
    agent = rng.choice(NAMES)
    qty = rng.sample(range(1, 49), rng.randint(2, 5))
    products = rng.sample(PRODUCTS, len(qty))
    invoice_id, ticket, customer = [digits(rng, 7) for _ in range(3)]
    amount = rng.randint(500, 62000) * 100
    refund = rng.randrange(100, amount // 2)
    issue = rng.choice(
        [
            "Overcharged",
            "Duplicate charge",
            "Wrong item delivered",
            "Damaged goods",
            "Short delivery",
        ]
    )
    method = rng.choice(["Bank transfer", "Credit note"])
    company = rng.choice(NAMES) + " Trading"
    lines = [
        f"Call date {day:%d %b %Y}",
        f"Agent: This is {agent}, can I take your customer ID?",
        f"Buyer: {customer}, {company}. My issue is {issue}. Invoice {digits(rng, 7)}, sorry, I mean {invoice_id}.",
        f"Agent: Right, the one dated {day - timedelta(days=age):%d %b %Y} for INR {indian(amount)}?",
        "Buyer: Yes. These are the affected items.",
        *[f"Buyer: {q} units of {p}." for p, q in zip(products, qty, strict=True)],
    ]
    if rng.randrange(2):
        lines.append(f"Buyer: Wait, withdraw {products[-1]} from the complaint. Those were fine.")
        qty.pop()
    lines.extend(
        [
            f"Agent: The refund we can agree to is INR {indian(refund)} by {method}.",
            f"Agent: Ticket {ticket}, resolved in {wait} calendar days from today.",
            "Buyer: I agree. Thanks.",
        ]
    )
    return lines, {
        "Date of the call": day.isoformat(),
        "Customer's company": company,
        "Customer ID": customer,
        "Refund or credit agreed": money(refund),
        "Date the agent": (day + timedelta(days=wait)).isoformat(),
        "Number of items the complaint": len(qty),
        "Sum of the quantities": sum(qty),
        "Agreed refund": money((10000 * refund + amount // 2) // amount),
        "Days from the call": wait,
        "Days from the invoice": age,
        "What the complaint": issue,
        "First name": agent,
        "Ticket number": ticket,
        "Invoice number in question": invoice_id,
        "Date of that invoice": (day - timedelta(days=age)).isoformat(),
        "Amount on the invoice": money(amount),
        "How the customer": method,
    }


def order(rng, call):
    n = rng.randint(3, 7)
    items = rng.sample(PRODUCTS, n)
    qty = [rng.choice([1, 2, 5, 10, 25, 50, 100, rng.randint(4, 180)]) for _ in items]
    rates = rng.sample(range(1800, 360000), n)
    revised = rates.copy()
    updated = qty.copy()
    remove = {rng.randrange(n)} if rng.random() < 0.4 else set()
    keep = [i for i in range(n) if i not in remove]
    for i in rng.sample(keep, rng.choice([0, 0, 1, 1, 2])):
        updated[i] += rng.randint(1, 33)
    for i in rng.sample(keep, rng.choice([0, 0, 1, 1, 2])):
        revised[i] -= rng.randint(1, rates[i] // 6)
    d = date(2026, rng.randint(1, 12), rng.randint(1, 28))
    lead = rng.choice([7, 10, 14, 15, 21, 28, 30, 45])
    final = d + timedelta(days=lead)
    early = final - timedelta(days=rng.choice([2, 3, 5])) if rng.random() < 0.5 else None
    town = rng.choice(TOWNS)
    deposit = rng.choice([None, None, 0, 10, 20, 25, 50])
    qt, po, old = ["QT-" + digits(rng, 6), "PO-" + digits(rng, 6), None]
    if not call and rng.random() < 0.3:
        old = "PO-" + digits(rng, 5)
    agent, buyer = rng.sample(NAMES, 2)
    cid, number = digits(rng, 7), digits(rng, 9)
    who = [buyer, agent]
    phones = ["9" + digits(rng, 9) for _ in who]

    def contact(seller):
        p = who[seller]
        return f"{p} Rao | {p} Systems | {p.lower()}@example.org | {phones[seller]}"

    def description(i, counts, prices):
        return f"{items[i]} - {counts[i]} units @ INR {indian(prices[i])} each"

    if call:
        lines = [
            f"Recorded {d:%d %B %Y}",
            f"Agent: {agent} here. Do you have an account?",
            f"Caller: Yes, {cid}. I'm from {buyer} Systems. Let's finalise the order for {town}.",
            "Agent: Here are the quantities and unit prices I have.",
        ]
    else:
        lines = [
            f"From: {contact(1)}",
            f"Date: {d - timedelta(days=3):%d %b %Y}",
            f"Subject: Offer {qt}",
            "Our quotation as requested, rates in INR.",
        ]
    lines.extend(description(i, qty, rates) for i in range(n))
    if call:
        lines.append(f"Caller: Can we have these by {early or final:%d %B %Y}?")
    else:
        lines.extend(
            [
                f"\nFrom: {contact(0)}",
                f"Date: {d:%d %b %Y}",
                f"Subject: Order {old or po}",
                f"Confirming the quotation for {town}. Please deliver by {early or final:%d/%m/%Y}.",
            ]
        )
        if old:
            lines.append(f"Please cancel {old} entirely and replace with {po} dated today.")
    for i in sorted(remove):
        lines.append(f"Buyer: Drop {items[i]} from this order completely.")
    for i in keep:
        if updated[i] != qty[i]:
            lines.append(f"Buyer: Correct {items[i]} to {updated[i]} units.")
        if revised[i] != rates[i]:
            lines.append(f"Supplier: Revising {items[i]} to INR {indian(revised[i])} per unit.")
    if deposit is not None:
        lines.append(f"Supplier: An advance of {deposit}% has been agreed.")
    if call:
        if early:
            lines.append("Agent: That date is too early.")
        lines.append(
            f"Agent: Delivery confirmed in {lead} calendar days from today. Order {number}."
        )
        lines.append("Caller: Fine, agreed.")
    else:
        lines += [
            f"\nFrom: {contact(1)}",
            f"Date: {d + timedelta(days=1):%d %b %Y}",
            f"Subject: Confirmation {po}",
            "Confirmed order as amended:",
        ]
        lines.extend(description(i, updated, revised) for i in keep)
        lines.append(f"Delivering to {town} on {final:%d %B %Y}.")
    total = sum(updated[i] * revised[i] for i in keep)
    saving = money(sum(updated[i] * (rates[i] - revised[i]) for i in keep))

    def role(a, b):
        return {"purchaser": a, "customer": a, "seller": b}

    return lines, {
        "The supplier's quotation": qt,
        "The buyer's purchase order": po,
        "City the goods": town,
        "Value of the final": money(total),
        "Number of items cancelled": len(remove),
        "Sum of the final quantities": sum(updated[i] for i in keep),
        "Value in INR of the items": money(sum(qty[i] * rates[i] for i in remove)),
        "Total saving": saving,
        "Description, exactly": items[max(keep, key=revised.__getitem__)],
        "Number of items (not": sum(updated[i] != qty[i] or rates[i] != revised[i] for i in keep),
        "Delivery date as": final.isoformat(),
        "Days from the order": lead,
        "An earlier purchase": old,
        "The earlier delivery": early.isoformat() if early else None,
        "Advance payment": deposit,
        "Date the order": d.isoformat(),
        "Company name": role(*(n + " Systems" for n in who)),
        "Contact person's full": role(*(n + " Rao" for n in who)),
        "Contact person's email": role(*(n.lower() + "@example.org" for n in who)),
        "Phone number": role(*phones),
        "Date of the call": d.isoformat(),
        "The date the customer": early.isoformat() if early else None,
        "Number of items in": len(keep),
        "Saving from discounts": saving,
        "Advance payable": money((total * deposit + 50) // 100) if deposit is not None else None,
        "Days from the call": lead,
        "Delivery date finally": final.isoformat(),
        "Customer's company": buyer + " Systems",
        "Customer ID": cid,
        "Order number": number,
        "First name": agent,
    }


def generate_rows(repeats=6, seed=471532):
    rng = random.Random(seed)
    specs = contracts()
    for _ in range(repeats):
        rng.shuffle(specs)
        for family, layout, question, schema in specs:
            key = rng.getrandbits(64)
            rr = random.Random(key)
            if family == "statement":
                lines, values = statement(rr)
            elif family == "invoice":
                lines, values = invoice(rr)
            elif layout == "support_call":
                lines, values = support(rr)
            else:
                lines, values = order(rr, family == "call")
            target = fill(schema, values)
            yield {
                "family": family,
                "case_seed": key,
                "messages": format_chat("\n".join(lines), question, schema, target),
            }


def assemble(seed=471532):
    task_rows = list(generate_rows(seed=seed))
    if len(task_rows) != 504:
        raise ValueError("Unexpected number of dev specifications")
    # Each batch uses six new documents plus two fresh tasks to retain broad behavior.
    replay = list(generate(21, seed + 1))
    rng = random.Random(seed + 2)
    for i in range(84):
        batch = task_rows[i * 6 : i * 6 + 6] + replay[i * 2 : i * 2 + 2]
        rng.shuffle(batch)
        yield from batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(assemble())
    with args.output.open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
    print(len(rows), Counter(r["family"] for r in rows))


if __name__ == "__main__":
    main()
