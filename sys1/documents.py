"""Invent financial documents with auditable integer-paise targets and OCR variation."""

import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from .curriculum import NAMES, PRODUCTS, TOWNS, leaf, meeting, package, purchase
from .payroll import payslip
from .synthetic import money


def indian(paise):
    """Render whole lakhs and crores without changing an amount's precision."""
    whole, fraction = divmod(abs(paise), 100)
    left, right = divmod(whole, 1000)
    sign = "-" if paise < 0 else ""
    if not left:
        return f"{sign}{right}.{fraction:02d}"
    suffix = f",{right:03d}.{fraction:02d}"
    while left >= 100:
        left, part = divmod(left, 100)
        suffix = f",{part:02d}" + suffix
    return f"{sign}{left}{suffix}"


def sample(rng, fields, n):
    return {k: fields[k] for k in rng.sample(list(fields), n)}


def document(rng, lines, question, direct, computed):
    for spec, _ in [*direct.values(), *computed.values()]:
        t = spec["type"][0]
        if t == "number":
            spec["description"] += " Use a numeric value with no commas or units."
        if rng.random() < 0.8:
            spec["description"] += " Return null only when unavailable."
    return package("\n".join(lines), question, direct, computed, rng.getrandbits(64))


def invoice(rng, n):
    issued = date(2026, rng.randrange(1, 11), rng.randrange(1, 29))
    days = rng.choice([7, 15, 30, 45, 60, 90])
    due = issued + timedelta(days=days)
    fmt = rng.choice(["%d-%m-%Y", "%d %b %Y", "%d/%m/%Y"])
    number = f"INV/{rng.randrange(1000, 9999)}"
    city = rng.choice(TOWNS)
    split = rng.choice([True, False])
    name = rng.sample(PRODUCTS, n)
    lines = [
        f"{rng.choice(NAMES)} Goods & Services     Tax Invoice     {number}",
        f"Date of issue {issued.strftime(fmt)}   Due by {due.strftime(fmt)}",
        f"Bill to: {rng.choice(NAMES)} Enterprises, {city}",
        "No. Particulars HSN Qty UoM Price Disc% Taxable Amount GST% GST",
    ]
    net, gst, tax, discounts, table = [], [], [], [], []
    reduced = rng.sample(range(n), rng.choice([0, 0, 1, 1, 2, 3]))
    for i in range(n):
        qty = rng.choice([1, 1, 2, 3, 5, 10, 15, 25, 50, 100, 250, rng.randint(2, 290)])
        price = rng.randrange(1120, rng.choice([9000, 29000, 110000, 580000]))
        off = rng.choice([25, 50, 100, 150, 200]) if i in reduced else 0
        gross = qty * price
        value = (gross * (1000 - off) + 500) // 1000
        discounts.append(gross - value)
        rate = rng.choice([5, 12, 18, 18, 28])
        vat = (value * rate + 50) // 100
        net.append(value)
        gst.append(rate)
        tax.append(vat)
        hsn = rng.randint(1000, 9999)
        if i == 10:
            lines.extend([f"Carry forward {indian(sum(net[:-1]))}", f"Page 2 {number}", lines[3]])
        cells = [
            f"{i + 1} {name[i]}",
            f"{hsn} {qty} Nos {indian(price)} {off / 10:g}",
            f"{indian(value)} {rate}% {indian(vat)}",
        ]
        lines.append(rng.choice([" ", " ", "  ", "\n", " | "]).join(cells))
        table.append(f"{hsn}\n{indian(value)} {rate}%\n{indian(vat)}")
    subtotal = sum(net)
    total_tax = sum(tax)
    total = subtotal + total_tax
    adjust = (total + 50) // 100 * 100 - total if rng.randrange(4) else 0
    lines.append(f"Taxable total\n{indian(subtotal)}")
    if split:
        lines.extend(
            [
                f"Central GST {indian(total_tax // 2)}",
                f"State GST {indian(total_tax - total_tax // 2)}",
            ]
        )
    else:
        lines.append(f"IGST\n{indian(total_tax)}")
    if adjust:
        lines.append(f"Rounding adjustment\n{indian(adjust)}")
    lines.append(f"Grand Total ₹ {indian(total + adjust)}")
    if n <= 12 and rng.random() < 0.7:
        lines.extend(["HSN / Tax base / GST rate / Amount", *table])
    lines.append("For the supplier, authorised signatory")
    direct = {
        "invoice_id": (leaf("Invoice number with any prefixes.", "string"), number),
        "bill_city": (leaf("Customer city.", "string"), city),
        "invoice_date": (leaf("Billing date (YYYY-MM-DD).", "string"), issued.isoformat()),
        "due_date": (leaf("Payment due date in YYYY-MM-DD.", "string"), due.isoformat()),
        "taxable_total": (leaf("Total before tax."), money(subtotal)),
        "payable": (leaf("Final total including any rounding."), money(total + adjust)),
        "purchase_ref": (leaf("Purchase order reference.", "string"), None),
        "tax_mode": (
            leaf("Type of GST.", "string", ["CGST+SGST", "IGST"]),
            "CGST+SGST" if split else "IGST",
        ),
    }
    low = [i for i in range(n) if gst[i] <= 5]
    high = [i for i in range(n) if gst[i] == max(gst)]
    computed = {
        "lines": (leaf("How many billed items, excluding summaries?", "integer"), n),
        "highest_rate_base": (
            leaf("Combined taxable amounts of all items at the maximum GST percentage."),
            money(sum(net[i] for i in high)),
        ),
        "discount": (
            leaf("Overall discount, gross cost less taxable amounts. Zero if none."),
            money(sum(discounts)),
        ),
        "low_gst_count": (
            leaf("Count lines with a tax rate no more than 5%.", "integer"),
            len(low),
        ),
        "low_gst_base": (
            leaf("Total taxable amount at rates up to 5% inclusive, zero if absent."),
            money(sum(net[i] for i in low)),
        ),
        "gst_18": (
            leaf("Combined tax on items at 18% GST, zero if none."),
            money(sum(v for v, r in zip(tax, gst, strict=True) if r == 18)),
        ),
        "all_tax": (
            leaf("GST before rounding (sum of central and state GST or integrated GST)."),
            money(total_tax),
        ),
        "credit_days": (leaf("Gap from issue to due date in calendar days.", "integer"), days),
        "min_line": (leaf("Smallest single taxable amount."), money(min(net))),
        "largest_name": (
            leaf(
                "Copy the description of the first line attaining the greatest taxable amount.",
                "string",
            ),
            name[net.index(max(net))],
        ),
        "large_rows": (
            leaf("Number of lines whose taxable amount is at least 10,000.", "integer"),
            sum(v >= 1_000_000 for v in net),
        ),
    }
    return document(
        rng,
        lines,
        "Extract the details of the bill.",
        sample(rng, direct, 4),
        sample(rng, computed, 8),
    )


def statement(rng, n):
    ref = str(rng.randint(10**10, 10**12))
    kind = rng.choice(["Savings", "Current"])
    start = date(2026, rng.randrange(1, 11), 1)
    dates = sorted(start + timedelta(days=rng.randrange(56)) for _ in range(n))
    opening = rng.randrange(12_000_000, 46_000_000)
    heading = "Date Details Reference Value date Withdrawal Deposit Balance"
    lines = [
        f"{rng.choice(TOWNS)} Branch    Account number {ref}",
        f"Product: {kind.upper()} ACCOUNT   Status active",
        f"Period: {start:%d/%m/%Y} to {start + timedelta(days=55):%d/%m/%Y}",
        heading,
    ]
    channels = {
        "UPI/": (1500, 850000),
        "ATM WDL/": (150000, 1950000),
        "IMPS/": (40000, 2300000),
        "NEFT CR/": (1000000, 8700000),
        "SALARY CREDIT/": (3500000, 18000000),
        "CHQ PAID/": (600000, 7600000),
        "SMS ALERT": (950, 3800),
    }
    kinds = rng.choices(list(channels), weights=[36, 9, 14, 11, 2, 8, 6], k=n)
    kinds[:2] = ["SALARY CREDIT/", "CHQ PAID/"]
    rng.shuffle(kinds)
    values, balances = [], []
    balance = opening
    for i, (dt, channel) in enumerate(zip(dates, kinds, strict=True)):
        if i and i % 24 == 0:
            lines.extend([f"Account statement {ref} Page {i // 24 + 1}", heading])
        v = rng.randrange(*channels[channel])
        if "CR" in channel or (channel in ("UPI/", "IMPS/") and rng.random() < 0.2):
            v = -v
        if balance - v < 0:
            channel = kinds[i] = "NEFT CR/"
            v = -v
        values.append(v)
        balance -= v
        balances.append(balance)
        num = str(rng.randrange(10**8, 10**11))
        label = channel + num if channel != "SMS ALERT" else "SMS ALERT FEE"
        gap = rng.choice([" ", " ", "\n", "   "])
        lines.append(
            gap.join([f"{dt:%d/%m/%Y} {label}", f"{dt:%d/%m/%Y}", indian(abs(v)), indian(balance)])
        )
    debit = sum(max(v, 0) for v in values)
    credit = sum(max(-v, 0) for v in values)
    dr = sum(v > 0 for v in values)
    assert opening + credit - debit == balance
    gap = rng.choice(["\n", " ", "   "])
    lines.extend(
        [
            "STATEMENT SUMMARY",
            "Opening Bal Dr Count Cr Count Total Dr Total Cr Closing Bal",
            gap.join(
                [
                    indian(opening),
                    str(dr),
                    str(n - dr),
                    indian(debit),
                    indian(credit),
                    indian(balance),
                ]
            ),
        ]
    )
    direct = {
        "account_number": (leaf("Bank account number.", "string"), ref),
        "opening": (leaf("Balance before the period."), money(opening)),
        "closing": (leaf("End of period balance."), money(balance)),
        "debit_total": (leaf("Total withdrawals during the period."), money(debit)),
        "credit_total": (leaf("Sum of deposits."), money(credit)),
        "credit_count": (leaf("Count of credits.", "integer"), n - dr),
        "debit_count": (leaf("Number of debits.", "integer"), dr),
    }
    base = sample(rng, direct, 4)
    base[rng.choice(["product_type", "account_type", "category"])] = (
        leaf("Account product category.", "string", ["Savings", "Current"]),
        kind,
    )
    computed = {
        "balance_delta": (
            leaf("Net change in balance, closing less opening with the correct sign."),
            money(balance - opening),
        ),
        "max_credit": (leaf("Largest individual deposit."), money(-min(values))),
        "min_balance": (leaf("Lowest post-transaction balance."), money(min(balances))),
        "minimum_date": (
            leaf("Date of the first lowest balance after a transaction, YYYY-MM-DD.", "string"),
            dates[balances.index(min(balances))].isoformat(),
        ),
        "biggest_debit_date": (
            leaf("First date when the largest withdrawal occurred in YYYY-MM-DD.", "string"),
            dates[values.index(max(values))].isoformat(),
        ),
        "over_10k": (
            leaf("Number of amounts of INR 10,000 or more, including deposits.", "integer"),
            sum(abs(v) >= 1_000_000 for v in values),
        ),
        "large_debits": (
            leaf("Count of withdrawals of 5,000 or higher.", "integer"),
            sum(v >= 500_000 for v in values),
        ),
        "sms_total": (
            leaf("Total debited for SMS alerts, zero if absent."),
            money(sum(values[i] for i, k in enumerate(kinds) if k == "SMS ALERT")),
        ),
        "atm_total": (
            leaf("Total debited at ATMs, zero if absent."),
            money(sum(values[i] for i, k in enumerate(kinds) if k == "ATM WDL/")),
        ),
        "month_two_credits": (
            leaf("Sum of credits in the second month, zero if absent."),
            money(
                sum(
                    -values[i]
                    for i, d in enumerate(dates)
                    if d.month != start.month and values[i] < 0
                )
            ),
        ),
    }
    return document(rng, lines, "Report on this bank statement.", base, sample(rng, computed, 8))


def order(rng, n):
    issued = date(2026, rng.randrange(1, 10), rng.randint(1, 27))
    gap = rng.choice([7, 10, 14, 15, 21, 25, 28, 30, 45, 60])
    delta = rng.choice([0, 0, 2, 3, 7, 10])
    first_due = issued + timedelta(days=gap)
    delivery = first_due + timedelta(days=delta)
    ref, back = [f"PO/{k}" for k in rng.sample(range(1000, 9999), 2)]
    cancel = rng.randrange(n) if rng.randrange(4) == 0 else None
    replace = cancel is not None and rng.choice([True, False])
    available = [i for i in range(n) if i != cancel]
    changed = rng.choice(available)
    names = rng.sample(PRODUCTS, n)
    city = rng.choice(TOWNS)
    q = [
        rng.choice([1, 2, 3, 5, 8, 10, 20, 25, 50, 100, 200, 500, rng.randrange(1, 200)])
        for _ in names
    ]
    price = [rng.randrange(800, rng.choice([3500, 80000, 500000])) for _ in names]
    units = rng.choices(["Nos", "Kg", "Set", "Sqft", "Hrs"], k=n)
    customer, agent = rng.sample(NAMES, 2)

    def header(name, day, subject):
        return f"\nFrom: {name}\nDate: {day:%d/%m/%Y} 10:30\nSubject: {subject}\n"

    def items(take):
        return [
            f"{j}. {names[i]} - {q[i]} {units[i]} @ Rs. {indian(price[i])}"
            for j, i in enumerate(take, 1)
        ]

    lines = [
        header(
            agent,
            issued - timedelta(days=rng.randrange(1, 10)),
            f"Quotation QT-{rng.randint(1000, 9999)}",
        ),
        f"Dear {customer}, please find our proposal for the full list below.",
        *items(range(n)),
        "The offer is valid for ten days.",
        header(customer, issued, f"Purchase order {back if replace else ref}"),
        f"Please process the purchase order dated {issued:%d/%m/%Y}.",
        *items(range(n)),
        f"Deliver by {first_due:%d/%m/%Y} to {city}.",
    ]
    if replace:
        lines.append(f"The PO {back} is now cancelled in full and will be replaced.")
    if cancel is not None:
        lines.append(f"Remove {names[cancel]} from the list completely.")
    saving = 0
    if rng.choice([True, False]):
        new_price = (price[changed] * rng.choice([90, 95, 98]) + 50) // 100
        lines.extend(
            [
                header(agent, issued + timedelta(days=1), "Revised prices"),
                f"We can lower the rate for {names[changed]} to INR {indian(new_price)}.",
            ]
        )
        saving = price[changed] - new_price
        price[changed] = new_price
    if rng.choice([True, False]) or not saving:
        q[changed] += rng.choice([1, 2, 5, 10])
        lines.append(f"Please increase {names[changed]} to {q[changed]} {units[changed]}.")
    lines.extend(
        [
            header(customer, issued + timedelta(days=2), f"Confirmation {ref}"),
            f"Final order as agreed for {city}. Please send only these items.",
            *items(available),
            f"Delivery requested on {delivery:%d/%m/%Y}.",
            f"Thanks, {customer}",
        ]
    )
    direct = {
        "active_order": (leaf("Final valid order reference.", "string"), ref),
        "previous_order": (
            leaf("Voided order ID if the entire PO was withdrawn.", "string"),
            back if replace else None,
        ),
        "city": (leaf("Delivery location.", "string"), city),
        "first_date": (
            leaf("Delivery date requested on the original PO, YYYY-MM-DD.", "string"),
            first_due.isoformat(),
        ),
        "delivery": (
            leaf("Last confirmed delivery date in YYYY-MM-DD.", "string"),
            delivery.isoformat(),
        ),
    }
    computed = {
        "lead_days": (
            leaf("Calendar days from first purchase order date to final delivery.", "integer"),
            gap + delta,
        ),
        "lines_changed": (
            leaf("How many continuing items changed in quantity or price?", "integer"),
            1,
        ),
        "units": (leaf("Total quantity on all remaining lines."), sum(q[i] for i in available)),
        "final_value": (
            leaf("Combined value of all confirmed quantities at final prices."),
            money(sum(q[i] * price[i] for i in available)),
        ),
        "savings": (
            leaf("Total reductions to unit prices multiplied by last agreed quantities, or zero."),
            money(saving * q[changed]),
        ),
        "removed_value": (
            leaf("Price times quantity of dropped lines; zero if none."),
            money(0 if cancel is None else q[cancel] * price[cancel]),
        ),
        "dropped": (leaf("Count of removed lines.", "integer"), int(cancel is not None)),
        "highest_price": (
            leaf(
                "Name of retained line with highest final unit price, first in case of ties.",
                "string",
            ),
            names[max(available, key=lambda i: price[i])],
        ),
    }
    return document(
        rng,
        lines,
        "Read the correspondence and give the final order details.",
        sample(rng, direct, 3),
        sample(rng, computed, 7),
    )


def generate(steps, seed):
    rng = random.Random(seed)
    for i in range(steps):
        families = [
            "invoice",
            "invoice",
            "statement",
            "order",
            "meeting",
            "payroll",
            ("invoice" if i % 2 else "statement"),
            ("call" if i % 2 else "order"),
        ]
        rng.shuffle(families)
        for family in families:
            key = rng.getrandbits(64)
            r = random.Random(key)
            if family == "invoice":
                chat = invoice(r, r.choice([4, 5, 6, 8, 10, 12, 15, 18, 21]))
            elif family == "statement":
                chat = statement(r, r.choice([18, 24, 32, 40, 48, 50]))
            elif family == "order":
                chat = order(r, r.choice([3, 4, 5, 6]))
            elif family == "meeting":
                chat = meeting(r)
            elif family == "call":
                chat = purchase(r, key, r.randint(3, 6), r.randrange(2), call=True)
            elif family == "payroll":
                chat = payslip(key, r.choice(["columns", "ytd"]))["messages"]
            yield {"family": family, "case_seed": key, "messages": chat}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--seed", type=int, default=329)
    args = p.parse_args()
    rows = list(generate(args.steps, args.seed))
    with args.output.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print(Counter(r["family"] for r in rows))


if __name__ == "__main__":
    main()
