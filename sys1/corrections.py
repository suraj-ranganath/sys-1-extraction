"""Short arithmetic corrections and full-document rehearsal for a second 9B stage."""

import argparse
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from .curriculum import NAMES, PRODUCTS, TOWNS, leaf, meeting, purchase
from .documents import document, indian, invoice, order, sample, statement
from .payroll import payslip
from .synthetic import money


def salary(r):
    """Synthetic employee amounts. Deductions are arbitrary, with no tax-law assumptions."""
    ref = f"E{r.randrange(10000, 99999)}"
    month = date(2026, r.randrange(1, 13), 1)
    working = r.randrange(24, 29)
    unpaid = r.randrange(5)
    staff = " ".join(r.sample(NAMES, 2))
    location = r.choice(TOWNS)
    unit = r.choice([100, 100, 100, 25, 1])

    def draw(start, end):
        return r.randrange(100 * start // unit, 100 * end // unit) * unit

    def optional(lo, hi):
        return r.choice([0, draw(lo, hi)])

    earn = {
        "Basic": draw(15000, 80000),
        "HRA": draw(3000, 28000),
        "Transport allowance": draw(500, 3500),
        "Special allowance": draw(500, 8000),
        "Variable pay": optional(500, 8000),
        "Overtime": optional(100, 2000),
        "Arrears": optional(300, 3000),
    }
    deduct = {
        "Employees PF": draw(1200, 4500),
        "Professional tax": r.choice([0, 20000, 25000]),
        "Income tax": optional(500, 9500),
        "Insurance": draw(100, 1000),
        "Advance adjustment": optional(1000, 4000),
    }
    pre = sum(earn.values())
    held = sum(deduct.values())
    total = pre - held
    deductions = list(deduct)
    incomes = list(earn)
    r.shuffle(deductions)
    r.shuffle(incomes)
    lines = [
        f"{location} | {r.choice(NAMES)} Operations | Pay statement for {month:%B %Y}",
        f"Employee: {staff}  Code {ref}   Work days {working}   LOP days {unpaid}",
    ]
    unit_ytd = r.choice([False, True])
    if unit_ytd:
        lines.append("Monthly payroll in rupees. Labels | This month | Fiscal YTD")
        for title, items, vals in [("Earnings", incomes, earn), ("Deductions", deductions, deduct)]:
            lines.append(title)
            for k in items:
                lines.append(f"{k} | {indian(vals[k])} | {indian(vals[k] + draw(0, 95000))}")
    else:
        lines.append("EARNINGS       CURRENT AMOUNT    DEDUCTIONS    CURRENT AMOUNT")
        for i, k in enumerate(incomes):
            row = f"{k}   {indian(earn[k])}"
            if i < len(deductions):
                d = deductions[i]
                row += f"   {d}   {indian(deduct[d])}"
            lines.append(row)
    if r.random() < 0.8:
        lines.append(f"Total earned {indian(pre)}  Total withheld {indian(held)}")
    if r.random() < 0.7:
        lines.append(f"Net payable INR {indian(total)}")
    lines.append(f"Employer contribution to PF (outside earnings) {indian(draw(1000, 6500))}")
    direct = {
        "emp_id": (leaf("Staff code, with prefix.", "string"), ref),
        "location": (leaf("City name alone.", "string"), location),
        "employee": (leaf("Full name.", "string"), staff),
        "period": (leaf("Month of payroll YYYY-MM.", "string"), month.strftime("%Y-%m")),
        "tax_number": (leaf("Personal tax ID if printed.", "string"), None),
        "base": (leaf("Basic salary."), money(earn["Basic"])),
    }
    computed = {
        "deducted": (
            leaf("Sum of current deductions excluding employer-side payments."),
            money(held),
        ),
        "paid": (leaf("Take-home salary this month."), money(total)),
        "gross": (leaf("Earnings before deduction."), money(pre)),
        "other_pay": (leaf("Total current earnings other than Basic."), money(pre - earn["Basic"])),
        "attendance": (leaf("Work days less loss-of-pay days.", "integer"), working - unpaid),
        "all_taxes": (
            leaf("Sum of this month's professional tax and income tax."),
            money(deduct["Professional tax"] + deduct["Income tax"]),
        ),
        "supplemental": (
            leaf("This month's arrears and overtime combined."),
            money(earn["Overtime"] + earn["Arrears"]),
        ),
        "nonzero_earnings": (
            leaf("Count earning lines with positive current amounts.", "integer"),
            sum(v > 0 for v in earn.values()),
        ),
        "nonzero_debits": (
            leaf("How many deductions are above zero this month?", "integer"),
            sum(v > 0 for v in deduct.values()),
        ),
        "max_debit": (
            leaf(
                "Label of largest employee deduction. Use alphabetical order to break ties.",
                "string",
            ),
            max(sorted(deduct), key=deduct.get),
        ),
        "allowances": (
            leaf("Total housing (HRA), special and transport allowances."),
            money(earn["HRA"] + earn["Transport allowance"] + earn["Special allowance"]),
        ),
        "net_without_advance": (
            leaf("Current net pay if there were no advance adjustment."),
            money(total + deduct["Advance adjustment"]),
        ),
    }
    return document(
        r, lines, "Read this month's payslip.", sample(r, direct, 4), sample(r, computed, 8)
    )


def revision(r):
    base = date(2026, r.randint(1, 10), r.randint(1, 28))
    day = base + timedelta(days=r.choice([10, 12, 14, 15, 18, 21, 25, 30]))
    last = day + timedelta(days=r.randint(1, 12))
    no = f"PO-{r.randint(10000, 99999)}"
    names = r.sample(PRODUCTS, r.randint(3, 6))
    qty = [r.choice([1, 2, 3, 4, 5, 10, 15, 20, 25, 50, 100, 150, 200, 500]) for _ in names]
    prices = [
        r.randint(50, 3500) * 100 if r.randrange(2) else r.randint(100, 120000) for _ in names
    ]
    lines = [
        f"Date: {base - timedelta(days=r.randint(1, 6)):%d/%m/%Y}  Sales quotation",
        "These are our best rates per unit, in rupees.",
    ]

    def summary(indices):
        return [f"{names[i]} - {qty[i]} units @ Rs. {indian(prices[i])}" for i in indices]

    lines.extend(summary(range(len(names))))
    lines.extend(
        [
            f"Date: {base:%d/%m/%Y}. Please book {no} as quoted, for delivery by {day:%d/%m/%Y}.",
            f"Re: {no} | {base + timedelta(days=1):%d/%m/%Y}",
        ]
    )
    changed, deleted = r.sample(range(len(names)), 2)
    active = list(range(len(names)))
    dropped = 0
    if r.choice([True, False]):
        lines.append(f"Drop {names[deleted]} entirely.")
        dropped = prices[deleted] * qty[deleted]
        active.remove(deleted)
    qty[changed] += r.randint(1, 6)
    cut = r.choice([50, 100, 200, 500, 0, 0]) if prices[changed] > 500 else 0
    prices[changed] -= cut
    lines.extend(
        [
            f"Change {names[changed]} to {qty[changed]} units at {indian(prices[changed])} each.",
            "Revised order, now final. No substitutions.",
            *summary(active),
            f"Delivery date: {last:%d/%m/%Y}. Confirmed by both parties.",
        ]
    )
    direct = {
        "po": (leaf("Order ID.", "string"), no),
        "first_target": (leaf("Original delivery date, YYYY-MM-DD.", "string"), day.isoformat()),
        "current_date": (
            leaf("Agreed final delivery date, YYYY-MM-DD.", "string"),
            last.isoformat(),
        ),
    }
    figures = {
        "lead_time": (
            leaf("Days from placing the order to actual agreed delivery.", "integer"),
            (last - base).days,
        ),
        "extension": (
            leaf("Delay from originally planned delivery in days.", "integer"),
            (last - day).days,
        ),
        "final_units": (
            leaf("Sum of the final quantities after revisions and removals."),
            sum(qty[i] for i in active),
        ),
        "net_saving": (
            leaf("Savings on final quantities due to lower rates only. Zero if none."),
            money(qty[changed] * cut),
        ),
        "cancelled": (
            leaf("Value of lines cancelled using pre-cancellation rates, or zero."),
            money(dropped),
        ),
        "final_item_count": (leaf("Count the product lines in force.", "integer"), len(active)),
        "changed_items": (
            leaf("Number of retained products with any price or quantity changes.", "integer"),
            1,
        ),
        "gross": (
            leaf("Amount payable for the last order, units times rates added together."),
            money(sum(qty[i] * prices[i] for i in active)),
        ),
    }
    return document(r, lines, "Read the final order from the exchange.", direct, figures)


def balance(r):
    """Statement summaries with variable spacing and count distractors."""
    start = r.randrange(2_000_000, 45_000_000)
    inflow = r.randrange(200_000, 180_000_000)
    outflow = r.randrange(100_000, start + inflow)
    deposits = r.randrange(6, 45)
    withdrawals = r.randrange(30, 130)
    closing = start + inflow - outflow
    product = r.choice(["Savings", "Current"])
    code = str(r.randint(10000000000, 999999999999))
    gap = r.choice(["\n", "   ", " | "])
    lines = [
        f"{r.choice(TOWNS)} Branch   ID {r.randint(1000, 9999)}   Product {product.upper()} ACCOUNT",
        f"Account no {code}  Period 01/04/2026 to 31/05/2026",
        "Account summary",
        "Opening Balance   Dr count   Cr count   Debit   Credit   Closing Balance",
        gap.join(
            [
                indian(start),
                str(withdrawals),
                str(deposits),
                indian(outflow),
                indian(inflow),
                indian(closing),
            ]
        ),
    ]
    direct = {
        "account_id": (leaf("Account number.", "string"), code),
        "product_type": (leaf("Product.", "string", ["Savings", "Current"]), product),
        "opening": (leaf("Opening balance."), money(start)),
        "closing": (leaf("Closing balance."), money(closing)),
        "credits": (leaf("Total credits."), money(inflow)),
        "debits": (leaf("Total withdrawals."), money(outflow)),
        "credit_count": (leaf("Number of deposits.", "integer"), deposits),
        "debit_count": (leaf("Number of withdrawals.", "integer"), withdrawals),
    }
    computed = {
        "net_change": (
            leaf("Closing balance less opening balance, signed."),
            money(closing - start),
        ),
        "total_count": (leaf("Total number of transactions.", "integer"), withdrawals + deposits),
        "movement": (leaf("Total incoming plus outgoing funds."), money(inflow + outflow)),
    }
    return document(r, lines, "Extract the statement summary.", sample(r, direct, 5), computed)


def generate(steps=80, seed=987611):
    rng = random.Random(seed)
    for step in range(steps):
        # One short calculation and one full document for each numerical family.
        batches = [
            ["revision", "call" if step % 2 else "order"],
            ["salary", "payroll" if step % 3 else "balance"],
            ["invoice", "invoice"],
            ["meeting", "statement" if step % 3 else "balance"],
        ]
        rng.shuffle(batches)
        for batch in batches:
            for family in batch:
                key = rng.getrandbits(64)
                r = random.Random(key)
                if family == "invoice":
                    chat = invoice(r, r.choice([3, 4, 5, 5, 6, 7, 8, 10, 12, 14]))
                elif family == "statement":
                    chat = statement(r, r.choice([16, 20, 28, 32, 42]))
                elif family == "order":
                    chat = order(r, r.choice([3, 4, 5, 6]))
                elif family == "payroll":
                    chat = payslip(key, r.choice(["columns", "ytd"]))["messages"]
                elif family == "call":
                    chat = purchase(r, key, r.choice([3, 4]), r.randrange(2), call=True)
                else:
                    chat = {
                        "meeting": meeting,
                        "salary": salary,
                        "revision": revision,
                        "balance": balance,
                    }[family](r)
                # Retain visible line breaks on nested answers but eliminate indentation.
                result = json.loads(chat[-1]["content"])
                chat[-1]["content"] = json.dumps(
                    result, ensure_ascii=False, indent=0, separators=(",", ":")
                )
                yield {"family": family, "case_seed": key, "messages": chat}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--seed", type=int, default=987611)
    args = p.parse_args()
    rows = list(generate(args.steps, args.seed))
    print(Counter(row["family"] for row in rows))
    with args.dest.open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


if __name__ == "__main__":
    main()
