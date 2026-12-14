"""Synthetic payroll documents. Component amounts are invented, with no tax-law assumptions."""

import random

from .curriculum import NAMES, TOWNS, leaf, package
from .synthetic import amount, money

EARN = (
    "Basic salary",
    "Housing allowance",
    "Travel allowance",
    "Performance incentive",
    "Overtime",
    "Arrears",
)
DEDUCT = (
    "Employee PF",
    "Income tax withheld",
    "Professional tax",
    "Insurance premium",
    "Loan recovery",
)


def payslip(seed, layout):
    rng = random.Random(seed)
    name = " ".join(rng.sample(NAMES, 2))
    code = f"EMP-{rng.randrange(10000, 99999)}"
    city = rng.choice(TOWNS)
    month = f"2026-{rng.randrange(1, 13):02}"
    days = rng.choice([28, 30, 31])
    if month.endswith("-02"):
        days = 28
    absent = rng.randrange(0, 5)
    days_paid = days - absent
    units = rng.choice([25, 100, 100, 100, 1])

    def draw(lo, hi):
        return rng.randrange(lo * 100 // units, hi * 100 // units) * units

    earnings = [
        draw(24000, 85000),
        draw(5000, 20000),
        draw(500, 3500),
        draw(0, 6000),
        rng.choice([0, draw(300, 2500)]),
        rng.choice([0, draw(100, 3000)]),
    ]
    deductions = [
        draw(1200, 4400),
        draw(0, 9500),
        rng.choice([0, 20000]),
        draw(200, 1200),
        rng.choice([0, draw(1500, 6000)]),
    ]
    gross = sum(earnings)
    held = sum(deductions)
    net = gross - held
    previous = [draw(100, 5000) for _ in range(11)]
    current = list(zip(EARN + DEDUCT, earnings + deductions, strict=True))
    header = f"Salary slip {month} | INR | {city}\nEmployee {name}   Personnel code {code}\nScheduled {days} days  Unpaid leave {absent} days"
    if layout == "columns":
        lines = [header, "EARNINGS    THIS MONTH    |   DEDUCTIONS    THIS MONTH"]
        for i, key in enumerate(EARN):
            suffix = f"  |  {DEDUCT[i]}  {amount(deductions[i])}" if i < len(DEDUCT) else ""
            lines.append(f"{key}   {amount(earnings[i])}{suffix}")
    elif layout == "ytd":
        lines = [header, "Component   Current   Year to date (including this month)"]
        for i, (key, value) in enumerate(current):
            if i in (0, len(EARN)):
                lines.append("EARNINGS" if i == 0 else "DEDUCTIONS")
            lines.append(f"{key} {amount(value)}  {amount(value + previous[i])}")
    elif layout == "comparison":
        lines = [
            f"PAY ADVICE / period {month} / employee ID {code} / location {city}",
            f"Payee {name} | days scheduled {days} | leave without pay {absent} days",
            "Category | Description | Prior period INR | Current period INR",
        ]
        indices = list(range(len(current)))
        rng.shuffle(indices)
        for i in indices:
            key, value = current[i]
            lines.append(
                f"{'Earn' if i < len(EARN) else 'Deduct'} | {key} | {amount(previous[i])} | {amount(value)}"
            )
    elif layout == "vertical":
        lines = [
            f"{city} office\n{month} payroll (INR)\n{code} / {name}",
            f"Unpaid days {absent}\nDays scheduled {days}",
            "DEDUCTIONS",
        ]
        for labels, values in [(DEDUCT, deductions), (EARN, earnings)]:
            if labels == EARN:
                lines.append("EARNINGS")
            for key, value in zip(labels, values, strict=True):
                lines.extend((key, amount(value)))
    else:
        raise ValueError(layout)
    if rng.random() < 0.6:
        lines.append(f"Gross earnings {amount(gross)}   Total deductions {amount(held)}")
    if rng.random() < 0.6:
        lines.append(f"Net pay INR {amount(net)}")
    lines.append(f"Employer PF (company contribution only) {amount(draw(1200, 4800))}")
    direct = {
        "staff_code": (leaf("Employee code including prefix.", "string"), code),
        "period": (leaf("Salary period in YYYY-MM.", "string"), month),
        "name": (leaf("Employee full name.", "string"), name),
        "branch": (leaf("Location of employment.", "string"), city),
        "bank": (leaf("Bank name if printed.", "string"), None),
    }
    figures = {
        "gross": (leaf("Total of current earnings before deductions."), money(gross)),
        "deductions": (leaf("Sum of this month's employee deductions only."), money(held)),
        "net_salary": (
            leaf("Current take-home salary excluding employer contributions."),
            money(net),
        ),
        "tax_withheld": (
            leaf("Total of income tax withheld and professional tax for the period."),
            money(sum(deductions[1:3])),
        ),
        "paid_days": (leaf("Scheduled days less days of unpaid leave.", "integer"), days_paid),
        "extra_pay": (leaf("Overtime plus arrears paid this month."), money(sum(earnings[-2:]))),
        "largest_deduction": (
            leaf(
                "Label of the biggest current employee deduction. First in alphabetical order if tied.",
                "string",
            ),
            min(k for k, v in zip(DEDUCT, deductions, strict=True) if v == max(deductions)),
        ),
        "deduction_count": (
            leaf("Count of strictly positive employee deductions this month.", "integer"),
            sum(v > 0 for v in deductions),
        ),
    }
    if layout in ("comparison", "vertical"):
        aliases = [
            "payBeforeDeductions",
            "employeeWithholding",
            "takeHome",
            "combinedTaxes",
            "attendance",
            "backPayAndOT",
            "topDebit",
            "positiveDebits",
        ]
        figures = dict(zip(aliases, figures.values(), strict=True))
    chat = package(
        "\n".join(lines),
        "Extract this month's pay details and calculate the requested figures.",
        direct,
        figures,
        rng.getrandbits(64),
    )
    return {"family": "payslip", "layout": layout, "messages": chat, "case_seed": seed}


def probe():
    for i in range(48):
        yield payslip(910300 + i, ("comparison", "vertical")[i % 2])
