"""Independent synthetic wage and tax records. Monetary facts are integer paise.

All earnings, tax and deduction amounts are invented. No statutory formula is assumed.
The only external training input is a verified non-payroll subset of the scale9 corpus.
"""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from .curriculum import leaf
from .documents import document, indian, sample
from .synthetic import amount, money

SOURCE = "19407696c529f2037823d2245d5047bd680ef02028289b36650323f7e6f22603"
REPLAY = Path("data/e3-real.jsonl")
CITIES = (
    "Rajkot",
    "Madurai",
    "Raipur",
    "Guwahati",
    "Chennai",
    "Nagpur",
    "Gurugram",
    "Vapi",
    "Kochi",
    "Kanpur",
    "Vadodara",
    "Bhubaneswar",
    "Coimbatore",
    "Hubballi",
    "Faridabad",
)
FIRMS = (
    "Lotus Precision",
    "Kaveri Spares",
    "Ruby Logistics",
    "Seven Pines",
    "Tulip Print",
    "West Ridge",
    "Aruna Design",
    "Saffron Fabrication",
    "Sirohi Pumps",
    "Prism Traders",
)
FIRST = [
    "Ishaan",
    "Dev",
    "Nandini",
    "Shweta",
    "Kamal",
    "Pravin",
    "Diya",
    "Vinod",
    "Mahir",
    "Charu",
    "Madhav",
    "Revati",
    "Asif",
]
LAST = [
    "Rao",
    "Patel",
    "Sinha",
    "Menon",
    "Singh",
    "Ghosh",
    "Das",
    "Shaikh",
    "Joshi",
    "Roy",
    "Kapur",
    "Venkat",
    "Shah",
]
GOODS = (
    "Jute webbing",
    "Drive pulley",
    "Storage trays",
    "Electrical conduit",
    "Angle grinder",
    "Marking chalk",
    "Cotton lining",
    "Bonding agent",
    "Carton liner",
    "Precision dial",
    "Panel cover",
    "Forklift service",
    "Inbound transport",
    "Control relay",
    "Heat sink",
    "Carbon brush",
    "Taper sleeve",
    "Industrial hose",
    "Screen unit",
    "Maintenance charge",
    "Base plate",
    "Brass strainer",
    "Moulded insert",
    "Welding rod",
    "Tension gauge",
)
SALARY_LAYOUTS = ("accumulator", "contract", "revision", "strip", "matrix")
BILL_LAYOUTS = ("dispatch", "counter", "wrapped", "split_tax")
DATE_STYLE = ("%d %b %Y", "%d-%m-%Y", "%d/%m/%Y", "%Y-%m-%d")


def printer(r):
    """Change grouping and precision without introducing ambiguous numeric OCR substitutions."""
    fmt = r.choice([indian, indian, amount, lambda v: f"{v / 100:.2f}"])
    shorten = r.random() < 0.4
    return lambda v: fmt(v).removesuffix(".00") if shorten else fmt(v)


def cash(text, n):
    return leaf(text), None if n is None else money(n)


def words(text, value):
    return leaf(text, "string"), value


def count(text, n):
    return leaf(text, "integer"), n


def subset(r, fields, must, n):
    chosen = {k: fields[k] for k in must}
    others = {k: v for k, v in fields.items() if k not in chosen}
    chosen.update(sample(r, others, min(len(others), n - len(chosen))))
    return chosen


@dataclass(frozen=True)
class PayLine:
    key: str
    label: str
    debit: bool
    current: int
    ytd: int
    before: int


def pay_lines(r, elapsed, sparse):
    """Construct one approved month, year-to-date through it, and a separate draft."""
    tick = r.choice([100, 100, 100, 50, 1])

    def draw(low, high):
        return r.randint(low * 100 // tick, high * 100 // tick) * tick

    rows = []

    def add(key, titles, debit, value, optional=False):
        if optional and r.random() < (0.55 if sparse else 0.1):
            return
        title = r.choice(titles)
        if optional and r.random() < 0.26:
            value = 0
        prev = max(0, value - draw(100, 850)) if key in {"base", "hra", "special"} else value
        ytd = value + (prev + draw(0, 200)) * elapsed
        rows.append(PayLine(key, title, debit, value, ytd, prev))

    add("base", ["Basic Pay", "BASIC", "Pay Band Basic"], False, draw(22000, 98000))
    add("hra", ["H.R.A.", "Rent Allowance", "HRA"], False, draw(2500, 19500))
    add("da", ["Dearness Allw", "DA"], False, draw(1000, 7000), True)
    add("special", ["Special Allow.", "Flexi Allowance"], False, draw(500, 7000), True)
    add("travel", ["Conveyance", "Travel Allw"], False, draw(300, 2500), True)
    add("bonus", ["Incentive", "Performance Bonus"], False, draw(200, 8000), True)
    add("arrears", ["Prior pay arrears", "ARR SAL", "Salary arrears"], False, draw(100, 4000), True)
    add("ot", ["Extra hours OT", "O.T. Pay", "Overtime pay"], False, draw(100, 2600), True)
    add("pf", ["PF Employee", "EPF EE", "Provident Fund (staff)"], True, draw(1300, 5300))
    add("pt", ["Prof Tax", "P.Tax", "Profession Tax"], True, r.choice([0, 15000, 20000, 25000]))
    add(
        "tds", ["TDS Salary", "Tax deducted at source", "IT Deduction"], True, draw(250, 8600), True
    )
    add("esi", ["ESIC EE", "Group Mediclaim", "Health cover"], True, draw(100, 1250), True)
    add("loan", ["Staff loan EMI", "Advance recovery"], True, draw(900, 4500), True)
    add("canteen", ["Meal recovery", "Canteen"], True, draw(100, 1000), True)
    r.shuffle(rows)
    return rows


def pay_table(r, layout, rows, fmt):
    """OCR alternatives use column drift, component codes or replaced draft details."""
    gap = r.choice(["   ", " | ", "\t", "  "])
    lines = []
    if layout == "matrix":
        for dr, title in [(False, "ADDITIONS"), (True, "RECOVERIES")]:
            group = [x for x in rows if x.debit == dr]
            for start in range(0, len(group), 4):
                block = group[start : start + 4]
                lines += [title + " / INR", gap.join(x.label for x in block)]
                lines += [
                    key + gap + gap.join(fmt(getattr(x, col)) for x in block)
                    for key, col in [("FY CUM", "ytd"), ("PERIOD", "current")]
                ]
    elif layout == "strip":
        for i, x in enumerate(rows):
            sign = "DEDUCT" if x.debit else "EARN"
            lines.append(f"{sign} {100 + i} {x.label} / INR {fmt(x.current)}")
            if i % 3 == 0:
                lines.append(f"    Accumulated Apr to date {fmt(x.ytd)}")
    elif layout == "revision":
        lines.append("REPLACEMENT SLIP. Disregard the draft amounts in the first column.")
        lines.append(gap.join(["Draft", "Code", "Head", "Approved for payment", "FY incl revised"]))
        for x in rows:
            lines.append(
                gap.join(
                    [fmt(x.before), "DR" if x.debit else "CR", x.label, fmt(x.current), fmt(x.ytd)]
                )
            )
    elif layout == "contract":
        lines += [
            "Pay details. Earned amount reflects attendance.",
            gap.join(["Head", "Plan", "Earned / withheld", "Financial year to date"]),
        ]
        for dr, title in [(False, "Credits"), (True, "Debits")]:
            lines.append(title)
            for x in rows:
                if x.debit == dr:
                    plan = "-" if dr else fmt(x.current + r.randint(20, 600) * 100)
                    lines.append(gap.join([x.label, plan, fmt(x.current), fmt(x.ytd)]))
    elif layout == "accumulator":
        lines.append(gap.join(["FY through this month", "Entry", "Narration", "Month INR"]))
        for x in rows:
            lines.append(gap.join([fmt(x.ytd), "D" if x.debit else "E", x.label, fmt(x.current)]))
        lines.append("E Earnings / D Employee deductions")
    else:
        raise ValueError(layout)
    return lines


def salary(r, layout):
    fmt = printer(r)
    period = date(r.choice([2024, 2025, 2026]), r.randint(1, 12), 1)
    scheduled = r.choice([22, 24, 25, 26, 28])
    lop = r.choice([0, 0, 1, 2, 3, 4, 5])
    city = r.choice(CITIES)
    employee = r.choice(FIRST) + " " + r.choice(LAST)
    code = f"{r.choice(['ST', 'WK', 'EMP', 'HR'])}/{r.randrange(1000, 99999)}"
    bank = (
        r.choice(["Union Bank", "Indian Bank", "Axis Bank", "Canara Bank"])
        if r.random() < 0.55
        else None
    )
    dept = (
        r.choice(["Finishing", "Stores", "Accounts", "Sales", "Dispatch"])
        if r.random() < 0.7
        else None
    )
    branch = city if r.random() < 0.88 else None
    sparse = r.random() < 0.28
    rows = pay_lines(r, (period.month - 4) % 12, sparse)
    earnings = [x for x in rows if not x.debit]
    debits = [x for x in rows if x.debit]
    vals = Counter({x.key: x.current for x in rows})
    prev = sum(x.before for x in earnings)
    gross = sum(x.current for x in earnings)
    held = sum(x.current for x in debits)
    earned_ytd = sum(x.ytd for x in earnings)
    withheld_ytd = sum(x.ytd for x in debits)
    unrounded = gross - held
    adjust = (unrounded + 50) // 100 * 100 - unrounded if r.random() < 0.5 else 0
    net = unrounded + adjust
    args = [
        f"Payroll No. {code}    {r.choice(['Staff name', 'Name of employee'])}  {employee}",
        f"Pay cycle {period.strftime(r.choice(['%B %Y', '%b-%Y', '%Y/%m']))}",
        f"Roster {scheduled} days  Loss of pay {lop} day(s)   Earned leave balance {r.randint(0, 19)}",
    ]
    if branch:
        args.append(f"Work location - {branch}")
    if dept:
        args.append(f"Unit / Section {dept}")
    if bank:
        args.append(f"Remittance via {bank}    A/c xxxx{r.randint(1000, 9999)}")
    r.shuffle(args)
    body = pay_table(r, layout, rows, fmt)
    identity = (
        f"{r.choice(FIRMS)} Pvt Ltd    {r.choice(['WAGE RECORD', 'Salary Advice', 'Pay slip'])}"
    )
    memo = []
    if layout == "revision":
        memo.append(f"VOID pay run: former gross Rs {fmt(prev)}. Use the approved column.")
    if r.random() < 0.6:
        memo.append(f"Year to date totals / Earn {fmt(earned_ytd)} / Deduct {fmt(withheld_ytd)}")
    gross_line = f"Month gross {fmt(gross)}   Employee deductions {fmt(held)}"
    if r.random() < 0.64:
        memo.append(gross_line)
    if adjust:
        memo.append(f"Round off to net wage {fmt(adjust)}")
    net_line = f"Salary payable Rs {fmt(net)}"
    if r.random() < 0.63:
        memo.append(net_line)
    if r.random() < 0.36:
        memo += ["Bank advice (same run, copy)", f"{code} / {employee}", gross_line, net_line]
    if r.random() < 0.85:
        memo.append(f"Company benefit only: employer PF {fmt(r.randrange(1100, 5000) * 100)}")
    lines = [identity, *args, *body, *memo, "Computer generated. No signature required."]
    direct = {
        "person": words("Full employee name as it appears.", employee),
        "pay_ref": words("Payroll number with its prefix.", code),
        "pay_month": words("Month covered in YYYY-MM form.", period.strftime("%Y-%m")),
        "city": words("City where the employee works, if shown.", branch),
        "team": words("Section or unit printed on this slip, if specified.", dept),
        "bank_name": words("Bank used to remit wages, if named.", bank),
        "base_amount": cash("Basic wages earned for the month after any revision.", vals["base"]),
        "employee_pf": cash("Current employee provident fund deduction only.", vals["pf"]),
        "loss_days": count("Days of loss of pay.", lop),
        "payroll_rounding": cash(
            "Signed rounding adjustment to net pay. Zero when absent.", adjust
        ),
    }
    top = min(debits, key=lambda x: (-x.current, x.label))
    calc = {
        "period_earnings": cash("Add this month's earned components before deductions.", gross),
        "withheld": cash(
            "Total of employee deductions for the month, excluding employer PF.", held
        ),
        "amount_paid": cash("Net pay for this period including any round off.", net),
        "pay_days": count("Roster days less loss-of-pay days.", scheduled - lop),
        "tax_outgo": cash(
            "Sum monthly professional tax and income tax (TDS). Unlisted amounts are zero.",
            vals["pt"] + vals["tds"],
        ),
        "extras": cash(
            "Overtime plus arrears for this pay cycle. Count absent heads as zero.",
            vals["ot"] + vals["arrears"],
        ),
        "allowance_pool": cash(
            "Combine rent, dearness, special or flexi and travel or conveyance allowances this month. Omitted items count as zero.",
            sum(vals[k] for k in ("hra", "da", "special", "travel")),
        ),
        "non_basic": cash("Monthly gross earnings excluding basic pay.", gross - vals["base"]),
        "leading_deduction": words(
            "Exact printed heading of largest monthly employee recovery, first alphabetically for a tie.",
            top.label,
        ),
        "debit_heads": count(
            "How many monthly deduction heads have a positive amount? Count each head once.",
            sum(x.current > 0 for x in debits),
        ),
        "credit_heads": count(
            "Number of earning components with nonzero earned amount this month.",
            sum(x.current > 0 for x in earnings),
        ),
        "gross_less_tax": cash(
            "Period earnings minus TDS and professional tax only. Missing taxes count as zero.",
            gross - vals["tds"] - vals["pt"],
        ),
    }
    if layout != "strip":
        calc["fy_earnings"] = cash(
            "Cumulative earnings for this financial year through this period.", earned_ytd
        )
        calc["fy_recoveries"] = cash(
            "Cumulative employee deductions for the financial year.", withheld_ytd
        )
    must = [r.choice(["period_earnings", "withheld", "amount_paid"])]
    if layout == "revision":
        calc["revision_gain"] = cash(
            "Approved gross less the superseded draft gross this month.", gross - prev
        )
        must.append("revision_gain")
    elif layout != "strip" and r.random() < 0.5:
        must.append(r.choice(["fy_earnings", "fy_recoveries"]))
    return document(
        r,
        lines,
        r.choice(
            [
                "Report the approved pay and compute the requested figures.",
                "Read this salary record for the pay cycle shown.",
                "Extract the employee details and reconcile the payroll amounts.",
            ]
        ),
        subset(r, direct, [r.choice(["team", "bank_name", "city"])], r.randint(4, 6)),
        subset(r, calc, must, r.randint(6, 10)),
    )


@dataclass(frozen=True)
class BillLine:
    item: str
    qty: int
    price: int
    discount: int
    rate: int
    split: bool

    @property
    def base(self):
        return self.qty * self.price - self.discount

    @property
    def tax(self):
        # Each separately printed tax component rounds half up to one paise.
        if self.split:
            return 2 * ((self.base * self.rate + 100) // 200)
        return (self.base * self.rate + 50) // 100


def bill_lines(r, n, split):
    off_count = r.choice([0, 1, 1, 2, 2, min(n, 4), n])
    discounted = set(r.sample(range(n), off_count))
    rates = r.choices([0, 5, 12, 18, 28], weights=[1, 5, 3, 6, 3], k=n)
    if n >= 5 and r.random() < 0.6:
        rates[:3] = [5, 18, 18]
        r.shuffle(rates)
    rows = []
    for i, name in enumerate(r.sample(GOODS, n)):
        qty = r.choice([1, 2, 4, 5, 10, 12, 20, 25, 50, 100, r.randint(3, 175)])
        gross = r.choice(
            [r.randint(20000, 500000), r.randint(910000, 1090000), r.randint(1100000, 6000000)]
        )
        price = gross // qty
        if r.randrange(3) == 0:
            price = max(100, price // 100 * 100)
        pct = r.choice([10, 20, 25, 50, 75, 100, 125, 150]) if i in discounted else 0
        discount = (qty * price * pct + 500) // 1000
        rows.append(BillLine(name, qty, price, discount, rates[i], split))
    return rows


def bill_table(r, rows, fmt, layout, show_discount):
    split = rows[0].split
    tax_name = "CGST + SGST" if split else "IGST"
    gap = r.choice(["   ", " | ", "\t", "  "])
    header = ["S.No.", "Product / service", "HSN", "Qty", "Rate INR"]
    if show_discount:
        header.append("Rebate INR")
    header.extend(["Taxable", "GST %", tax_name])
    title = gap.join(header)
    table = [title] if layout != "counter" else ["Item details / net of rebates"]
    for i, x in enumerate(rows, 1):
        hsn = r.randrange(1000, 9999)
        taxes = (fmt(x.tax // 2) + " + " + fmt(x.tax // 2)) if split else fmt(x.tax)
        cells = [str(i), x.item, str(hsn), str(x.qty), fmt(x.price)]
        if show_discount:
            cells.append(fmt(x.discount))
        cells += [fmt(x.base), f"{x.rate}%", taxes]
        if layout == "dispatch":
            table.append(gap.join(cells))
        elif layout == "counter":
            table += [f"{i}) {x.item} ({hsn})    {x.qty} x {fmt(x.price)}"]
            if show_discount:
                table += [f"  Price reduction {fmt(x.discount)}"]
            table += [f"  Net base {fmt(x.base)}    {tax_name} @ combined {x.rate}%  {taxes}"]
        elif layout == "wrapped":
            a = r.choice([2, 3, 5])
            table += [gap.join(cells[:a]), gap.join(cells[a:])]
        elif layout == "split_tax":
            table += [gap.join(cells[:-2]), f"     GST slab {x.rate}%   {tax_name} {taxes}"]
        else:
            raise ValueError(layout)
        if i == 6 and len(rows) >= 9 and layout != "counter":
            total = fmt(sum(x.base for x in rows[:i]))
            table += [
                f"Net carried to next page {total}",
                "Continuation page 2",
                title,
                f"Brought forward {total}",
            ]
    return table


def invoice(r, layout, n):
    fmt = printer(r)
    split = layout == "split_tax" or r.random() < 0.45
    rows = bill_lines(r, n, split)
    show_discount = r.random() < 0.58
    table = bill_table(r, rows, fmt, layout, show_discount)
    number = f"TX-{r.randint(10, 99)}/{r.randint(10000, 99999)}"
    buyer, seller = r.sample(FIRMS, 2)
    town = r.choice(CITIES)
    order = f"SO{r.randint(1000, 99999)}" if r.random() < 0.55 else None
    issued = date(2025, 1, 1) + timedelta(days=r.randrange(680))
    due = (
        issued + timedelta(days=r.choice([7, 10, 14, 15, 21, 28, 30, 45, 60]))
        if r.random() < 0.92
        else None
    )
    style = r.choice(DATE_STYLE)
    lines = [
        f"{seller}  /  TAX INVOICE {number}   ({r.choice(['Recipient', 'Customer', 'Transport'])} copy)",
        f"Invoice Dt {issued.strftime(style)}",
        f"Billed to {buyer}   Ship to {town} depot",
    ]
    if order:
        lines.append("Sales Order No " + order)
    if due:
        lines.append(f"Payment due {due.strftime(style)}")
    if not show_discount:
        lines.append("Rates are before any discount. Taxable figures are after discounts.")
    lines.extend(table)
    base = sum(x.base for x in rows)
    disc = sum(x.discount for x in rows)
    tax = sum(x.tax for x in rows)
    total = base + tax
    adj = (total + 50) // 100 * 100 - total if r.random() < 0.7 else 0
    if r.random() < 0.32:
        lines.extend([f"Goods gross {fmt(base + disc)}", f"Less line rebates {fmt(disc)}"])
    lines.append(f"Net taxable {fmt(base)}")
    if split:
        lines.extend([f"CGST amount {fmt(tax // 2)}", f"SGST amount {fmt(tax // 2)}"])
    else:
        lines.append(f"IGST amount {fmt(tax)}")
    if adj:
        lines.append(f"Round off {fmt(adj)}")
    lines.append(f"Grand total INR {fmt(total + adj)}")
    top = max(x.rate for x in rows)
    if r.random() < 0.6:
        lines.extend(["GST recap - same lines by tax slab", "Slab   Assessable value   Tax amount"])
        for p in sorted({x.rate for x in rows}):
            subset_rows = [x for x in rows if x.rate == p]
            lines.append(
                f"{p}%   {fmt(sum(x.base for x in subset_rows))}   {fmt(sum(x.tax for x in subset_rows))}"
            )
        lines.append(f"Total tax as above {fmt(tax)}")
    if r.random() < 0.32:
        lines.append(f"Remittance slip / {number} / Amount ₹ {fmt(total + adj)}")
    lines.append(f"Authorised by {seller}")
    direct = {
        "bill_ref": words("Complete tax invoice reference.", number),
        "issuer": words("Business issuing the bill.", seller),
        "recipient": words("Customer business name.", buyer),
        "destination": words("Ship-to city alone.", town),
        "order_ref": words("Sales order code, when present.", order),
        "bill_dt": words("Date of issue in YYYY-MM-DD.", issued.isoformat()),
        "payment_due": words(
            "Due date in YYYY-MM-DD if supplied.", due.isoformat() if due else None
        ),
        "tax_base": cash("Combined taxable value of the bill.", base),
        "bill_amount": cash("Final invoice amount payable.", total + adj),
        "round_off": cash("Signed round off amount. Use zero when no adjustment.", adj),
        "regime": (
            leaf("GST components applied.", "string", ["CGST+SGST", "IGST"]),
            "CGST+SGST" if split else "IGST",
        ),
    }
    threshold = r.choice([10000, 10000, 10000, 5000, 15000])
    most = max(rows, key=lambda x: x.base)
    calc = {
        "line_count": count(
            "Count product or service rows, ignoring duplicate recaps and carryovers.", n
        ),
        "credit_interval": count(
            "Days between issue and payment due date, or null if missing.",
            (due - issued).days if due else None,
        ),
        "lines_over": count(
            f"How many individual taxable amounts reach or exceed INR {threshold:,}?",
            sum(x.base >= threshold * 100 for x in rows),
        ),
        "small_rate_lines": count(
            "Number of items at GST of 5 percent or below including zero.",
            sum(x.rate <= 5 for x in rows),
        ),
        "small_rate_sales": cash(
            "Taxable amounts added across 0% and 5% slabs. Zero if no matches.",
            sum(x.base for x in rows if x.rate <= 5),
        ),
        "top_slab_sales": cash(
            "Taxable value across all items charged at the greatest GST rate used here.",
            sum(x.base for x in rows if x.rate == top),
        ),
        "standard_tax": cash(
            "Tax charged on the 18 percent slab only. Combine both halves, zero when absent.",
            sum(x.tax for x in rows if x.rate == 18),
        ),
        "aggregate_tax": cash(
            "Total GST before any rounding adjustment, adding central and state or using integrated tax.",
            tax,
        ),
        "rebates": cash(
            "Discount on all lines together, sum of quantity times original price less net taxable amount. Zero if none.",
            disc,
        ),
        "cheapest_line": cash(
            "Lowest taxable value for a single billed item.", min(x.base for x in rows)
        ),
        "largest_base_item": words(
            "Exact product or service with greatest taxable line amount, first if tied.", most.item
        ),
        "discount_count": count(
            "Count lines with a positive discount.", sum(x.discount > 0 for x in rows)
        ),
    }
    must = r.sample(
        ["lines_over", "small_rate_sales", "top_slab_sales", "standard_tax", "rebates"], 3
    )
    return document(
        r,
        lines,
        r.choice(
            [
                "Read the invoice and reconcile the taxes.",
                "Extract these billing details.",
                "Use the billed lines to work out the requested figures.",
            ]
        ),
        sample(r, direct, r.randint(4, 6)),
        subset(r, calc, must, r.randint(7, 10)),
    )


def retention(path, r):
    source = Path(path).read_bytes()
    if hashlib.sha256(source).hexdigest() != SOURCE:
        raise ValueError("Expected the original synthetic seed-329 mix")
    groups = defaultdict(list)
    for line in source.splitlines():
        row = json.loads(line)
        family = row["family"]
        if family in {"meeting", "statement", "order", "call"}:
            groups[family].append(row)
    for group in groups.values():
        r.shuffle(group)
    return groups


def generate(steps=120, seed=773551, replay=REPLAY):
    """Each five steps have 15 salaries, 13 invoices and 12 original synthetic replay rows."""
    if not 5 <= steps <= 160 or steps % 5:
        raise ValueError("Choose 5 to 160 steps in blocks of five")
    r = random.Random(seed)
    source = retention(replay, r)
    for _ in range(steps // 5):
        families = ["order"] * 4 + ["meeting"] * 3 + ["statement"] * 3 + ["call"] * 2
        r.shuffle(families)
        pays = list(SALARY_LAYOUTS) * 3
        bills = list(BILL_LAYOUTS) * 3 + [r.choice(BILL_LAYOUTS)]
        r.shuffle(pays)
        r.shuffle(bills)
        for step in range(5):
            batch = []
            for family in ["payroll"] * 3 + ["invoice"] * (3 if step < 3 else 2):
                key = r.getrandbits(64)
                rng = random.Random(key)
                if family == "payroll":
                    layout = pays.pop()
                    chat = salary(rng, layout)
                else:
                    layout = bills.pop()
                    chat = invoice(rng, layout, rng.choice([3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16]))
                batch.append(
                    {"family": family, "layout": layout, "case_seed": key, "messages": chat}
                )
            while len(batch) < 8:
                batch.append({**source[families.pop()].pop(), "layout": "replay"})
            # The runner left-pads pairs. Group similar lengths within each optimizer step.
            batch.sort(key=lambda row: len(row["messages"][1]["content"]))
            pairs = [batch[i : i + 2] for i in range(0, 8, 2)]
            r.shuffle(pairs)
            for pair in pairs:
                yield from pair


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=773551)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--replay", type=Path, default=REPLAY)
    args = p.parse_args()
    rows = list(generate(args.steps, args.seed, args.replay))
    if len({x["messages"][1]["content"] for x in rows}) != args.steps * 8:
        raise ValueError("Unexpected number or duplicate prompts")
    with args.output.open("x") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
    print(Counter(row["family"] for row in rows))
    print(Counter(row["layout"] for row in rows))
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
