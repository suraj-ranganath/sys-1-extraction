"""Independent statement simulator. Generate both facts and labels without external data.

Use statement(seed, n=80, layout="ocr")["messages"] for one training chat.
Use curriculum(steps, seed) to stream bank-only rows, or mixed(...) to add replay.
"""

import argparse
import calendar
import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

from sys1.curriculum import camel, format_chat, leaf
from sys1.documents import indian
from sys1.synthetic import amount, money, obj

REPLAY_SHA = "19407696c529f2037823d2245d5047bd680ef02028289b36650323f7e6f22603"
BANKS = [
    ("Vistara Coast Bank", "VCBK"),
    ("Cedar Union Bank", "CUBK"),
    ("Canara Bank", "CNRB"),
    ("Axis Bank", "UTIB"),
    ("ICICI Bank", "ICIC"),
    ("State Bank of India", "SBIN"),
    ("HDFC Bank", "HDFC"),
    ("Kotak Mahindra Bank", "KKBK"),
    ("Eastern Traders Bank", "ETRB"),
]
FIRST = [
    "Lalit",
    "Aradhya",
    "Savita",
    "Aman",
    "Anirudh",
    "Kala",
    "Tara",
    "Amar",
    "Sanjay",
    "Aarti",
    "Rafi",
    "Navya",
    "Sumit",
    "Pranav",
    "Kamala",
    "Abha",
    "Lalita",
    "Gautam",
    "Advik",
    "Poonam",
    "Shobha",
]
LAST = [
    "Bhat",
    "Shetty",
    "Naik",
    "Thomas",
    "Joshi",
    "Ghosh",
    "Malhotra",
    "Sen",
    "Gurjar",
    "Krishnan",
    "Sathe",
    "Khan",
    "Chawla",
    "Verma",
    "Shah",
    "Pal",
    "Seth",
    "Lal",
    "Roy",
    "Reddy",
]
CITIES = [
    "Udupi",
    "Vasai",
    "Vapi",
    "Mangaluru",
    "Kochi",
    "Sagar",
    "Aligarh",
    "Bhopal",
    "Kota",
    "Nagpur",
    "Bidar",
    "Jodhpur",
    "Gaya",
    "Vellore",
    "Siliguri",
    "Hubballi",
]
AREAS = [
    "West Gate",
    "Model Town",
    "Bus Depot",
    "High Street",
    "Cross Road",
    "Lake View",
    "Sector 12",
    "Main Market",
    "Park Street",
]
FIRMS = [
    "Orchid",
    "Pepper",
    "Rainfall",
    "Timber",
    "Jade",
    "Sunrise",
    "Pride",
    "Saffron",
    "Dawn",
    "Coral",
    "Sapphire",
    "Lion",
    "Horizon",
]
SHOPS = [
    "Supermart",
    "Tea Stall",
    "Stores",
    "Kirana",
    "Stationers",
    "Diagnostics",
    "Travels",
    "Footwear",
    "Mobile Sales",
    "Pharma",
    "Books",
    "Home Decor",
    "Cabs",
    "Fuel",
]
CHANNELS = ("UPI", "IMPS", "ATM", "ACH", "CHEQUE", "NEFT", "SMS", "INT")
TRAIN = ("tag", "columns", "ocr")
TEST = ("passbook", "advice")


@dataclass(frozen=True)
class Entry:
    when: date
    kind: str
    narration: str
    ref: str
    change: int  # Signed paise, positive means credit.
    after: int


@dataclass(frozen=True)
class Statement:
    seed: int
    bank: str
    branch: str
    ifsc: str
    micr: str
    holder: str
    joint: str | None
    customer: str
    number: str
    product: str
    nominee: str
    start: date
    end: date
    opening: int
    rows: tuple[Entry, ...]


def company(r):
    return f"{r.choice(FIRMS)} {r.choice(['Textiles', 'Engineering', 'Logistics', 'Metals', 'Media', 'Foods'])} Ltd".upper()


def identity(r, channel, ref, dt):
    person = r.choice(FIRST)
    shop = f"{r.choice(FIRMS)} {r.choice(SHOPS)}"
    if channel == "UPI":
        party = r.choice([person, shop, shop, r.choice(LAST) + " " + r.choice(SHOPS)])
        handle = party.lower().replace(" ", "") + str(r.randrange(10, 99))
        return f"UPI/{ref}/{party.upper()}/{handle}@{r.choice(['okaxis', 'ybl', 'apl', 'oksbi', 'paytm', 'ibl'])}"
    if channel == "IMPS":
        return f"IMPS/{r.choice(['P2A', 'P2P'])}/{ref}/{person.upper()}"
    if channel == "ATM":
        return f"ATM WDL/{r.randrange(1000, 9999)}/{r.choice(AREAS).upper()}"
    if channel == "CHEQUE":
        return f"CHQ PAID-{ref}-{r.choice(LAST).upper()}"
    if channel == "NEFT":
        return f"NEFT CR-{r.choice(BANKS)[1]}0{r.randrange(1000, 9999)}-{company(r)}"
    if channel == "ACH":
        return f"ACH D-{r.choice(FIRMS).upper()} {r.choice(['LEASE', 'LOAN EMI', 'MF SIP', 'INSURANCE'])}-{r.randrange(10**6, 10**7)}"
    if channel == "INT":
        return f"INT.PD:{dt - timedelta(days=89):%d-%m-%Y} TO {dt:%d-%m-%Y}"
    if channel == "SALARY":
        return "SALARY CREDIT " + company(r)
    if channel == "SMS":
        return r.choice(["SMS ALERT CHARGES", "SMS ALERT FEE"])
    raise ValueError(channel)


def simulate(seed, n, easy=False):
    if n < 4:
        raise ValueError("Need at least four entries")
    r = random.Random(seed)
    bank, code = r.choice(BANKS)
    branch = r.choice(CITIES) + " " + r.choice(AREAS)
    start = date(r.randint(2022, 2026), r.randint(1, 12), 1)
    nmonths = r.choice([1, 1, 2, 3])
    y, m = divmod(start.year * 12 + start.month - 1 + nmonths - 1, 12)
    end = date(y, m + 1, calendar.monthrange(y, m + 1)[1])
    dates = sorted(start + timedelta(days=r.randint(0, (end - start).days)) for _ in range(n))
    kinds = r.choices(CHANNELS, weights=(46, 11, 9, 9, 8, 8, 8, 1), k=n)
    kinds[:3] = [r.choice(["SALARY", "SALARY", "NEFT"]), r.choice(["CHEQUE", "ACH"]), "UPI"]
    r.shuffle(kinds)
    limits = {
        "UPI": (35, 11900),
        "IMPS": (800, 38000),
        "NEFT": (18000, 175000),
        "SALARY": (45000, 180000),
        "ATM": (500, 16999),
        "CHEQUE": (7200, 122000),
        "ACH": (2500, 26500),
        "INT": (100, 3900),
        "SMS": (15, 60),
    }
    used = set()
    refs = set()
    draft = []
    running = 0
    boundary = r.choice([500000, 1000000, 499999, 999999]) if r.random() < 0.32 else None
    for day, channel in zip(dates, kinds, strict=True):
        credit = channel in ("SALARY", "NEFT", "INT") or (
            channel in ("IMPS", "UPI") and r.random() < (0.40 if easy else 0.25)
        )
        low, high = limits[channel]
        while True:
            if easy:
                mag = r.randrange(low, high) * 100
            else:
                mag = r.randrange(low * 100, high * 100)
            if channel == "UPI" and r.random() < 0.50:
                mag = r.randrange(25, 1400) * 100 + (0 if easy else r.randrange(100))
            if boundary and channel in ("ACH", "ATM", "IMPS", "UPI"):
                mag, boundary = boundary, None
            if mag not in used or channel == "SMS":
                break
        used.add(mag)
        width = {"CHEQUE": 6, "ATM": 6, "IMPS": 12, "UPI": 12, "NEFT": 10}.get(channel)
        ref = ""
        if width:
            while not ref or ref in refs:
                ref = ("N" if channel == "NEFT" else "") + str(r.randrange(10**width)).zfill(width)
            refs.add(ref)
        signed = mag if credit else -mag
        running += signed
        draft.append((day, channel, identity(r, channel, ref, day), ref, signed, running))
    opening = r.randrange(8500, 580000) * 100 + (0 if easy else r.randrange(100))
    opening = max(opening, -min(x[-1] for x in draft) + r.randrange(15000, 5000000))
    rows = tuple(Entry(*x[:-1], x[-1] + opening) for x in draft)
    number = str(r.randrange(10**13, 10**14))
    if r.random() < 0.45:
        number = r.choice(["X", "*"]) * 10 + number[-4:]
    holder = r.choice(FIRST) + " " + r.choice(LAST)
    joint = r.choice(FIRST) + " " + r.choice(LAST) if r.random() < 0.4 else None
    return Statement(
        seed,
        bank,
        branch,
        code + "0" + str(r.randrange(100000, 1000000)),
        str(r.randrange(10**8, 10**9)),
        holder,
        joint,
        str(r.randrange(10**8, 10**9)),
        number,
        r.choice(["Savings", "Current"]),
        r.choice(["Registered", "Not Registered"]),
        start,
        end,
        opening,
        rows,
    )


def totals(doc):
    debits = [-t.change for t in doc.rows if t.change < 0]
    credits = [t.change for t in doc.rows if t.change > 0]
    closing = doc.rows[-1].after
    assert doc.opening - sum(debits) + sum(credits) == closing
    return (doc.opening, len(debits), len(credits), sum(debits), sum(credits), closing)


def render(doc, layout):
    """Preserve all transaction rows and their exact reference and currency digits."""
    if layout not in TRAIN + TEST:
        raise ValueError(layout)
    r = random.Random(f"layout:{layout}:{doc.seed}")
    datefmt = r.choice(["%d %b %Y", "%d/%m/%Y", "%d/%m/%Y", "%d-%m-%Y"])
    if layout == "passbook":
        datefmt = "%d-%b-%y"
    if layout == "advice":
        datefmt = "%d.%m.%Y"
    show = indian if layout == "ocr" or r.random() < 0.72 else amount
    opening, dr, cr, withdrawals, deposits, closing = totals(doc)
    joint = doc.joint or r.choice(["", "NIL", "None"])
    header = [
        doc.bank,
        f"Branch : {doc.branch}",
        doc.holder,
        "Customer ID : " + doc.customer,
        "Joint holders : " + joint,
        "Account No. : " + doc.number,
        f"{r.randrange(10, 900)}, {r.choice(AREAS)}",
        f"Opened on : {(doc.start - timedelta(days=r.randint(500, 3500))).strftime(datefmt)}",
        f"{r.choice(CITIES)} {r.randrange(100000, 999999)}",
        "A/C Status : Active",
        f"IFSC : {doc.ifsc}   MICR No : {doc.micr}",
        f"Product : {doc.product.upper()} ACCOUNT",
        f"Nomination : {doc.nominee}",
        f"Statement from {doc.start.strftime(datefmt)} to {doc.end.strftime(datefmt)}",
    ]
    if layout in TEST:
        header = [
            f"{doc.bank}  /  Statement of Transactions",
            f"Branch name {doc.branch}",
            f"Account: {doc.number} ({doc.product})",
            f"Holder: {doc.holder}",
            f"Joint name: {joint}",
            f"CIF: {doc.customer}",
            f"Nomination: {doc.nominee}",
            f"MICR {doc.micr}   IFSC {doc.ifsc}",
            f"Period {doc.start.strftime(datefmt)} — {doc.end.strftime(datefmt)}",
        ]
    elif r.random() < 0.5:
        for k in (2, 4, 6, 8):
            header[k], header[k + 1] = header[k + 1], header[k]
    if layout != "ocr" or r.random() < 0.17:
        header.append("Balance brought forward " + show(opening))
    heading = {
        "ocr": "Date   Narration\nChq/Ref No.  Value Date  Withdrawal Amt.  Deposit Amt.  Closing Balance",
        "tag": "Posting date  Details  Ref  Value date  Amount  Dr/Cr  Balance",
        "columns": "Date | Description | Instrument | Value Dt | Debit | Credit | Balance",
        "passbook": "Txn Date   Ref.   Particulars   Amount paid in   Amount paid out   Balance",
        "advice": "Posted / Effective   Narrative & instrument   INR amount  Available funds",
    }[layout]
    lines = list(header)
    page_len = r.choice([18, 20, 22, 24, 25]) if layout not in TEST else 16
    for i, t in enumerate(doc.rows):
        if i % page_len == 0:
            if i:
                lines.extend(["", doc.bank])
            lines.extend([f"Page No. {1 + i // page_len}", heading])
        d = t.when.strftime(datefmt)
        v = show(abs(t.change))
        bal = show(t.after)
        dr_tag = t.change < 0
        if layout == "ocr":
            cells = [d + " " + t.narration, t.ref, d, v, bal]
            text = cells[0]
            for cell in cells[1:]:
                if cell:
                    text += r.choice([" ", "\n", "\n", "   "]) + cell
            if r.random() < 0.08:
                text = text.replace(",", ".", 1)
        elif layout == "columns":
            text = " | ".join(
                [d, t.narration, t.ref, d, v if dr_tag else "-", "-" if dr_tag else v, bal]
            )
        elif layout == "tag":
            text = f"{d} {t.narration}  {t.ref} {d} {v} {'Dr' if dr_tag else 'Cr'}  {bal}"
        elif layout == "passbook":
            text = f"{d}   {t.ref or '-'}  {t.narration}\n   {'--' if dr_tag else v}   {v if dr_tag else '--'}    {bal}"
        else:
            text = f"{d} / {d}   {t.narration}\n{t.ref}   {v}    {bal}"
        lines.append(text)
    if layout in TEST:
        lines.extend(
            [
                f"B/F {show(opening)} | C/F {show(closing)}",
                f"Paid out ({dr}): {show(withdrawals)}   Paid in ({cr}): {show(deposits)}",
            ]
        )
    else:
        labels = [
            "Opening Bal.",
            "Dr Count",
            "Cr Count",
            "Total Debits",
            "Total Credits",
            "Closing Bal.",
        ]
        data = [show(opening), str(dr), str(cr), show(withdrawals), show(deposits), show(closing)]

        def wrap(cells):
            return "".join(r.choice([" ", "   ", "\n"]) + s for s in cells).strip()

        lines.extend(["STATEMENT TOTALS", wrap(labels), wrap(data)])
    lines.append(f"Printed {doc.end.strftime(datefmt)}. Electronically issued advice.")
    return "\n".join(lines)


def calculations(doc, debit_limit=5000, txn_limit=10000):
    """The thirteen regular calculated operations, including both inclusive cutoffs."""
    rows = doc.rows
    outgoing = [x for x in rows if x.change < 0]
    incoming = [x for x in rows if x.change > 0]
    low = min(rows, key=lambda x: x.after)
    first = doc.start.replace(day=1)
    second = (first + timedelta(days=32)).replace(day=1)

    def spent(channel):
        return -sum(x.change for x in outgoing if x.kind == channel)

    return {
        "upi": money(spent("UPI")),
        "other": money(-sum(x.change for x in outgoing if x.kind != "UPI")),
        "first": money(-sum(x.change for x in outgoing if x.when.replace(day=1) == first)),
        "second": money(sum(x.change for x in incoming if x.when.replace(day=1) == second)),
        "atm": money(spent("ATM")),
        "fees": money(spent("SMS")),
        "debits": sum(x.change <= -debit_limit * 100 for x in rows),
        "large": sum(abs(x.change) >= txn_limit * 100 for x in rows),
        "delta": money(rows[-1].after - doc.opening),
        "credit": money(max(x.change for x in incoming)),
        "big_date": min(outgoing, key=lambda x: x.change).when.isoformat(),
        "low": money(low.after),
        "low_date": low.when.isoformat(),
    }


# Each operation has its own aliases and paraphrases, independent of the account.
SPECS = {
    "upi": (
        "upi_debit_total total_upi_payments upi_spent",
        "Total withdrawals with a UPI/ narration.|Add UPI debits only. Ignore incoming UPI transfers.",
    ),
    "other": (
        "other_debits_total non_upi_debit_total debits_excluding_upi",
        "Sum the debits except for UPI transactions.|Combined withdrawals on every channel other than UPI.",
    ),
    "first": (
        "first_month_debit_total debits_in_first_month first_month_spend",
        "Add withdrawals posted in the first calendar month of this statement.|Debits total for the month in which the period begins.",
    ),
    "second": (
        "second_month_credit_total credits_in_second_month month_two_receipts",
        "Add deposits in the second calendar month. Zero for a single month.|Total credits for the calendar month following the first, or 0 if no such entries.",
    ),
    "atm": (
        "atm_withdrawal_total total_atm_withdrawals atm_cash",
        "Combined cash drawn at ATMs. Return 0 if absent.|Sum ATM withdrawal amounts only. Use zero if none.",
    ),
    "fees": (
        "charges_total bank_charges_total sms_fees",
        "Add SMS alert fees deducted, or zero when absent.|Total debited for SMS alerts. Return 0 if none.",
    ),
    "debits": (
        "count_large_debits debits_{d}_or_more big_withdrawals",
        "How many debits are at least INR {debit:,}?|Count withdrawals of {debit:,} and above, including equality.",
    ),
    "large": (
        "count_large_transactions transactions_{k}_or_more large_entries",
        "How many transactions reach INR {txn:,} or higher, in either direction?|Count amounts at least {txn:,}, combining debits and credits.",
    ),
    "delta": (
        "net_change balance_change movement",
        "Signed difference between ending and starting balances.|Closing less opening balance. Preserve a negative result.",
    ),
    "credit": (
        "largest_credit biggest_credit_amount maximum_deposit",
        "Value of the largest single credit entry.|Maximum incoming transaction amount.",
    ),
    "big_date": (
        "largest_debit_date date_of_largest_debit max_withdrawal_on",
        "Date of the largest withdrawal in YYYY-MM-DD.|When was the highest individual debit posted? Use ISO date YYYY-MM-DD.",
    ),
    "low": (
        "minimum_balance lowest_balance min_after_txn",
        "Minimum balance immediately after a transaction.|Smallest running balance, excluding the opening balance.",
    ),
    "low_date": (
        "date_of_minimum_balance lowest_balance_date min_balance_on",
        "First date when the running balance reached its lowest point, YYYY-MM-DD.|Posting date for the minimum post-entry balance in YYYY-MM-DD.",
    ),
}


def make_schema(doc, query_seed, transfer=False, focus=False):
    r = random.Random(query_seed)
    debit, txn = (
        (5000, 10000)
        if transfer or r.random() < 0.78
        else r.choice([(2500, 15000), (7500, 20000), (10000, 25000)])
    )
    values = calculations(doc, debit, txn)
    opening, dr, cr, debits, credits, closing = totals(doc)
    direct = {
        "bank": ("bank bank_name institution", "Issuing bank as named in the header.", doc.bank),
        "branch": (
            "branch home_branch branch_name",
            "Branch of account without its bank name.",
            doc.branch,
        ),
        "ifsc": ("ifsc ifsc_code", "Branch IFSC identifier including all 11 characters.", doc.ifsc),
        "micr": ("micr micr_code", "MICR routing code as a nine digit string.", doc.micr),
        "holder": ("holder_name account_holder", "Full name of the primary holder.", doc.holder),
        "joint": (
            "second_holder joint_holder",
            "Joint holder's full name, null when absent.",
            doc.joint,
        ),
        "client": (
            "cif_number cust_id customer_id",
            "Customer or CIF identifier, keep leading zeros.",
            doc.customer,
        ),
        "account": (
            "account_number account_no",
            "Account identifier including every masking character.",
            doc.number,
        ),
        "product": ("product_type account_type", "Category of account.", doc.product),
        "status": (
            "nomination_status nominee_status",
            "Nomination registration status as shown.",
            doc.nominee,
        ),
        "start": (
            "from_date start_date",
            "Statement period start, YYYY-MM-DD.",
            doc.start.isoformat(),
        ),
        "end": ("to_date end_date", "Statement period end, YYYY-MM-DD.", doc.end.isoformat()),
        "opening": (
            "opening_balance starting_balance",
            "Opening amount before the transactions.",
            money(opening),
        ),
        "closing": (
            "closing_balance ending_balance",
            "Balance at the close of the period.",
            money(closing),
        ),
        "count_dr": ("number_of_debits debit_count", "Count of all withdrawals.", dr),
        "count_cr": ("number_of_credits credit_count", "Total number of deposits.", cr),
        "dr": (
            "total_withdrawals total_debits",
            "Combined debit amount for the statement.",
            money(debits),
        ),
        "cr": (
            "total_deposits total_credits",
            "Combined credit amount for the statement.",
            money(credits),
        ),
    }
    groups = {
        "": list(direct)[:4],
        "account": list(direct)[4:10],
        "period": ["start", "end"],
        "summary": list(direct)[12:],
        "analysis": list(values),
    }
    group_names = {
        "": "",
        "account": r.choice(["account", "account_details", "account_info"]),
        "period": r.choice(["period", "statement_period"]),
        "summary": r.choice(["summary", "balances", "account_summary"]),
        "analysis": r.choice(["analysis", "computed_figures"]),
    }
    kinds = {
        "count_cr": "integer",
        "count_dr": "integer",
        "debits": "integer",
        "large": "integer",
        "big_date": "string",
        "low_date": "string",
    }
    if focus:
        refrow = r.choice([x for x in doc.rows if x.ref])
        direct["direction"] = (
            "flow entry_type",
            "Direction for reference " + refrow.ref + " from its balance change.",
            "Debit" if refrow.change < 0 else "Credit",
        )
        direct["after_ref"] = (
            "post_balance balance_at_ref",
            "Balance just after the transaction with reference " + refrow.ref + ".",
            money(refrow.after),
        )
        groups[""].extend(["direction", "after_ref"])
        kinds.update(direction="string", after_ref="number")
    identifiers = r.sample(groups[""][:4], r.choice([1, 2, 2, 3]))
    candidates = [*groups["account"], *groups["summary"]]
    if r.random() < 0.6:
        identifiers.extend(groups["period"])
    identifiers.extend(r.sample(candidates, max(1, r.choice([4, 5, 6]) - len(identifiers))))
    if focus:
        identifiers = identifiers[:3] + ["direction", "after_ref"]
    operations = r.sample(list(values), 8)
    requested = set(identifiers + operations)
    lookup = {}
    schema_fields = {}
    result = {}
    key_style = camel if r.randrange(2) else str
    flat = r.random() < 0.32
    for group, keys in groups.items():
        keys = [k for k in keys if k in requested]
        if not keys:
            continue
        r.shuffle(keys)
        prefix = group_names[group]
        nested = group and not flat and (group == "analysis" or r.random() < 0.85)
        specs, targets = {}, {}
        for op in keys:
            if op in values:
                names, phrases = SPECS[op]
                desc = r.choice(phrases.split("|")).format(debit=debit, txn=txn)
                names = names.format(d=debit, k=f"{txn // 1000}k")
                val = values[op]
                kind = kinds.get(op, "number")
            else:
                names, desc, val = direct[op]
                kind = kinds.get(op, "number" if group == "summary" else "string")
            if kind == "number":
                desc += r.choice(
                    [
                        " Give a JSON number with no currency sign or digit grouping.",
                        " Return a number without commas or units.",
                        "",
                    ]
                )
            if kind == "integer":
                desc += " Return an integer."
            if r.random() < 0.77:
                desc += " Use null if not provided."
            choices = {"product": ["Savings", "Current"], "direction": ["Debit", "Credit"]}.get(op)
            name = r.choice(names.split())
            key = key_style(name if nested or not prefix else prefix + "_" + name)
            specs[key] = leaf(desc, kind, choices)
            targets[key] = val
            lookup[key_style(prefix) + "." + key if nested else key] = op
        if nested:
            schema_fields[key_style(prefix)] = obj(specs)
            result[key_style(prefix)] = targets
        else:
            schema_fields.update(specs)
            result.update(targets)
    return obj(schema_fields), result, lookup


def statement(seed, n=80, layout="ocr", *, easy=False, focus=False):
    """JSONL row with event-compatible messages, paths and labels computed in Python."""
    doc = simulate(seed, n, easy)
    schema, target, ops = make_schema(doc, seed ^ 0x215FF, layout in TEST, focus)
    q = random.Random(seed ^ 0x63DE).choice(
        [
            "Extract the requested bank statement data and calculations.",
            "Read this statement and return the account information and transaction analysis.",
            "Use the supplied schema to summarize this account's activity.",
            "Report the account details, period and movement from this statement.",
        ]
    )
    return {
        "family": "statement",
        "layout": layout,
        "case_seed": seed,
        "n": n,
        "operations": ops,
        "messages": format_chat(render(doc, layout), q, schema, target),
    }


def curriculum(steps=120, seed=714290):
    """Yield 28 new statements for each five optimizer steps, with increasing complexity."""
    if not steps or steps % 5:
        raise ValueError("Use positive multiples of five steps")
    r = random.Random(seed)
    for block in range(steps // 5):
        pct = (block + 0.5) / (steps // 5)
        for _ in range(28):
            if pct < 0.2:
                n = r.randint(5, 16)
                probs = (4, 3, 3)
            elif pct < 0.45:
                n = r.randint(15, 44)
                probs = (1, 3, 6)
            elif pct < 0.75:
                n = r.randint(36, 78)
                probs = (1, 3, 8)
            else:
                n = r.randint(69, 97) if r.random() < 0.83 else r.randint(15, 52)
                probs = (0, 2, 7)
            layout = r.choices(TRAIN, weights=probs, k=1)[0]
            yield statement(
                r.getrandbits(64),
                n,
                layout,
                easy=pct < 0.16,
                focus=pct < 0.55 and r.random() < 0.35,
            )


def mixed(replay, steps=120, seed=714290):
    """Exactly 70% new bank documents and 30% non-bank replay across five families."""
    if hashlib.sha256(replay).hexdigest() != REPLAY_SHA:
        raise ValueError("Expected the original broad synthetic corpus")
    r = random.Random(seed + 9)
    pool = {}
    for row in map(json.loads, replay.splitlines()):
        pool.setdefault(row["family"], []).append(row)
    for subset in pool.values():
        r.shuffle(subset)
    stream = iter(curriculum(steps, seed))
    families = ["invoice"] * 4 + ["order"] * 3 + ["meeting"] * 2 + ["payroll"] * 2 + ["call"]
    for _ in range(steps // 5):
        r.shuffle(families)
        pos = 0
        for keep in [2, 3, 2, 3, 2]:
            batch = [next(stream) for _ in range(8 - keep)]
            batch.extend(pool[k].pop() for k in families[pos : pos + keep])
            pos += keep
            r.shuffle(batch)
            yield from batch


def transfer():
    """Two unseen renderings per synthetic account. Matched labels and schema."""
    for i in range(32):
        n = [12, 24, 53, 72, 83, 97, 115, 134][i % 8]
        for layout in TEST:
            yield statement(9102304000 + i, n, layout)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=120)
    p.add_argument("--seed", type=int, default=714290)
    args = p.parse_args()
    rows = list(mixed(Path("data/e3-real.jsonl").read_bytes(), args.steps, args.seed))
    with args.output.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print(
        Counter(r["family"] for r in rows),
        Counter(r["layout"] for r in rows if r["family"] == "statement"),
    )
    print("Long rows", sum(r.get("n", 0) >= 70 for r in rows))
    print(hashlib.sha256(args.output.read_bytes()).hexdigest())
