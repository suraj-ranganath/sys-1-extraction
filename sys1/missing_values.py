"""Paired examples for missing values. Two documents differ in one optional fact.

absent pair: the same document with and without one optional line or block. Only the labels
that rest on it change, between a value and null.
change pair: the same order with and without one cancelled line or one revised quantity, so a
sum moves by a known amount.
phrase pair: the same phone order with the delivery date said outright or as days from the call.
Other optional facts vary independently, so a value of the wrong party often sits where the
requested one is missing. Fields that are zero when nothing applies stay zero, not null.
Python owns every label. No practice record, prediction or SOB data is read.
"""

import argparse
import json
import random
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from jsonschema import Draft7Validator

from .contrast_pairs import catalog, indian, western
from .curriculum import camel, leaf
from .infer import messages
from .synthetic import money, obj
from .vendor.evaluate import flatten_leaf_paths

NULL = " Use null if the document does not state it."
FIRST = [
    *["Asha", "Bharat", "Chitra", "Dev", "Esha", "Farhan", "Gauri", "Hari", "Indu", "Jatin"],
    *["Kavya", "Lokesh", "Mohan", "Neha", "Omkar", "Pooja", "Rahul", "Sneha", "Tarun", "Uma"],
    *["Vikram", "Yamini", "Zubin", "Anil", "Bina", "Deepak"],
]
LAST = [
    *["Agarwal", "Bose", "Chawla", "Desai", "Fernandes", "Gill", "Hegde", "Iyer", "Joshi"],
    *["Kulkarni", "Menon", "Naidu", "Pillai", "Rao", "Saxena", "Thakur", "Verma", "Bhatt"],
    *["Dutta", "Kapoor"],
]
HEADS = [
    *["Aravali", "Bluestone", "Chenab", "Dhruva", "Eastwind", "Falcon", "Girnar", "Himadri"],
    *["Indus", "Jyoti", "Konark", "Lotus", "Malabar", "Nilgiri", "Orchid", "Pragati", "Rohini"],
    *["Sagar", "Tungabhadra", "Utkal", "Vindhya"],
]
TAILS = [
    "Polymers Pvt Ltd",
    "Engineering Works",
    "Traders",
    "Agro Industries",
    "Textiles Ltd",
    "Enterprises",
    "Tools & Hardware",
    "Logistics LLP",
    "Electricals",
    "Packaging Co",
    "Foods Pvt Ltd",
    "Chemicals",
]
PLACES = [
    ("Pune", "Maharashtra", "27"),
    ("Nagpur", "Maharashtra", "27"),
    ("Jaipur", "Rajasthan", "08"),
    ("Udaipur", "Rajasthan", "08"),
    ("Kochi", "Kerala", "32"),
    ("Chennai", "Tamil Nadu", "33"),
    ("Coimbatore", "Tamil Nadu", "33"),
    ("Hyderabad", "Telangana", "36"),
    ("Kolkata", "West Bengal", "19"),
    ("Lucknow", "Uttar Pradesh", "09"),
    ("Kanpur", "Uttar Pradesh", "09"),
    ("Ahmedabad", "Gujarat", "24"),
    ("Vadodara", "Gujarat", "24"),
    ("Bhopal", "Madhya Pradesh", "23"),
    ("Ludhiana", "Punjab", "03"),
    ("Guwahati", "Assam", "18"),
]
UNITS = ["Nos", "Kg", "Box", "Mtr", "Ltr", "Set", "Hrs", "Rolls"]
SPOKEN = {"Nos": "pieces", "Kg": "kilos", "Box": "boxes", "Mtr": "metres", "Ltr": "litres"}
SPOKEN |= {"Set": "sets", "Hrs": "hours", "Rolls": "rolls"}
MONTHS = [
    *["January", "February", "March", "April", "May", "June", "July", "August", "September"],
    *["October", "November", "December"],
]
GROUPS = ["analysis", "computed_figures", "summary", "derived"]
ROUND = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 24, 25, 30, 40, 50, 60, 75, 100, 120, 150, 200, 250]
RATES = [[5, 12, 18, 28], [12, 18], [5, 12], [12, 28], [18, 28], [5, 18], [5, 12, 18]]


def slashed(d):
    return d.strftime("%d/%m/%Y")


def worded(d):
    return f"{d.day} {MONTHS[d.month - 1][:3]} {d.year}"


def spoken(d):
    n = d.day
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix} {MONTHS[d.month - 1]} {d.year}"


def person(rng):
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def phone(rng):
    return f"+91 {rng.randrange(70000, 99999)} {rng.randrange(10000, 99999)}"


def chances(rng, odds):
    return {k: rng.random() < p for k, p in odds.items()}


def party(rng, used, place=None):
    while True:
        name = f"{rng.choice(HEADS)} {rng.choice(TAILS)}"
        if name.split()[0] not in used:
            used.add(name.split()[0])
            break
    city, state, code = place or rng.choice(PLACES)
    letters = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5))
    tail = f"{rng.randrange(1000, 9999)}{rng.choice('ABCDEFGHJK')}{rng.randrange(1, 9)}Z"
    road = rng.choice(["Road", "Street", "Nagar", "Marg"])
    return {
        "name": name,
        "street": f"{rng.randrange(1, 900)}, {rng.choice(LAST)} {road}",
        "city": city,
        "state": state,
        "code": code,
        "pin": str(rng.randrange(110000, 899999)),
        "gstin": f"{code}{letters}{tail}{rng.choice('123456789ABCDEFG')}",
        "phone": phone(rng),
        "email": f"{rng.choice(['accounts', 'sales', 'billing'])}@{name.split()[0].lower()}.in",
    }


def goods(rng, n, top=4_000_000):
    """Line items with quantity, unit and rate in paise. Half the quantities are round."""
    return [
        {
            "name": name,
            "qty": rng.choice(ROUND) if rng.random() < 0.5 else rng.randint(2, 180),
            "unit": rng.choice(UNITS),
            "rate": rng.randrange(900, top),
        }
        for name in catalog(rng, n)
    ]


# GST invoices as text taken from a scan. Optional header fields and a ship-to block.
def invoice_facts(rng):
    used = set()
    seller = party(rng, used)
    inter = rng.random() < 0.4
    home = (seller["city"], seller["state"], seller["code"])
    away = rng.choice([p for p in PLACES if p[2] != seller["code"]])
    buyer = party(rng, used, away if inter else home)
    ship = party(rng, used, rng.choice([p for p in PLACES if p[2] == buyer["code"]]))
    lines = goods(rng, rng.randint(4, 8))
    plain, rates = rng.random() < 0.45, rng.choice(RATES)
    for x in lines:
        x["disc"] = 0 if plain else rng.choice([0, 0, 25, 50, 100])  # tenths of a percent
        x["taxable"] = (x["qty"] * x["rate"] * (1000 - x["disc"]) + 500) // 1000
        x["gst"] = rng.choice(rates)
        x["tax"] = (x["taxable"] * x["gst"] + 50) // 100
        x["hsn"] = str(rng.randrange(1000, 9999))
    if len({x["taxable"] for x in lines}) < len(lines):
        return invoice_facts(rng)
    sep = rng.choice("-/")
    return {
        "seller": seller,
        "buyer": buyer,
        "ship": ship,
        "inter": inter,
        "number": f"{rng.choice(['INV', 'GST', 'TI', 'SI'])}{sep}{rng.randrange(1000, 99999)}",
        "day": date(2026, 1, 1) + timedelta(days=rng.randrange(330)),
        "credit": rng.choice([7, 10, 15, 21, 30, 45, 60, 90]),
        "po": f"PO{sep}{rng.randrange(1000, 9999)}",
        "so": f"SO/{rng.randrange(1000, 9999)}",
        "eway": " ".join(str(rng.randrange(1000, 9999)) for _ in range(3)),
        "lines": lines,
        "labels": rng.randrange(3),
        "stacked": rng.random() < 0.5,
        "money": rng.choice([western, indian]),
        "has": chances(
            rng,
            {
                "ship": 0.45,
                "buyer_gstin": 0.6,
                "ship_gstin": 0.7,
                "po": 0.55,
                "so": 0.5,
                "seller_phone": 0.5,
                "buyer_phone": 0.6,
                "terms": 0.55,
                "due": 0.55,
                "eway": 0.4,
            },
        ),
    }


def invoice_fields(f):
    has, lines, s, b, c = f["has"], f["lines"], f["seller"], f["buyer"], f["ship"]
    tax = sum(x["tax"] for x in lines)
    due = f["day"] + timedelta(days=f["credit"])
    big = max(lines, key=lambda x: x["taxable"])
    small = min(lines, key=lambda x: x["taxable"])
    consignee = {
        "name": ("Name exactly as printed.", c["name"]),
        "gstin": ("Consignee's 15-character GSTIN.", c["gstin"] if has["ship_gstin"] else None),
        "city": ("City name only.", c["city"]),
        "pin_code": ("Six-digit PIN code as a string.", c["pin"]),
    }
    block = (
        "The separate consignee or ship-to party, only if the document shows one. "
        "Use null if there is no separate ship-to block."
    )
    return {
        "invoice_number": ("string", False, "Invoice number exactly as printed.", f["number"]),
        "invoice_date": ("string", False, "Invoice date, ISO 8601 (YYYY-MM-DD).", str(f["day"])),
        "seller_gstin": ("string", False, "Seller's 15-character GSTIN.", s["gstin"]),
        "buyer_name": ("string", False, "Name of the billed party exactly as printed.", b["name"]),
        "buyer_gstin": (
            "string",
            False,
            "Buyer's 15-character GSTIN.",
            b["gstin"] if has["buyer_gstin"] else None,
        ),
        "po_number": (
            "string",
            False,
            "Buyer's purchase order number exactly as printed.",
            f["po"] if has["po"] else None,
        ),
        "seller_phone": (
            "string",
            False,
            "Seller's phone number exactly as printed.",
            s["phone"] if has["seller_phone"] else None,
        ),
        "payment_terms": (
            "string",
            False,
            "Payment terms exactly as printed.",
            f"Net {f['credit']}" if has["terms"] else None,
        ),
        "due_date": (
            "string",
            False,
            "Payment due date, ISO 8601 (YYYY-MM-DD).",
            str(due) if has["due"] else None,
        ),
        "eway_bill_number": (
            "string",
            False,
            "E-way bill number exactly as printed.",
            f["eway"] if has["eway"] else None,
        ),
        "ship_to": ("object", False, block, consignee if has["ship"] else None, consignee),
        "igst_total": ("number", False, "Total IGST amount.", money(tax) if f["inter"] else None),
        "cgst_total": (
            "number",
            False,
            "Total CGST amount.",
            None if f["inter"] else money((tax + 1) // 2),
        ),
        "sgst_total": (
            "number",
            False,
            "Total SGST amount.",
            None if f["inter"] else money(tax // 2),
        ),
        "credit_days": (
            "integer",
            True,
            "Days from the invoice date to the due date.",
            f["credit"] if has["due"] else None,
        ),
        "line_count": ("integer", True, "Number of line items.", len(lines)),
        "taxable_total": (
            "number",
            True,
            "Total taxable value before GST.",
            money(sum(x["taxable"] for x in lines)),
        ),
        "largest_line": (
            "string",
            True,
            "Description of the line with the largest taxable value, exactly as printed.",
            big["name"],
        ),
        "smallest_taxable": (
            "number",
            True,
            "Taxable value of the smallest line.",
            money(small["taxable"]),
        ),
        "discount_total": (
            "number",
            True,
            "Total discount given across all lines (quantity x rate minus taxable value); 0 if none.",
            money(sum(x["qty"] * x["rate"] - x["taxable"] for x in lines)),
        ),
        "gst_at_18": (
            "number",
            True,
            "Total GST on lines taxed at 18%; 0 if none.",
            money(sum(x["tax"] for x in lines if x["gst"] == 18)),
        ),
        "low_rate_lines": (
            "integer",
            True,
            "Number of lines with a GST rate of 5% or less.",
            sum(x["gst"] <= 5 for x in lines),
        ),
    }


def invoice_render(f):
    has, s, b, c, cash = f["has"], f["seller"], f["buyer"], f["ship"], f["money"]
    v = f["labels"]

    def pair(label, value):
        return [label, value] if f["stacked"] else [f"{label}: {value}"]

    def block(p, gstin, contact):
        out = [p["name"], f"{p['street']}, {p['city']}", f"{p['state']} - {p['pin']}"]
        if gstin:
            out.append(f"GSTIN/UIN: {p['gstin']}")
        out.append(f"State Name: {p['state']}, Code: {p['code']}")
        if contact:
            out.append(f"Contact: {p['phone']}")
        return out

    out = ["TAX INVOICE", *block(s, True, False)]
    if has["seller_phone"]:
        out.append(f"{['Phone', 'Tel', 'Ph'][v]}: {s['phone']}")
    out += pair(["Invoice No.", "Invoice Number", "Bill No."][v], f["number"])
    out += pair(["Dated", "Invoice Date", "Date"][v], slashed(f["day"]))
    if has["po"]:
        out += pair(["Buyer's Order No.", "PO Number", "Customer PO Ref"][v], f["po"])
    if has["so"]:
        out += pair(["Sales Order No.", "Our Order Ref", "SO Number"][v], f["so"])
    if has["due"]:
        due = f["day"] + timedelta(days=f["credit"])
        out += pair(["Due Date", "Payment Due", "Due On"][v], [slashed, worded, slashed][v](due))
    if has["terms"]:
        out += pair(["Mode/Terms of Payment", "Payment Terms", "Terms"][v], f"Net {f['credit']}")
    if has["eway"]:
        out += pair(["e-Way Bill No.", "EWB No.", "E-Way Bill"][v], f["eway"])
    out.append(["Buyer (Bill to)", "Bill To", "Billed to"][v])
    out += block(b, has["buyer_gstin"], has["buyer_phone"])
    if has["ship"]:
        out.append(["Consignee (Ship to)", "Ship To", "Delivery Address"][v])
        out += block(c, has["ship_gstin"], True)
    out.append(f"Place of Supply: {b['state']} ({b['code']})")
    out.append("Sl Description HSN/SAC Qty Unit Rate Disc % Taxable Value GST % Tax Amt")
    for i, x in enumerate(f["lines"], 1):
        out.append(
            f"{i} {x['name']} {x['hsn']} {x['qty']} {x['unit']} {cash(x['rate'])} "
            f"{x['disc'] / 10:g} {cash(x['taxable'])} {x['gst']}% {cash(x['tax'])}"
        )
    tax = sum(x["tax"] for x in f["lines"])
    taxable = sum(x["taxable"] for x in f["lines"])
    out += pair("Taxable Value", cash(taxable))
    if f["inter"]:
        out += pair("IGST", cash(tax))
    else:
        out += pair("CGST", cash((tax + 1) // 2)) + pair("SGST", cash(tax // 2))
    total = taxable + tax
    rounded = (total + 50) // 100 * 100
    out += pair("Round Off", f"{(rounded - total) / 100:+.2f}")
    out += pair("Total", f"₹ {cash(rounded)}")
    return "\n".join(out)


def settled(f):
    """Each item after the changes that this document contains."""
    has, pick = f["has"], f["pick"]
    return [
        {
            **x,
            "final_qty": x["new_qty"] if has.get("qty") and i == pick.get("qty") else x["qty"],
            "final_rate": x["new_rate"] if has["price"] and i == pick["price"] else x["rate"],
            "gone": bool(has["cancel"] and i == pick["cancel"]),
        }
        for i, x in enumerate(f["items"])
    ]


# Order emails. A revised delivery date, an advance and a replaced order are each optional.
def email_facts(rng):
    used = set()
    buyer, seller = party(rng, used), party(rng, used)
    start = date(2026, 1, 5) + timedelta(days=rng.randrange(300))
    items = goods(rng, rng.randint(3, 7), 900_000)
    a, b, c = rng.sample(range(len(items)), 3)
    items[a]["new_rate"] = items[a]["rate"] * rng.choice([90, 92, 95, 97]) // 100
    items[b]["new_qty"] = items[b]["qty"] + rng.choice([1, 2, 5, 10, 20, 25])
    order = start + timedelta(days=rng.randint(4, 9))
    first = order + timedelta(days=rng.randint(10, 40))
    return {
        "buyer": buyer,
        "seller": seller,
        "people": (person(rng), person(rng)),
        "start": start,
        "order": order,
        "first": first,
        "later": first + timedelta(days=rng.randint(3, 21)),
        "items": items,
        "pick": {"price": a, "qty": b, "cancel": c},
        "quote": f"QT-{rng.randrange(1000, 9999)}",
        "po": f"PO/2026/{rng.randrange(100, 9999)}",
        "old_po": f"PO/2026/{rng.randrange(100, 9999)}",
        "advance": rng.choice([10, 20, 25, 30, 40, 50]),
        "net": rng.choice([15, 30, 45]),
        "restate": rng.random() < 0.6,
        "money": rng.choice([western, indian]),
        "has": chances(
            rng,
            {
                "revised": 0.45,
                "advance": 0.45,
                "old_po": 0.35,
                "quote": 0.7,
                "price": 0.5,
                "qty": 0.45,
                "cancel": 0.45,
            },
        ),
    }


def email_fields(f):
    has, items = f["has"], settled(f)
    live = [x for x in items if not x["gone"]]
    final = f["later"] if has["revised"] else f["first"]
    top = max(live, key=lambda x: x["final_rate"])
    return {
        "po_number": ("string", False, "Purchase order number of the order placed.", f["po"]),
        "quotation_ref": (
            "string",
            False,
            "The supplier's quotation number.",
            f["quote"] if has["quote"] else None,
        ),
        "replaced_po_number": (
            "string",
            False,
            "An earlier purchase order number that this order cancelled and replaced, if any.",
            f["old_po"] if has["old_po"] else None,
        ),
        "final_delivery_date": (
            "string",
            False,
            "Delivery date finally agreed, ISO 8601 (YYYY-MM-DD).",
            str(final),
        ),
        "initial_delivery_date": (
            "string",
            False,
            "The earlier delivery date, only if it was later revised; ISO 8601 (YYYY-MM-DD).",
            str(f["first"]) if has["revised"] else None,
        ),
        "advance_percent": (
            "number",
            False,
            "Advance payment as a percentage (e.g. 20 for 20%).",
            f["advance"] if has["advance"] else None,
        ),
        "delivery_city": ("string", False, "City of delivery.", f["buyer"]["city"]),
        "total_units": (
            "number",
            True,
            "Sum of the final quantities of items not cancelled.",
            sum(x["final_qty"] for x in live),
        ),
        "items_cancelled": (
            "integer",
            True,
            "Number of items cancelled during the thread.",
            len(items) - len(live),
        ),
        "cancelled_value": (
            "number",
            True,
            (
                "Value in INR of the items that were cancelled, at the quantity and price agreed "
                "before cancellation; 0 if none."
            ),
            money(sum(x["final_qty"] * x["final_rate"] for x in items if x["gone"])),
        ),
        "renegotiation_saving": (
            "number",
            True,
            (
                "Total saving from renegotiated unit prices: (quoted price - final price) x final "
                "quantity over items not cancelled; 0 if none."
            ),
            money(sum(x["final_qty"] * (x["rate"] - x["final_rate"]) for x in live)),
        ),
        "days_order_to_delivery": (
            "integer",
            True,
            "Days from the order date to the final delivery date.",
            (final - f["order"]).days,
        ),
        "order_value": (
            "number",
            True,
            (
                "Value of the final order in INR: final quantity x final unit price over items "
                "not cancelled."
            ),
            money(sum(x["final_qty"] * x["final_rate"] for x in live)),
        ),
        "highest_priced_item": (
            "string",
            True,
            "Item with the highest final unit price among those not cancelled.",
            top["name"],
        ),
    }


def email_render(f):
    has, b, s, cash = f["has"], f["buyer"], f["seller"], f["money"]
    (bp, sp), items, po = f["people"], settled(f), f["po"]
    mails, day = [], [f["start"] - timedelta(days=1)]

    def mail(sender, subject, body, gap=1):
        day[0] += timedelta(days=gap)
        who = (bp, b, sp, s) if sender == "b" else (sp, s, bp, b)
        hour = f"{9 + len(mails) % 8}:{(17 * len(mails) + 5) % 60:02}"

        def address(name, firm):
            return f"{name} <{name.split()[0].lower()}@{firm['email'].split('@')[1]}>"

        mails.append(
            f"From: {address(who[0], who[1])}\nTo: {address(who[2], who[3])}\n"
            f"Date: {worded(day[0])}, {hour}\nSubject: {subject}\n\n{body}\n\n"
            f"Regards,\n{who[0]}\n{who[1]['name']}"
        )

    def listing(rows, qty, rate=None):
        return "\n".join(
            f"{i}. {x['name']} - {x[qty]} {x['unit']}" + (f" @ Rs. {cash(x[rate])}" if rate else "")
            for i, x in enumerate(rows, 1)
        )

    city = b["city"]
    mail(
        "b",
        "Request for quotation",
        f"Please quote for delivery at {city}:\n{listing(items, 'qty')}",
    )
    ref = f" {f['quote']}" if has["quote"] else ""
    pay = f"Net {f['net']}"
    if has["advance"]:
        pay = f"{f['advance']}% advance with the order, balance Net {f['net']}"
    mail(
        "s",
        "RE: Request for quotation",
        f"Please find our quotation{ref} below:\n{listing(items, 'qty', 'rate')}\n"
        f"Payment terms: {pay}.\nWe can deliver at {city} on {slashed(f['first'])}.",
    )
    if has["price"]:
        x = items[f["pick"]["price"]]
        mail("b", "RE: Quotation - price", f"The rate for {x['name']} is high. Can you do better?")
        mail(
            "s",
            "RE: Quotation - price",
            f"For {x['name']} we can offer Rs. {cash(x['final_rate'])} per {x['unit']}. "
            "Other rates stay as quoted.",
        )
    day[0] = f["order"] - timedelta(days=1)
    old = ""
    if has["old_po"]:
        old = f" This order replaces our earlier {f['old_po']}, which stands cancelled."
    mail(
        "b",
        f"Purchase Order {po}",
        f"Please treat this email as our Purchase Order {po} dated {slashed(f['order'])}.{old}\n"
        f"{listing(items, 'qty', 'final_rate')}\n"
        f"Delivery: {city}, on {slashed(f['first'])}\nPayment: {pay}",
    )
    mail("s", f"RE: Purchase Order {po}", f"We acknowledge {po} and confirm the items and prices.")
    if has["qty"]:
        x = items[f["pick"]["qty"]]
        mail(
            "b",
            f"{po} - quantity change",
            f"Please change {x['name']} from {x['qty']} to {x['final_qty']} {x['unit']}. "
            "Everything else stays the same.",
            2,
        )
        mail(
            "s",
            f"RE: {po} - quantity change",
            f"Noted, {x['name']} is now {x['final_qty']} {x['unit']}.",
        )
    if has["cancel"]:
        x = items[f["pick"]["cancel"]]
        mail(
            "b",
            f"{po} - cancel one line",
            f"We need to cancel the {x['name']} line from {po}. All other lines remain.",
            2,
        )
        rest = [x for x in items if not x["gone"]]
        tail = ""
        if f["restate"]:
            tail = f" The order now stands as:\n{listing(rest, 'final_qty', 'final_rate')}"
        mail(
            "s",
            f"RE: {po} - cancel one line",
            f"Confirmed, {x['name']} is removed from {po}.{tail}",
        )
    if has["revised"]:
        mail(
            "s",
            f"{po} - delivery",
            f"Due to a transport delay we cannot deliver on {slashed(f['first'])}. "
            f"The new delivery date is {slashed(f['later'])}.",
            2,
        )
        mail(
            "b",
            f"RE: {po} - delivery",
            f"Accepted. We will expect delivery on {slashed(f['later'])}.",
        )
    else:
        mail("b", f"RE: {po}", "Thank you. Please keep to the confirmed delivery date.", 2)
    return "\n\n---\n\n".join(mails)


# Phone orders as a transcript. The delivery date may be given as days from the call date.
RELATIVE = [(7, "one week"), (14, "two weeks"), (21, "three weeks"), (28, "four weeks")]
RELATIVE += [(n, f"{n} days") for n in (10, 12, 15, 18, 20, 25, 30, 45)]


def call_facts(rng):
    used = set()
    buyer, seller = party(rng, used), party(rng, used)
    items = goods(rng, rng.randint(3, 7), 2_500_000)
    for x in items:
        x["rate"] = max(100, x["rate"] // 100 * 100)
    a, c = rng.sample(range(len(items)), 2)
    items[a]["new_rate"] = max(100, items[a]["rate"] * rng.choice([90, 94, 96]) // 10000 * 100)
    days, phrase = rng.choice(RELATIVE)
    today = date(2026, 1, 3) + timedelta(days=rng.randrange(330))
    return {
        "buyer": buyer,
        "seller": seller,
        "agent": rng.choice(FIRST),
        "caller": person(rng),
        "today": today,
        "days": days,
        "phrase": phrase,
        "asked": today + timedelta(days=rng.randint(3, max(4, days - 2))),
        "items": items,
        "pick": {"price": a, "cancel": c},
        "advance": rng.choice([10, 20, 25, 30, 40, 50]),
        "mode": rng.choice(["NEFT", "RTGS", "cheque", "UPI"]),
        "number": str(rng.randrange(10000, 99999)),
        "tone": rng.randrange(3),
        "has": chances(
            rng, {"advance": 0.45, "relative": 0.6, "asked": 0.6, "price": 0.5, "cancel": 0.5}
        ),
    }


def call_fields(f):
    has, items = f["has"], settled(f)
    live = [x for x in items if not x["gone"]]
    value = sum(x["qty"] * x["final_rate"] for x in live)
    return {
        "delivery_date": (
            "string",
            False,
            "Delivery date finally agreed, ISO 8601 (YYYY-MM-DD).",
            str(f["today"] + timedelta(days=f["days"])),
        ),
        "requested_date": (
            "string",
            False,
            "Delivery date the buyer first asked for, ISO 8601 (YYYY-MM-DD).",
            str(f["asked"]) if has["asked"] else None,
        ),
        "order_number": ("string", False, "Order number given on the call.", f["number"]),
        "payment_mode": ("string", False, "Mode of payment agreed.", f["mode"]),
        "delivery_city": ("string", False, "City of delivery.", f["buyer"]["city"]),
        "advance_percent": (
            "number",
            False,
            "Advance payment as a percentage (e.g. 20 for 20%).",
            f["advance"] if has["advance"] else None,
        ),
        "advance_inr": (
            "number",
            True,
            "Advance payable in INR: the advance percentage of the order value.",
            money(value * f["advance"] // 100) if has["advance"] else None,
        ),
        "days_until_delivery": (
            "integer",
            True,
            "Days from the call date to the agreed delivery date.",
            f["days"],
        ),
        "items_ordered": (
            "integer",
            True,
            "Number of items in the final order (after any dropped).",
            len(live),
        ),
        "total_quantity": (
            "number",
            True,
            "Sum of the final quantities of the items ordered.",
            sum(x["qty"] for x in live),
        ),
        "order_value": (
            "number",
            True,
            "Value of the final order in INR: quantity x final unit price over items not dropped.",
            money(value),
        ),
        "discount_saving": (
            "number",
            True,
            (
                "Saving from discounts agreed on the call: (quoted price - final price) x quantity, "
                "summed; 0 if none."
            ),
            money(sum(x["qty"] * (x["rate"] - x["final_rate"]) for x in live)),
        ),
    }


def call_render(f):
    has, items, t = f["has"], settled(f), f["tone"]
    clock, out = [0], []

    def say(who, text):
        out.append(f"[{clock[0] // 60}:{clock[0] % 60:02}] SPEAKER_0{who}: {text}")
        clock[0] += 3 + (len(text) * 7 + len(out) * 3) % 7

    def rupees(paise):
        return f"{paise // 100:,} rupees"

    hello = ["Good morning", "Hello", "Good afternoon"][t]
    say(0, f"{hello}, {f['seller']['name']}, {f['agent']} speaking.")
    say(1, f"Hi {f['agent']}, this is {f['caller']} from {f['buyer']['name']}. I'd like to order.")
    say(0, f"Sure, let me open an order sheet. Today is {spoken(f['today'])}. Go ahead.")
    for i, x in enumerate(items):
        unit = SPOKEN[x["unit"]]
        lead = ["First", "Next", "Then", "Also", "After that", "And", "And last"][i]
        say(1, f"{lead}, {x['name']}. I need {x['qty']} {unit}.")
        one = "box" if unit == "boxes" else unit[:-1]
        say(0, f"{x['name']}, {x['qty']} {unit}. That's {rupees(x['rate'])} per {one}.")
        if x["final_rate"] != x["rate"]:
            say(1, "That is on the higher side. Can you do something there?")
            say(
                0,
                f"Okay, I can bring it down from {rupees(x['rate'])} to {rupees(x['final_rate'])}.",
            )
            say(1, "That works.")
    for x in items:
        if x["gone"]:
            say(1, f"Wait, hold on. The {x['name']}, drop that. We already sourced it locally.")
            say(0, f"Okay, removing the {x['name']} from the order completely.")
    say(1, f"Now, delivery is to {f['buyer']['city']}.")
    agreed = spoken(f["today"] + timedelta(days=f["days"]))
    promise = f"{f['phrase']} from today" if has["relative"] else agreed
    if has["asked"]:
        say(0, "Noted. Any particular date?")
        say(1, f"We'd want this by {spoken(f['asked'])}.")
        say(0, "That's going to be difficult, I can't commit to that.")
        say(1, "So what's realistic?")
        say(0, f"Realistically, {promise}. That I can promise.")
    else:
        say(0, f"Noted. I can deliver {'in ' + promise if has['relative'] else 'on ' + agreed}.")
    say(1, f"Okay, fine, {promise} then.")
    say(0, "And payment, how would you like to pay?")
    say(1, f"{f['mode']}, as usual.")
    if has["advance"]:
        say(
            0,
            f"{f['mode']}, done. We need {f['advance']} percent in advance, the rest on delivery.",
        )
        say(1, f"{f['advance']} percent advance is fine.")
    else:
        say(0, f"{f['mode']}, done.")
    say(0, f"Let me generate your order number. It's {f['number']}.")
    say(1, "Got it. Anything else you need from me?")
    say(0, "No, that's everything on my side. You'll get the confirmation by email.")
    say(1, f"Thanks, {f['agent']}. Bye.")
    return "\n".join(out)


# Bank statements with optional header details.
KINDS = [("UPI", -1), ("UPI", 1), ("NEFT", 1), ("NEFT", -1), ("ATM WDL", -1), ("CHQ", -1)]
KINDS += [("SALARY", 1), ("IMPS", 1)]


def bank_facts(rng):
    opening = rng.randrange(2_000_000, 90_000_000)
    start = date(2026, 1, 1) + timedelta(days=rng.randrange(300))
    rows, balance, day = [], opening, start
    for _ in range(rng.randint(8, 14)):
        day += timedelta(days=rng.randint(1, 5))
        kind, sign = rng.choice(KINDS)
        amount = rng.randrange(20_000, 9_000_000)
        if sign < 0 and amount > balance:
            sign = 1
        balance += sign * amount
        text = f"{kind}/{rng.randrange(100000, 999999)}/{rng.choice(LAST).upper()}"
        rows.append({"day": day, "text": text, "sign": sign, "amount": amount, "balance": balance})
    if len({r["amount"] for r in rows}) < len(rows) or not {1, -1} <= {r["sign"] for r in rows}:
        return bank_facts(rng)
    code = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVY") for _ in range(4))
    return {
        "bank": f"{rng.choice(HEADS)} {rng.choice(['Bank', 'Co-operative Bank', 'Grameen Bank'])}",
        "city": rng.choice(PLACES)[0],
        "holder": person(rng),
        "joint": person(rng),
        "account": str(rng.randrange(10**10, 10**12)),
        "ifsc": f"{code}0{rng.randrange(100000, 999999)}",
        "micr": str(rng.randrange(110002001, 899999999)),
        "cif": str(rng.randrange(10**7, 10**9)),
        "opening": opening,
        "start": start,
        "end": day + timedelta(days=rng.randint(0, 3)),
        "rows": rows,
        "labels": rng.randrange(3),
        "money": rng.choice([western, indian]),
        "has": chances(rng, {"micr": 0.5, "cif": 0.5, "joint": 0.35, "nominee": 0.5}),
    }


def bank_fields(f):
    has, rows = f["has"], f["rows"]
    credit = max((r for r in rows if r["sign"] > 0), key=lambda r: r["amount"])
    debit = max((r for r in rows if r["sign"] < 0), key=lambda r: r["amount"])
    return {
        "account_number": ("string", False, "Account number as a string.", f["account"]),
        "account_holder": ("string", False, "Name of the primary account holder.", f["holder"]),
        "ifsc_code": ("string", False, "IFSC code of the branch.", f["ifsc"]),
        "micr_code": ("string", False, "9-digit MICR code.", f["micr"] if has["micr"] else None),
        "customer_id": (
            "string",
            False,
            "Customer ID / CIF number as a string.",
            f["cif"] if has["cif"] else None,
        ),
        "joint_holder": (
            "string",
            False,
            "Joint account holder's name, if any.",
            f["joint"] if has["joint"] else None,
        ),
        "nomination": (
            "string",
            False,
            "Nomination status exactly as printed.",
            "Registered" if has["nominee"] else None,
        ),
        "opening_balance": ("number", False, "Opening balance.", money(f["opening"])),
        "closing_balance": ("number", False, "Closing balance.", money(rows[-1]["balance"])),
        "net_change": (
            "number",
            True,
            "Closing balance minus opening balance (negative if it fell).",
            money(rows[-1]["balance"] - f["opening"]),
        ),
        "largest_credit": (
            "number",
            True,
            "Amount of the largest single credit.",
            money(credit["amount"]),
        ),
        "largest_debit_date": (
            "string",
            True,
            "Date of the largest single debit, ISO 8601 (YYYY-MM-DD).",
            str(debit["day"]),
        ),
        "transaction_count": ("integer", True, "Number of transactions listed.", len(rows)),
    }


def bank_render(f):
    has, cash, v = f["has"], f["money"], f["labels"]
    out = [f["bank"], f"Branch: {f['city']}", f"IFSC: {f['ifsc']}"]
    if has["micr"]:
        out.append(f"{['MICR', 'MICR Code', 'MICR No.'][v]}: {f['micr']}")
    out.append(f"Statement of Account from {slashed(f['start'])} to {slashed(f['end'])}")
    out.append(f"{['Account Holder', 'Name', 'Customer Name'][v]}: {f['holder']}")
    if has["joint"]:
        out.append(f"{['Joint Holder', 'Jointly with', 'Second Holder'][v]}: {f['joint']}")
    out.append(f"{['Account No.', 'A/c Number', 'Account Number'][v]}: {f['account']}")
    if has["cif"]:
        out.append(f"{['Customer ID', 'CIF No.', 'Cust ID'][v]}: {f['cif']}")
    if has["nominee"]:
        out.append(f"{['Nomination', 'Nominee', 'Nomination Status'][v]}: Registered")
    out.append("Date | Narration | Withdrawal | Deposit | Balance")
    out.append(f"{slashed(f['start'])} | Opening Balance | | | {cash(f['opening'])}")
    for r in f["rows"]:
        amount = cash(r["amount"])
        out.append(
            f"{slashed(r['day'])} | {r['text']} | {amount if r['sign'] < 0 else ''} | "
            f"{amount if r['sign'] > 0 else ''} | {cash(r['balance'])}"
        )
    out.append(f"Closing Balance: {cash(f['rows'][-1]['balance'])}")
    return "\n".join(out)


MOVED = ["total_units", "items_cancelled", "cancelled_value", "order_value", "highest_priced_item"]
DATES = ["initial_delivery_date", "final_delivery_date", "days_order_to_delivery"]
# family: facts, fields, render, question, fields always asked, {switch: (weight, labels moved)}
FAMILIES = {
    "invoice": (
        invoice_facts,
        invoice_fields,
        invoice_render,
        "Extract the requested fields from this GST invoice.",
        ["ship_to"],
        {
            "ship": (6, ["ship_to"]),
            "buyer_gstin": (2, ["buyer_gstin"]),
            "po": (2, ["po_number"]),
            "seller_phone": (2, ["seller_phone"]),
            "terms": (2, ["payment_terms"]),
            "due": (3, ["due_date", "credit_days"]),
            "eway": (1, ["eway_bill_number"]),
        },
    ),
    "email": (
        email_facts,
        email_fields,
        email_render,
        "What was finally agreed in this order thread?",
        ["total_units", "initial_delivery_date", "advance_percent", "items_cancelled"],
        {
            "revised": (4, DATES),
            "advance": (3, ["advance_percent"]),
            "old_po": (2, ["replaced_po_number"]),
            "quote": (1, ["quotation_ref"]),
            "qty": (3, ["total_units", "order_value"]),
            "cancel": (4, MOVED),
        },
    ),
    "call": (
        call_facts,
        call_fields,
        call_render,
        "Extract the details agreed on this phone call.",
        ["delivery_date", "days_until_delivery", "total_quantity", "advance_inr", "items_ordered"],
        {
            "relative": (5, []),
            "advance": (4, ["advance_percent", "advance_inr"]),
            "asked": (1, ["requested_date"]),
            "cancel": (3, ["items_ordered", "total_quantity", "order_value", "advance_inr"]),
        },
    ),
    "bank": (
        bank_facts,
        bank_fields,
        bank_render,
        "Read the statement and fill the requested fields.",
        ["micr_code", "net_change"],
        {
            "micr": (4, ["micr_code"]),
            "cif": (1, ["customer_id"]),
            "joint": (1, ["joint_holder"]),
            "nominee": (1, ["nomination"]),
        },
    ),
}


def build(family, f, keys, style):
    """One chat row. Key style, nesting and order come from the style seed shared by a pair."""
    _, fields, render, question, _, _ = FAMILIES[family]
    spec = fields(f)
    rng = random.Random(style)
    key = camel if rng.randrange(2) else str
    group = rng.choice(GROUPS)
    nested = rng.random() < 0.7
    top, inner = [], []
    for k in keys:
        kind, computed, text, value, *rest = spec[k]
        if kind == "object":
            schema = obj({key(n): leaf(d + NULL, "string") for n, (d, _) in rest[0].items()})
            schema = {**schema, "type": ["object", "null"], "description": text}
            top.append((key(k), schema, value and {key(n): x for n, (_, x) in value.items()}))
        elif computed and nested:
            inner.append((key(k), leaf(text + NULL, kind), value))
        else:
            top.append((key(k), leaf(text + NULL, kind), value))
    rng.shuffle(inner)
    if inner:
        figures = obj({k: s for k, s, _ in inner})
        top.append((key(group), figures, {k: v for k, _, v in inner}))
    rng.shuffle(top)
    schema = obj({k: s for k, s, _ in top})
    target = {k: v for k, _, v in top}
    Draft7Validator(schema).validate(target)
    chat = messages(render(f), question, schema)
    chat.append({"role": "assistant", "content": json.dumps(target, indent=2, ensure_ascii=False)})
    return chat, schema


def pairs(mix, seed):
    """Yield (rows, meta) for each pair. Verifies that only the switched labels moved."""
    rng = random.Random(seed)
    for family, count in mix:
        facts, fields, _, _, core, switches = FAMILIES[family]
        for i in range(count):
            f = facts(random.Random(rng.getrandbits(64)))
            names = list(switches)
            switch = rng.choices(names, [switches[k][0] for k in names])[0]
            moved = switches[switch][1]
            spec = fields(f)
            # Terms without a printed due date leave the number of credit days open.
            skip = {"credit_days"} if family == "invoice" else set()
            rest = [k for k in spec if k not in {*moved, *core, *skip}]
            extra = set(rng.sample(rest, rng.randint(3, 6)))
            keys = [k for k in spec if k in {*moved, *core, *extra}]
            first = rng.randrange(2)
            style = rng.getrandbits(32)
            built = []
            for side in range(2):
                g = {**f, "has": {**f["has"], switch: bool(first ^ side)}}
                built.append(build(family, g, keys, style))
            flat = [flatten_leaf_paths(json.loads(chat[2]["content"])) for chat, _ in built]
            changed = sorted(k for k in {*flat[0], *flat[1]} if flat[0].get(k) != flat[1].get(k))
            wanted = {camel(k) for k in moved} | set(moved)
            if any(not wanted & set(k.split(".")) for k in changed):
                raise ValueError(f"{family} {switch} moved {changed}")
            if bool(changed) != bool(moved) or built[0][0][1] == built[1][0][1]:
                raise ValueError(f"{family} {switch} did not separate the twins")
            name = f"e4n-{family}-{seed}-{i:03}"
            rows = [
                {
                    "id": f"{name}-{'ab'[side]}",
                    "pair": name,
                    "side": "ab"[side],
                    "family": family,
                    "kind": switch,
                    "present": bool(first ^ side),
                    "messages": chat,
                    "schema": schema,
                }
                for side, (chat, schema) in enumerate(built)
            ]
            yield rows, {"pair": name, "family": family, "switch": switch, "changed": changed}


TRAIN = [("invoice", 84), ("email", 72), ("call", 64), ("bank", 20)]
CHECK = [("invoice", 24), ("email", 24), ("call", 24), ("bank", 8)]
REPLAY = {"meeting": 36, "statement": 14, "invoice": 12, "payroll": 8, "order": 6, "call": 4}


def stage(twins, replay, seed):
    """Twins in pair order, with two earlier training rows after every three pairs."""
    focus = [json.loads(x) for x in (twins / "train.jsonl").read_text().splitlines()]
    groups = defaultdict(list)
    for line in replay.read_text().splitlines():
        row = json.loads(line)
        groups[row["family"]].append(row)
    rng = random.Random(seed)
    old = [r for family, n in REPLAY.items() for r in rng.sample(groups[family], n)]
    rng.shuffle(old)
    rows = []
    for i in range(0, len(focus), 6):
        rows += focus[i : i + 6] + [old.pop() for _ in range(2) if old]
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=950_001)
    parser.add_argument("--stage", type=Path, help="write the training mix to this file")
    parser.add_argument("--replay", type=Path, help="earlier synthetic training rows to mix in")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sidecar = {}
    for split, mix, seed in (("train", TRAIN, args.seed), ("check", CHECK, args.seed + 10_000)):
        rows, metas = [], []
        for pair, meta in pairs(mix, seed):
            rows += pair
            metas.append(meta)
        order = list(range(len(metas)))
        random.Random(seed).shuffle(order)
        rows = [r for i in order for r in rows[2 * i : 2 * i + 2]]
        sidecar[split] = [metas[i] for i in order]
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        (args.out / f"{split}.jsonl").write_text(text)
        chars = [len(r["messages"][1]["content"]) for r in rows]
        print(split, len(rows), "rows", sum(chars), "chars", max(chars), "max")
    (args.out / "pairs.json").write_text(json.dumps(sidecar, indent=1, ensure_ascii=False))
    if args.stage:
        rows = stage(args.out, args.replay, args.seed)
        args.stage.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(args.stage, len(rows), "rows", len(rows) / 8, "steps")


if __name__ == "__main__":
    main()
