"""Synthetic pool for selective transfer. No practice records or predictions are read."""

import json
import random
import re
from decimal import Decimal

from .curriculum import invoice, purchase
from .synthetic import amount
from .vendor.evaluate import flatten_leaf_paths

FOCUS = {
    "email": ("discountwon", "cancelleditemsvalue", "totalunits", "daystodelivery"),
    "call": ("discountwon",),
    "invoice": ("gsttotal", "taxableattoprate", "lowratecount"),
}


def paise(text):
    return int(Decimal(text.replace(",", "")) * 100)


def rounded(match, split):
    tax, total = map(paise, match.groups())
    nearest = (total + 50) // 100 * 100
    label = (
        f"CGST {amount(tax // 2)}\nSGST {amount(tax - tax // 2)}"
        if split
        else f"IGST {amount(tax)}"
    )
    return f"{label}\nRound Off {amount(nearest - total)}\nAmount due {amount(nearest)}"


def pool(n=1280, seed=883):
    rng = random.Random(seed)
    for i in range(n):
        source = rng.getrandbits(64)
        case = random.Random(source)
        family = ["invoice", "email", "email", "invoice", "call"][i % 5]
        style, side = rng.getrandbits(64), rng.randrange(2)
        if family == "invoice":
            chat = invoice(case, style, rng.choice([5, 7, 9, 12, 16]), side)
            text, count = re.subn(
                r"IGST ([\d,.]+)\nAmount due ([\d,.]+)",
                lambda m, split=i % 2 == 0: rounded(m, split),
                chat[1]["content"],
            )
            if count != 1:
                raise ValueError("Missing footer")
            chat[1]["content"] = text
        else:
            chat = purchase(case, style, rng.choice([3, 4, 5, 6, 7]), side, call=family == "call")
        yield {"family": family, "case_seed": source, "messages": chat}


def focus(record):
    fields = flatten_leaf_paths(json.loads(record["messages"][-1]["content"]))
    return {
        p: y
        for p, y in fields.items()
        if p.lower().replace("_", "").endswith(FOCUS[record["family"]])
    }


def requests(rows):
    return [(r["case_seed"], r["messages"][:2]) for r in rows]
