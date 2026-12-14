"""Evaluation only. Render fresh purchase negotiations and score local Modal outputs."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from jsonschema import Draft7Validator

from .curriculum import format_chat, leaf
from .selective import outputs
from .synthetic import amount, money, obj

DEFAULT = Path("data/neon.json")
SLOTS = ["quote", "original", "po", "old_date", "drop", "deal", "rate", "final", "new_date", "city"]
FIELD = re.compile(r"\{([a-z_]+)\}")
PRODUCTS = (
    "Cable ties",
    "Tool bags",
    "Foam inserts",
    "Filter cartridges",
    "Label rolls",
    "Safety cones",
    "Shelf brackets",
    "Desk trays",
    "Hose clamps",
    "Flange bolts",
    "Plastic bins",
    "Bearing kits",
    "Junction boxes",
    "Canvas covers",
    "Steel clips",
)
CITIES = ("Pune", "Kochi", "Jaipur", "Lucknow", "Nagpur", "Vadodara", "Coimbatore", "Bhopal")
DIRECT = {
    "active_po": leaf("ID of the purchase order that remains in force.", "string"),
    "superseded_po": leaf(
        "ID of a previous purchase order cancelled or replaced in full. Use null if none.",
        "string",
    ),
    "delivery_city": leaf("Final delivery city only.", "string"),
    "original_delivery_date": leaf("Initially requested delivery date as YYYY-MM-DD.", "string"),
    "final_delivery_date": leaf("Last confirmed delivery date as YYYY-MM-DD.", "string"),
    "advance_percent": leaf("Advance payment percentage explicitly agreed, or null if absent."),
}
CALCS = {
    "final_units": leaf("Sum the quantities of all items in the final order.", "integer"),
    "final_value": leaf("Final goods value in INR, summing quantity times agreed unit price."),
    "savings": leaf("INR saved on retained quantities from negotiated unit price cuts alone."),
    "removed_line_value": leaf(
        "Quoted quantity times quoted unit price of withdrawn goods in INR."
    ),
}
SCHEMA = obj({**DIRECT, "computed_figures": obj(CALCS)})
QUESTION = "Reconcile the buyer and seller messages and calculate the final order figures."


def templates(path):
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(rows, list) or len(rows) != 8 or not all(isinstance(t, str) for t in rows):
        raise ValueError("Expected an array of eight template strings")
    if len({t.strip() for t in rows}) != 8:
        raise ValueError("Duplicate templates")
    for i, t in enumerate(rows, 1):
        if Counter(FIELD.findall(t)) != Counter(SLOTS) or re.search(r"[{}]", FIELD.sub("", t)):
            raise ValueError(f"Template {i} must contain each exact placeholder once and no others")
    return rows


def example(template, layout, slot):
    # Two cases per difficulty in each layout. Independent facts and identical schema.
    seed = 7319000 + 6 * layout + slot
    rng = random.Random(seed)
    level = slot // 2
    n = 2 + slot
    names = rng.sample(PRODUCTS, n)
    drop, deal = rng.sample(range(n), 2)
    kept = [i for i in range(n) if i != drop]
    qty = [rng.choice((2, 5, 10, 20, 50)) if level < 2 else rng.randint(11, 193) for _ in names]
    tick = (100, 25, 1)[level]
    rates = [rng.randint(75 * 100 // tick, 2800 * 100 // tick) * tick for _ in names]
    cut = rng.randint(1, rates[deal] // (4 * tick)) * tick
    final = rates.copy()
    final[deal] -= cut
    if slot % 2:
        rng.shuffle(kept)
    old = date(2027, 1, 1) + timedelta(days=rng.randrange(320))
    new = old + timedelta(days=rng.choice((3, 7, 10, 14, 21)))
    style = ("%Y-%m-%d", "%d %b %Y")[slot % 2]

    def listing(indices, prices):
        return "\n".join(
            f"{names[i]} | {qty[i]} units | INR {amount(prices[i])} each" for i in indices
        )

    fields = {
        "quote": f"QT-{rng.randrange(10000, 99999)}",
        "original": listing(range(n), rates),
        "po": f"PO-{rng.randrange(10000, 99999)}",
        "old_date": old.strftime(style),
        "drop": names[drop],
        "deal": names[deal],
        "rate": amount(final[deal]),
        "final": listing(kept, final),
        "new_date": new.strftime(style),
        "city": CITIES[(layout + slot) % len(CITIES)],
    }
    context = FIELD.sub(lambda m: fields[m[1]], template)
    gold = {
        "active_po": fields["po"],
        "superseded_po": None,
        "delivery_city": fields["city"],
        "original_delivery_date": old.isoformat(),
        "final_delivery_date": new.isoformat(),
        "advance_percent": None,
        "computed_figures": {
            "final_units": sum(qty[i] for i in kept),
            "final_value": money(sum(qty[i] * final[i] for i in kept)),
            "savings": money(qty[deal] * cut),
            "removed_line_value": money(qty[drop] * rates[drop]),
        },
    }
    return {
        "family": "email",
        "layout": f"layout-{layout + 1}",
        "difficulty": ("easy", "medium", "hard")[level],
        "case_seed": seed,
        "messages": format_chat(context, QUESTION, SCHEMA, gold),
    }


def probe(path=DEFAULT):
    """Yield only synthetic evaluation rows. mining.requests strips the local labels."""
    layouts = templates(path)
    for slot in range(6):
        for layout, template in enumerate(layouts):
            yield example(template, layout, slot)


def evaluate(folder, checkpoint=None, path=DEFAULT):
    """Credit a field only in a valid response. Include invalid records in every denominator."""
    folder = Path(folder)
    meta = json.loads((folder / "config.json").read_text())
    records = list(probe(path))
    if meta.get("source") != "layout" or meta.get("n") != len(records):
        raise ValueError("Expected the full layout probe")
    checkpoint = checkpoint or meta["checkpoint"]
    data = outputs(folder, records, checkpoint)
    validator = Draft7Validator(SCHEMA)
    total = Counter()
    layouts, levels = defaultdict(Counter), defaultdict(Counter)
    hits = Counter()
    for row in records:
        prediction, finish, tokens = data[row["case_seed"]]
        target = json.loads(row["messages"][-1]["content"])
        valid = validator.is_valid(prediction)
        candidate = prediction if valid else {}
        direct = {k: int(valid and candidate[k] == target[k]) for k in DIRECT}
        calc = {
            k: int(valid and candidate["computed_figures"][k] == target["computed_figures"][k])
            for k in CALCS
        }
        hits.update(direct)
        hits.update(calc)
        stats = Counter(
            records=1,
            valid=int(valid),
            truncated=int(finish == "length"),
            tokens=tokens,
            direct_hits=sum(direct.values()),
            direct_total=len(direct),
            calculated_hits=sum(calc.values()),
            calculated_total=len(calc),
            all_correct=int(valid and candidate == target),
        )
        for group in (total, layouts[row["layout"]], levels[row["difficulty"]]):
            group.update(stats)
    return {
        "checkpoint": checkpoint,
        "requests_sha256": meta["sha256"],
        "total": dict(total),
        "field_hits": dict(hits),
        "by_difficulty": dict(levels),
        "by_layout": dict(layouts),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="runs/NAME from modal_mine.py --source layout")
    parser.add_argument("checkpoint", nargs="?", help="Optionally verify the expected checkpoint")
    parser.add_argument("--templates", type=Path, default=DEFAULT)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder, args.checkpoint, args.templates), indent=2))


if __name__ == "__main__":
    main()
