"""Generate final purchase values from fresh synthetic negotiations plus pinned scale9 replay."""

import argparse
import hashlib
import json
import random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from sys1.curriculum import NAMES, PRODUCTS, TOWNS, leaf, package
from sys1.documents import indian
from sys1.synthetic import amount, money

REPLAY = "19407696c529f2037823d2245d5047bd680ef02028289b36650323f7e6f22603"
TOTAL = [
    "Order value in INR at the last agreed rates and quantities. Omit withdrawn lines.",
    "Total rupees payable for all items kept. Multiply the latest units by the settled price for each.",
    "Sum of the extended prices in the binding purchase order, excluding cancelled items.",
    "Net merchandise amount after quantity changes, rate revisions and removals, in rupees.",
    "Calculate the final order amount. Add quantity times unit cost across the accepted lines only.",
]
GOODS = PRODUCTS + [
    "Acoustic panel",
    "Antistatic cloth",
    "Printer ribbon",
    "Wool felt strips",
    "LED driver module",
    "Tooling sleeve",
    "Portable lift",
    "Radio rental",
    "Linseed oil",
    "Cast iron drain",
    "Postal labels",
    "Medical grade tape",
    "Food container",
    "Printed tote",
    "Bamboo pallet",
    "Flannel fabric",
]


def thread(seed, level, focus):
    r = random.Random(seed)
    n = r.choice([(1, 2), (2, 3), (3, 4, 5), (4, 5, 6, 7)][level])
    cancelled = r.random() < (0.25 if level == 0 else 0.55)
    count = n + int(cancelled)
    labels = r.sample(GOODS, count)
    removed = r.randrange(count) if cancelled else None
    kept = [i for i in range(count) if i != removed]
    multiplier = r.choice([1, 1, 2, 10, 100])
    qty = [
        r.choice([1, 2, 3, 4, 5, 10, 20, 25, 50, 100, 200, 500])
        if level < 2 or r.random() < 0.35
        else r.randrange(2, 450)
        for _ in labels
    ]
    rate = [
        r.randrange(58, 8450) * 100
        + (r.choice([0, 0, 25, 50, 75]) if level == 0 else r.randrange(100))
        for _ in labels
    ]
    if level == 0:
        qty[kept[0]] = multiplier
    revised = r.choice(kept)
    other = r.choice(kept)
    old_qty, quote = qty.copy(), rate.copy()
    decrease = r.randrange(30, max(50, rate[revised] // 5))
    rate[revised] -= decrease
    if r.random() < 0.75:
        qty[other] += r.choice([1, 3, 5, 10, 12, 25])
    changed = [i for i in kept if rate[i] != quote[i] or qty[i] != old_qty[i]]
    renego = r.random() < 0.6
    void = r.random() < 0.28
    po, prior = [f"{r.choice(['PO', 'WO', 'P'])}-{k}" for k in r.sample(range(10000, 99999), 2)]
    buyer, seller = r.sample(NAMES, 2)
    city = r.choice(TOWNS)
    order_date = date(2026, r.randrange(1, 11), r.randrange(1, 26))
    gap = r.choice([7, 10, 14, 20, 30, 42])
    delivery = order_date + timedelta(days=gap)
    render = r.choice([indian, amount, lambda x: f"{x / 100:.2f}"])
    symbol = r.choice(["₹", "INR ", "Rs "])

    def price(x):
        return symbol + render(x)

    def mail(who, offset, subject):
        stamp = order_date + timedelta(days=offset)
        return r.choice(
            [
                f"From: {who}\nDate: {stamp:%d %b %Y}\nSubject: {subject}\n",
                f"--- {stamp:%Y-%m-%d} | {who} | {subject} ---\n",
            ]
        )

    def lines(indices, quantities, rates):
        style = r.choice(
            ["{k}. {p} : {q} pcs at {v} each", "{p} | {q} | {v} per unit", "{q} x {p} @ {v}"]
        )
        return "\n".join(
            style.format(k=j, p=labels[i], q=quantities[i], v=price(rates[i]))
            for j, i in enumerate(indices, 1)
        )

    full = list(range(count))
    messages = [
        mail(seller, -3, "Updated quote")
        + r.choice(
            [
                "Our rates follow. All amounts exclude tax and transport.",
                "Please consider our offer. Valid for one week.",
            ]
        )
        + "\n"
        + lines(full, old_qty, quote),
        mail(buyer, 0, "Please process " + (prior if void else po))
        + f"Deliver to {city}. PO issued {order_date:%Y-%m-%d}.\n"
        + (lines(full, old_qty, quote) if level > 1 else "Use your quoted rates."),
    ]
    if renego:
        messages.append(
            mail(buyer, 1, "Budget review")
            + f"Can we do {price(rate[revised] - 15)} per {labels[revised]}?"
        )
        messages.append(
            mail(seller, 2, "Re: Budget review")
            + f"Cannot match that. We could meet at {price(rate[revised] + decrease // 2)}."
        )
    changes = [
        r.choice(
            [
                f"After review we have agreed {price(rate[revised])} per unit of {labels[revised]}.",
                f"Use our final negotiated rate of {price(rate[revised])} for {labels[revised]}.",
                f"{labels[revised]} is now {price(rate[revised])} each. That replaces our last offer.",
            ]
        )
    ]
    if cancelled:
        changes.append(f"Cancel the {labels[removed]} line entirely.")
    if qty[other] != old_qty[other]:
        changes.append(f"Raise {labels[other]} from {old_qty[other]} to {qty[other]} units.")
    if void:
        changes.append(f"Cancel all of {prior}. Replacement order is {po}.")
    r.shuffle(changes)
    messages.append(mail(buyer, 3, "Agreed amendments") + "\n".join(changes))
    final = (
        mail(seller, 4, f"Confirmed {po}")
        + f"Accepted as amended. Delivery to {city} on {delivery:%Y-%m-%d}."
    )
    if level == 0 or r.random() < 0.68:
        r.shuffle(kept)
        final += "\nOnly ship the following:\n" + lines(kept, qty, rate)
    else:
        final += " All other lines stay at their original quantities and rates."
    messages.append(final)
    if r.randrange(3) == 0:
        messages.reverse()

    values = [qty[i] * rate[i] for i in kept]
    total = sum(values)
    assert total == sum(q * p for q, p in zip(qty, rate, strict=True)) - (
        0 if removed is None else old_qty[removed] * quote[removed]
    )
    direct = {
        "valid_po": (leaf("Binding purchase reference.", "string"), po),
        "void_po": (
            leaf("PO withdrawn in full. Null for a line removal alone.", "string"),
            prior if void else None,
        ),
        "ship_to": (leaf("Destination town.", "string"), city),
        "due": (leaf("Confirmed delivery date, YYYY-MM-DD.", "string"), delivery.isoformat()),
    }
    fields = {
        "quantity_sum": (leaf("All final quantities added together."), sum(qty[i] for i in kept)),
        "discount_won": (
            leaf("Net unit rate reduction from first quote times final quantity."),
            money(decrease * qty[revised]),
        ),
        "removed_cost": (
            leaf("Original value removed by line cancellation, zero if none."),
            money(0 if removed is None else old_qty[removed] * quote[removed]),
        ),
        "n_changed": (
            leaf("Count active lines with a different rate or volume.", "integer"),
            len(changed),
        ),
        "lead_days": (leaf("Calendar days from initial order to delivery.", "integer"), gap),
        "priciest_item": (
            leaf("Remaining item with the highest unit rate.", "string"),
            labels[max(kept, key=lambda i: rate[i])],
        ),
        "retained": (leaf("Count final order lines.", "integer"), n),
    }
    if focus:
        direct = {}
        fields = {}
        if r.randrange(2) == 0:
            for j, i in enumerate(kept):
                fields[f"extended_{j + 1}"] = (
                    leaf(f"Final cost of all units of {labels[i]}."),
                    money(values[j]),
                )
    else:
        fields = dict(r.sample(list(fields.items()), 5))
    key = r.choice(
        [
            "final_value",
            "order_total",
            "net_amount",
            "settled_value",
            "confirmed_inr",
            "order_value",
        ]
    )
    fields[key] = (
        leaf(r.choice(TOTAL) + " Give a number without currency or grouping separators."),
        money(total),
    )
    chat = package(
        "\n\n".join(messages),
        r.choice(
            [
                "Read this thread and report the confirmed purchase.",
                "Extract the current order details after all correspondence.",
                "Use the final terms accepted by both parties.",
            ]
        ),
        direct,
        fields,
        r.getrandbits(64),
    )
    return {
        "family": "order_focus" if focus else "order_full",
        "level": level,
        "case_seed": seed,
        "messages": chat,
    }


def build(replay, steps=52, seed=8161):
    if hashlib.sha256(replay).hexdigest() != REPLAY:
        raise ValueError("Expected the pinned synthetic e3-real corpus")
    pool = [json.loads(line) for line in replay.splitlines()]
    r = random.Random(seed)
    r.shuffle(pool)
    for step in range(steps):
        pairs = []
        for focus, level in [(True, step % 3), (False, r.choice([1, 2])), (False, 3)]:
            pairs.append([thread(r.getrandbits(64), level, focus) for _ in range(2)])
        pairs.append([pool.pop(), pool.pop()])
        r.shuffle(pairs)
        for pair in pairs:
            yield from pair


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = list(build(Path("data/e3-real.jsonl").read_bytes()))
    with args.output.open("x") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=f)
    print(Counter(r["family"] for r in rows))
