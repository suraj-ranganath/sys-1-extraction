"""Train short evidence-to-aggregate tasks and progressively remove the evidence request."""

import argparse
import json
import random
from pathlib import Path

from .curriculum import PRODUCTS, format_chat, leaf
from .documents import generate as background
from .documents import indian
from .synthetic import money, obj


def task(rng, family, size):
    fmt = rng.choice([indian, lambda p: f"{p / 100:,.2f}"])
    rows = []
    factors = []
    if family == "bank":
        bal = rng.randint(8000000, 96000000)
        rows.append(f"Opening balance {fmt(bal)}")
        rows.append("Date Details   Withdrawal   Deposit   Balance")
        direction = rng.choice([1, -1])
        layout = rng.choice(["ambiguous", "columns", "explicit"])
        chosen = set(rng.sample(range(size), rng.choice([1, 1, 2, 2, 3])))
        for i in range(size):
            if i in chosen:
                tag, sign = "UPI", direction
            else:
                tag, sign = rng.choice([("UPI", -direction), ("ATM WDL", -1), ("NEFT", 1)])
            amt = rng.randint(300, 880000)
            bal += amt * sign
            if i in chosen:
                factors.append(amt)
            value = fmt(amt)
            if layout == "columns":
                value = f"{value} | - |" if sign < 0 else f"- | {value} |"
            if layout == "explicit":
                value += " Cr" if sign > 0 else " Dr"
            rows.append(
                f"{1 + i:02d}/09/2026 {tag}/{rng.randrange(10**9, 10**10)} {value} {fmt(bal)}"
            )
        rows.append(f"Closing balance {fmt(bal)}")
        noun = "UPI credits" if direction > 0 else "UPI debits"
        support = ("closing", "End balance.", money(bal))
    elif family == "invoice":
        rates = rng.choices([5, 12, 18, 28], k=size)
        rows.append("INVOICE\nItem | Qty | Rate | Taxable | GST | Tax")
        total = 0
        target = rng.choice(["top", "small", "tax"])
        noun = {
            "top": "taxable values at the highest GST rate on this invoice",
            "small": "taxable amounts taxed at no more than 5 percent",
            "tax": "tax charges on items taxed at 18 percent",
        }[target]
        for item, rate in zip(rng.sample(PRODUCTS, size), rates, strict=True):
            q, p = rng.randint(1, 40), rng.randint(1000, 125000)
            base = q * p
            tax = (base * rate + 50) // 100
            total += tax
            rows.append(f"{item} | {q} | {fmt(p)} | {fmt(base)} | {rate}% | {fmt(tax)}")
            if (target == "top" and rate == max(rates)) or (target == "small" and rate <= 5):
                factors.append(base)
            if target == "tax" and rate == 18:
                factors.append(tax)
        cgst = total // 2
        rows += [f"CGST {fmt(cgst)}", f"SGST {fmt(total - cgst)}"]
        support = ("gst", "Total tax on the bill, before rounding.", money(total))
    else:
        names = rng.sample(PRODUCTS, size)
        original = [
            rng.choice([1, 2, 5, 10, 15, 24, 25, 40, 50, 100, 150, 200, rng.randint(1, 199)])
            for _ in names
        ]
        price = [rng.randrange(900, 380000) for _ in names]
        change = rng.randrange(size)
        keep = [i for i in range(size) if i == change or rng.random() > 0.14]
        quantities = original.copy()
        quantities[change] += rng.randint(1, 29)
        rows.append("From: sales\nSubject: Your enquiry\nWe can offer these prices:")
        rows.extend(
            f"{name} - {q} units @ Rs. {fmt(p)}"
            for name, q, p in zip(names, original, price, strict=True)
        )
        rows.append(f"\nFrom: buying\nPlease adjust {names[change]} to {quantities[change]} units.")
        for i in range(size):
            if i not in keep:
                rows.append(f"Withdraw the line for {names[i]} in full.")
        rows.append("\nFrom: sales\nThe following is the full and final order.")
        for j, i in enumerate(keep, 1):
            rows.append(f"{j}. {names[i]} - {quantities[i]} Nos @ Rs. {fmt(price[i])}")
        factors = [quantities[i] * 100 for i in keep]
        noun = "quantities of the remaining order lines at final confirmation"
        support = ("removed", "Number of items cancelled entirely.", size - len(keep))
    return "\n".join(rows), noun, factors, support


def example(rng, family, level, width):
    text, noun, terms, (key, desc, other) = task(rng, family, width)
    schema = {}
    target = {}
    if level == 2:
        schema["entries"] = {
            "type": "array",
            "description": f"List individual {noun} in document order. Use positive magnitudes.",
            "items": {"type": "number"},
        }
        target["entries"] = [money(v) for v in terms]
    if level or rng.random() < 0.45:
        schema["count"] = leaf("Number of " + noun + ".", "integer")
        target["count"] = len(terms)
    name = rng.choice(["combined", "result", "total", "aggregate"])
    schema[name] = leaf("Sum of " + noun + ". Give zero when no rows qualify.")
    target[name] = money(sum(terms))
    schema[key] = leaf(desc)
    target[key] = other
    return format_chat(text, "Extract the requested figures.", obj(schema), target)


def generate(steps, seed):
    rng = random.Random(seed)
    replay = background(steps, seed + 37)
    for step in range(steps):
        # Every batch has a broad, independent half and four targeted tasks.
        rows = [next(replay) for _ in range(8)]
        broad = [r for r in rows if r["family"] in ("meeting", "payroll", "call")]
        broad += rng.sample(
            [r for r in rows if r["family"] not in ("meeting", "payroll", "call")], 4 - len(broad)
        )
        for family in ("bank", "invoice", "order", rng.choice(["order", "invoice"])):
            level = 2 if step < steps // 3 else 1 if step < steps // 2 else 0
            width = rng.randint(3, 6) if family == "order" else rng.randint(4, 12 if level else 19)
            broad.append(
                {"family": family, "level": level, "messages": example(rng, family, level, width)}
            )
        for row in broad:
            ans = row["messages"][-1]
            if row["family"] != "meeting":
                ans["content"] = json.dumps(
                    json.loads(ans["content"]), ensure_ascii=False, separators=(",", ":")
                )
            yield row


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=128)
    p.add_argument("--seed", type=int, default=1241)
    args = p.parse_args()
    with args.output.open("x") as f:
        for row in generate(args.steps, args.seed):
            print(json.dumps(row, ensure_ascii=False), file=f)
