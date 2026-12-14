"""Paired synthetic layout stress test. Never a training data source."""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from jsonschema import Draft7Validator

from .curriculum import format_chat, leaf
from .selective import outputs
from .synthetic import amount, money, obj


def wage(r, multi):
    badge = f"EX-{r.randrange(10000, 99999)}"
    branch = r.choice(["Bhilai", "Navi Mumbai", "Kota", "Gwalior", "Shimla", "Alwar"])
    pan = f"GRP{r.randrange(100, 999)}" if r.randrange(2) else None
    days = r.choice([25, 26, 30, 31])
    unpaid = r.randrange(6)
    quantum = r.choice([1, 25, 100, 100])

    def draw(low, high):
        return quantum * r.randint(100 * low // quantum, 100 * high // quantum)

    gross_heads = [
        "Fixed wage",
        "House rent",
        "Uniform allowance",
        "Dearness",
        "Shift premium",
        "Retroactive pay",
    ]
    debit_heads = ["Retirement fund", "Income tax", "Municipal tax", "Credit society", "Welfare"]
    cr = [
        draw(25000, 78000),
        draw(3000, 14200),
        draw(160, 900),
        draw(1100, 7600),
        r.choice([0, draw(220, 3199)]),
        r.choice([0, draw(310, 2899)]),
    ]
    dr = [
        draw(1090, 4300),
        draw(600, 10300),
        r.choice([0, 18000, 22000]),
        draw(200, 3900),
        r.choice([0, 5000]),
    ]
    text = [
        "PAY DISTRIBUTION NOTE   Cost centre W5   Aug 2026",
        f"Personnel ticket {badge}    Duty station {branch}",
        f"Month norm {days} days   Unpaid absences {unpaid} days   PL left {r.randrange(12)}",
    ]
    if pan:
        text.append(f"Pay group {pan}")
    text += ["Amounts in rupees. M = August posting / C = cumulative to August"]
    pairs = [("PLUS", k, v) for k, v in zip(gross_heads, cr, strict=True)]
    pairs += [("LESS", k, v) for k, v in zip(debit_heads, dr, strict=True)]
    r.shuffle(pairs)
    for side, name, cur in pairs:
        accum = cur + draw(1500, 56000)
        if multi:
            text.append(f"{side} / {name:<20}    C {amount(accum)}    M {amount(cur)}")
        else:
            text.append(f"{name:<20}    {side}    M {amount(cur)}    C {amount(accum)}")
    g, d = sum(cr), sum(dr)
    if multi:
        text += [
            f"Totals for August   plus {amount(g)}   less {amount(d)}",
            f"Credit instruction INR {amount(g - d)}",
            f"Employee stub    Transfer {amount(g - d)}",
        ]
    text += [f"Organisation only: fund match {amount(draw(1900, 4400))}"]
    return (
        text,
        {
            "ticket": ("Personnel identifier with prefix.", badge),
            "station": ("City of posting.", branch),
            "group": ("Pay group identifier, null when not printed.", pan),
        },
        {
            "daysDue": ("Month norm less unpaid absences.", days - unpaid),
            "allCredits": ("Sum August earnings.", money(g)),
            "allRecoveries": ("Total withheld from the employee in August.", money(d)),
            "netWage": ("August salary after employee recoveries.", money(g - d)),
            "taxBurden": ("August income tax and municipal tax together.", money(dr[1] + dr[2])),
            "variable": (
                "Sum shift premium and retroactive pay in the month.",
                money(cr[4] + cr[5]),
            ),
            "allowanceTotal": (
                "Combined house rent, uniform allowance and dearness in August.",
                money(sum(cr[1:4])),
            ),
            "deductionTypes": ("Count positive August LESS entries.", sum(x > 0 for x in dr)),
        },
    )


def sale(r, multi):
    number = f"SB/{r.randrange(1000, 9999)}"
    who = r.choice(["Horizon Automatics", "Mayur Paper Works", "Dawn Suppliers", "Kamla Sales"])
    ref = f"WH-{r.randrange(1000, 9999)}" if r.randrange(2) else None
    issued = date(2025, 1, 1) + timedelta(days=r.randrange(300))
    gap = r.randint(5, 60)
    text = [
        f"Packing & billing advice   Seller {who}    Bill ID {number}",
        f"Bill date {issued:%d %b %Y}   Settle by {issued + timedelta(days=gap):%d %b %Y}",
    ]
    if ref:
        text.append(f"Warehouse slip {ref}")
    text.append("SKU    Units   List price   Discount INR   Assessable INR   GST slab   GST INR")
    vals, discounts, rates, taxes = [], [], [], []
    n = 9 if multi else 5
    for i in range(n):
        qty = r.choice([2, 5, 10, 20, 25, 80])
        price = r.randint(10420, 129500)
        deduction = r.choice([0, 0, 0, r.randint(20, 6800)])
        net = price * qty - deduction
        pct = r.choice([0, 5, 12, 18, 28])
        tax = (net * pct + 50) // 100
        text.append(
            f"S{100 + i}    {qty}    {amount(price)}    {amount(deduction)}    {amount(net)}    {pct}%    {amount(tax)}"
        )
        vals.append(net)
        discounts.append(deduction)
        rates.append(pct)
        taxes.append(tax)
    text += [
        f"Goods INR {amount(sum(vals))}   Integrated tax {amount(sum(taxes))}",
        f"Demand INR {amount(sum(vals) + sum(taxes))}",
    ]
    if multi:
        text.append("Tax register duplicate    Slab   Assessable   Tax")
        for p in sorted(set(rates)):
            text.append(
                f"{p}%    {amount(sum(v for v, k in zip(vals, rates, strict=True) if k == p))}    {amount(sum(v for v, k in zip(taxes, rates, strict=True) if k == p))}"
            )
    return (
        text,
        {
            "salesBill": ("Bill reference.", number),
            "supplier": ("Seller's name.", who),
            "slipCode": ("Warehouse slip code, null when absent.", ref),
        },
        {
            "term": ("Calendar days from billing to settlement deadline.", gap),
            "deducted": ("Total discounts on all goods.", money(sum(discounts))),
            "baseFloor": ("Smallest item assessable amount.", money(min(vals))),
            "numberLarge": (
                "Count items with assessable amount at least 10000 rupees.",
                sum(x >= 1000000 for x in vals),
            ),
            "concessional": (
                "Assessable value across 0 and 5 percent slabs, zero if absent.",
                money(sum(v for v, p in zip(vals, rates, strict=True) if p <= 5)),
            ),
            "maximumBand": (
                "Assessable value in the highest GST slab in this bill.",
                money(sum(v for v, p in zip(vals, rates, strict=True) if p == max(rates))),
            ),
            "eighteen": (
                "Tax at the 18 percent slab only. Use zero if absent.",
                money(sum(v for v, p in zip(taxes, rates, strict=True) if p == 18)),
            ),
            "billGST": ("Total goods and services tax.", money(sum(taxes))),
        },
    )


def probe():
    for pair in range(48):
        rng = random.Random(690105 + pair)
        family, make = ("wage", wage) if pair % 2 else ("sale", sale)
        lines, direct, measures = make(rng, (pair // 2) % 2)
        specs = {k: leaf(s, "string") for k, (s, _) in direct.items()}
        specs["metrics"] = obj({k: leaf(s) for k, (s, _) in measures.items()})
        target = {k: v for k, (_, v) in direct.items()}
        target["metrics"] = {k: v for k, (_, v) in measures.items()}
        clean = "\n".join(lines)
        noisy = re.sub(
            r" {2,}", lambda _, rng=rng: rng.choice(["\n", "\n", "  ", "\t", "\n\n"]), clean
        )
        for variant, text in enumerate([clean, noisy]):
            yield {
                "case_seed": 921000 + pair * 2 + variant,
                "pair": pair,
                "family": family,
                "variant": ["clean", "wrapped"][variant],
                "messages": format_chat(
                    text, "Read the statement and provide the requested values.", obj(specs), target
                ),
                "schema": obj(specs),
            }


def evaluate(folder, rows):
    meta = json.loads((folder / "config.json").read_text())
    if (meta.get("source"), meta.get("requested_gpu"), meta.get("n")) != (
        "e3-transfer",
        "RTX-PRO-6000",
        len(rows),
    ):
        raise ValueError("Unexpected transfer panel or worker")
    preds = outputs(folder, rows, meta["checkpoint"])
    counts = defaultdict(Counter)
    pairs = defaultdict(dict)
    for row in rows:
        value, finish, _ = preds[row["case_seed"]]
        target = json.loads(row["messages"][-1]["content"])
        valid = Draft7Validator(row["schema"]).is_valid(value)
        correct = {k for k, v in target["metrics"].items() if valid and value["metrics"][k] == v}
        direct = sum(valid and value[k] == v for k, v in target.items() if k != "metrics")
        family = row["family"]
        variant = row["variant"]
        counts[f"{family}/{variant}"].update(
            records=1,
            valid=int(valid),
            truncated=int(finish == "length"),
            exact=int(valid and value == target),
            direct_hits=direct,
            direct_total=len(target) - 1,
            calculated_hits=len(correct),
            calculated_total=len(target["metrics"]),
        )
        pairs[family].setdefault(row["pair"], {})[variant] = correct
    robust = {}
    for family, docs in pairs.items():
        robust[family] = {k: v["clean"] & v["wrapped"] for k, v in docs.items()}
        counts[f"{family}/both"] = Counter(
            documents=len(docs),
            calculated_total=8 * len(docs),
            calculated_hits=sum(map(len, robust[family].values())),
        )
    return meta, dict(counts), robust


def compare(parent, candidate):
    rows = list(probe())
    base, left, a = evaluate(Path(parent), rows)
    trial, right, b = evaluate(Path(candidate), rows)
    if not base.get("worker_sha256") or base["worker_sha256"] != trial.get("worker_sha256"):
        raise ValueError("Mismatched worker")
    paired = {}
    rng = np.random.default_rng(21)
    for family, docs in a.items():
        gained = [len(b[family][k] - v) for k, v in docs.items()]
        lost = [len(v - b[family][k]) for k, v in docs.items()]
        delta = np.array(gained) - np.array(lost)
        draws = rng.choice(delta, size=(3000, len(delta))).mean(axis=1) * 100 / 8
        paired[family] = {
            "gained": sum(gained),
            "lost": sum(lost),
            "delta_pp": round(float(delta.mean() * 100 / 8), 3),
            "interval95_pp": np.percentile(draws, [2.5, 97.5]).round(3).tolist(),
        }
    return {
        "base": base,
        "trial": trial,
        "base_counts": left,
        "trial_counts": right,
        "correct_both_change": paired,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parent", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.parent, args.candidate), indent=2))
