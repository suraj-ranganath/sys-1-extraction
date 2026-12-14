"""Offline statement probe. Independent of the model, score and submission path."""

import calendar
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime

from .audit import computed, description
from .practice import panels
from .vendor.evaluate import flatten_leaf_paths

MONEY = re.compile(r"(?<![\w.])\d[\d,.]*\.\d{1,2}(?![\d.])")
DATE = r"\d{2}(?:/\d{2}/\d{4}| [A-Za-z]{3}(?: \d{4})?)"
ROW = re.compile(rf"^({DATE})\s+([A-Z]+|\d+/)", re.MULTILINE)


def amounts(text):
    for token in MONEY.findall(text):
        rupees, paise = token.rsplit(".", 1)
        yield int(re.sub(r"\D", "", rupees)) * 100 + int(paise.ljust(2, "0"))


def day(s, year):
    if "/" in s:
        return datetime.strptime(s, "%d/%m/%Y").date()
    if len(s.split()) == 2:
        s += f" {year}"
    return datetime.strptime(s, "%d %b %Y").date()


@dataclass(frozen=True)
class Observation:
    when: date
    channel: str
    values: tuple[int, ...]


@dataclass(frozen=True)
class Summary:
    start: date
    opening: int
    debits: int
    credits: int
    closing: int

    def checks(self, balances):
        diff = [b - a for a, b in zip((self.opening, *balances), balances, strict=False)]
        return (
            bool(balances)
            and balances[-1] == self.closing
            and (
                sum(v for v in diff if v > 0) == self.credits
                and sum(-v for v in diff if v < 0) == self.debits
            )
        )


def extract(text):
    body, footer = text.split("STATEMENT SUMMARY", 1)
    period = re.search(rf"From\s*:\s*({DATE})", body)
    if not period:
        raise ValueError("Missing period")
    start = day(period[1], None)
    summary = Summary(start, *amounts(footer))
    # OCR can drop part of the year, or the last letter of a month abbreviation.
    body = re.sub(r"(?m)^(\d{2})\. (?=[A-Z][a-z])", r"\1 ", body)
    body = re.sub(r"(?m)^(\d{2}/\d{2}/)\d{3}(?=\s)", rf"\g<1>{start.year}", body)
    for month in list(calendar.month_abbr)[1:]:
        if sum(m.startswith(month[:2]) for m in calendar.month_abbr) == 1:
            body = re.sub(rf"(?m)^(\d{{2}} ){month[:2]}(?=\s)", rf"\g<1>{month}", body)
    matches = list(ROW.finditer(body))
    rows = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        when = day(m[1], start.year)
        if when < start and len(m[1].split()) == 2:
            when = when.replace(year=start.year + 1)
        rows.append(Observation(when, m[2], tuple(amounts(body[m.end() : end]))))
    return summary, rows


def reconcile(summary, rows, width=16):
    """A beam over running balances. Rank paths by OCR edits, then validate totals."""
    # A date is an anchor, not a guaranteed boundary. Tokens can drift into a neighbor.
    stream = tuple(v for row in rows for v in row.values)
    states = {(0, summary.opening): (0, ())}
    anchor = 0
    for row in rows:
        anchor += len(row.values)
        nxt = {}
        for (pos, prev), (cost, path) in states.items():
            for end in range(pos, min(pos + 4, len(stream)) + 1):
                values = stream[pos:end]
                drift = abs(anchor - end)
                if drift > 3:
                    continue
                options = set(values)
                for token in values:
                    options.update((prev - token, prev + token))
                if not options:
                    options.add(prev)
                for balance in options:
                    change = abs(balance - prev)
                    support = balance in values
                    paired = (
                        support
                        and change in values
                        and (balance != change or values.count(change) > 1)
                    )
                    penalty = 0 if paired else 4 if support else 5
                    if values and balance != values[-1]:
                        penalty += 1
                    if not change:
                        penalty += 3
                    score = cost + penalty + drift + abs(len(values) - 2)
                    key = (end, balance)
                    if key not in nxt or score < nxt[key][0]:
                        nxt[key] = (score, (*path, balance))
        if not nxt:
            raise ValueError("Cannot align the amount stream to the dated rows")
        states = dict(sorted(nxt.items(), key=lambda kv: kv[1][0])[:width])
    ranked = sorted(
        ((cost + len(stream) - pos, path) for (pos, _), (cost, path) in states.items()),
        key=lambda entry: (not summary.checks(entry[1]), entry[0]),
    )
    return ranked[0][1]


def answers(summary, rows, balances):
    prev = summary.opening
    tx = []
    for r, b in zip(rows, balances, strict=True):
        tx.append((r.when, r.channel, b - prev, b))
        prev = b
    if not tx:
        return {}
    nadir = min(tx, key=lambda t: t[3])
    month = summary.start.month
    return {
        "Number of debits": sum(d <= -500000 for _, _, d, _ in tx),
        "Number of transactions": sum(abs(d) >= 1000000 for _, _, d, _ in tx),
        "Closing balance minus": (summary.closing - summary.opening) / 100,
        "Amount of the single largest credit": max(0, max(t[2] for t in tx)) / 100,
        "Lowest running balance": nadir[3] / 100,
        "Date of the transaction after": nadir[0].isoformat(),
        "Date of the single largest debit": min(tx, key=lambda t: t[2])[0].isoformat(),
        "Sum of all ATM": sum(-d for _, c, d, _ in tx if d < 0 and c == "ATM") / 100,
        "Sum of all UPI": sum(-d for _, c, d, _ in tx if d < 0 and c == "UPI") / 100,
        "Sum of all debits that": sum(-d for _, c, d, _ in tx if d < 0 and c != "UPI") / 100,
        "Sum of SMS": sum(-d for _, c, d, _ in tx if d < 0 and c == "SMS") / 100,
        "Sum of debits dated": sum(-d for dt, _, d, _ in tx if dt.month == month and d < 0) / 100,
        "Sum of credits dated": sum(d for dt, _, d, _ in tx if dt.month == month % 12 + 1 and d > 0)
        / 100,
    }


def probe():
    results = {}
    examples = [r for r in panels()["dev"] if r.family == "statement"]
    for method in ("last_token", "beam"):
        correct = Counter()
        counts = Counter()
        verified = 0
        perfect = 0
        for ex in examples:
            summary, rows = extract(ex.context)
            if method == "beam":
                balances = reconcile(summary, rows)
            else:
                balances = [r.values[-1] if r.values else 0 for r in rows]
            verified += int(summary.checks(balances))
            operations = answers(summary, rows, balances)
            all_right = True
            for p, target in flatten_leaf_paths(ex.gold).items():
                if not computed(p):
                    continue
                label = description(ex, p)
                op = next(k for k in operations if label.startswith(k))
                counts[op] += 1
                match = operations[op] == target
                correct[op] += int(match)
                all_right &= match
            perfect += int(all_right)
        results[method] = {
            "documents": len(examples),
            "totals_verified": verified,
            "all_computations_correct": perfect,
            "hits": correct.total(),
            "fields": counts.total(),
            "by_operation": {k: [correct[k], counts[k]] for k in sorted(counts)},
        }
    return results


if __name__ == "__main__":
    print(json.dumps(probe(), indent=2))
