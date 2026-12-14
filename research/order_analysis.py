"""Decision report relative to the second official submission, without reusing its public score as dev quality."""

import argparse
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from research.errors import errors, exact
from sys1.audit import description
from sys1.calibrate import break_even, scenarios
from sys1.effects import paired
from sys1.infer import read_predictions
from sys1.practice import panels
from sys1.vendor.evaluate import flatten_leaf_paths

ROOT = Path("runs")
PRIMARY = ROOT / "e2-scale9-dev-schema"


def proximity(counts, label, target, value):
    """Diagnostic only. Approximate totals do not earn an exact hit."""
    if type(value) not in (float, int) or type(target) not in (float, int) or not target:
        return
    truth = Decimal(str(target))
    absolute = abs(Decimal(str(value)) - truth)
    counts[f"{label}_numeric"] += 1
    for percent in (1, 10):
        counts[f"{label}_within_{percent}pct"] += int(absolute * 100 <= abs(truth) * percent)


def focus(folder):
    rows = panels()["dev"]
    base, trial = [read_predictions(path / "predictions.jsonl", rows) for path in (PRIMARY, folder)]
    counts = Counter()
    for row in rows:
        if row.family != "email":
            continue
        first, second = [p[row.id]["prediction"] for p in (base, trial)]
        before, after = errors(row.gold, first), errors(row.gold, second)
        for k, target in flatten_leaf_paths(row.gold).items():
            if not description(row, k).lower().startswith("value of the final order"):
                continue
            a, b = [flatten_leaf_paths(p).get(k) for p in (first, second)]
            proximity(counts, "base", target, a)
            proximity(counts, "trial", target, b)
            counts["requests"] += 1
            counts["strict_target_hit"] += int(k not in after)
            if before == {k}:
                counts["only_miss_baseline"] += 1
                counts["fixed_target"] += int(k not in after)
                counts["fixed_document"] += int(not after)
                counts["new_other_errors"] += int(bool(after - {k}))
                counts["changed_number"] += int(a != b)
    return counts


def comparison(folder):
    p = paired(PRIMARY, folder)
    full = exact(folder)
    output = {
        "baseline": PRIMARY.name,
        "candidate": folder.name,
        "strict": full["counts"],
        "one_error": full["single_error"],
        "final_order": focus(folder),
    }
    for panel in ("dev", "extension"):
        r = p[panel]
        output[panel] = {
            k: r[k]
            for k in (
                "n",
                "trial",
                "delta_95",
                "perfect_gained",
                "perfect_lost",
                "ref_mix_delta_95",
            )
        }
        output[panel]["family"] = r["proxy_contributions"]["quality_by_family"]
        output[panel]["computed"] = r["leaf_counts"]["computed"]
        output[panel]["email_operations"] = {
            key.split("/")[1].split(".")[0]: values
            for key, values in r["computations"].items()
            if key.startswith("email/")
        }
    base, trial = p["dev"]["base"], p["dev"]["trial"]
    output["practice_sensitivity"] = {
        "break_even": break_even(base, trial),
        "timing": scenarios(base, trial),
    }
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    print(json.dumps([comparison(ROOT / f"{name}-dev-schema") for name in args.names], indent=2))
