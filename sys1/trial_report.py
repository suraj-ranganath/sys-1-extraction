"""Summarize complete runs, saving aggregate diagnostics and training provenance."""

import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from jsonschema import Draft7Validator

from .effects import paired
from .paycheck import evaluate
from .payroll import probe
from .selective import outputs
from .vendor.evaluate import flatten_leaf_paths

RUNS = Path("runs")
TRAINED = ("e3-footer", "e3-twins", "e3-control", "e3-correct", "e3-long9-r2", "e3-slip9-r1")
PRACTICE = {
    "e3-footer": "e3-footer",
    "e2-9b": "e2-9b",
    "e2-control": "e3-control",
    "e2-twins": "e3-twins",
    "scale9": "scale9",
    "e2-scale9": "e2-scale9",
    "e3-correct-fp8": "e3-correct-fp8",
    "e3-long9-r2-fp8": "e3-long9-r2-fp8",
    "e3-slip9-r1-fp8": "e3-slip9-r1-fp8",
}
PARENTS = {
    "e2-twins": "e2-control",
    "e3-correct-fp8": "e2-scale9",
    "e3-long9-r2-fp8": "e2-scale9",
    "e3-slip9-r1-fp8": "e2-scale9",
}


def trained(name):
    folder = RUNS / name
    trial = json.loads((folder / "trial.json").read_text())
    losses = trial["losses"]
    if len(losses) != trial["steps"] or trial["run"] != name:
        raise ValueError("Bad training provenance")
    trial["step_mean_losses"] = {
        k: round(mean(v), 6)
        for k, v in (("first8", losses[:8]), ("last8", losses[-8:]), ("all", losses))
    }
    return trial


def completed(name, count):
    p = RUNS / name / "predictions.jsonl"
    if not p.exists():
        return False
    actual = len(p.read_text().splitlines())
    if actual > count:
        raise ValueError("Unexpected number of results")
    return actual == count


def comparison(left, right):
    results = paired(RUNS / left, RUNS / right)
    report = {}
    for panel in ("dev", "extension", "screen"):
        if panel not in results:
            continue
        part = results[panel]
        report[panel] = {
            "metrics": part["trial"],
            "delta_proxy_95": part["delta_95"]["event_proxy"],
            "delta_quality_95": part["delta_95"]["quality"],
            "delta_leaf_value_95": part["delta_95"]["leaf_value_em"],
            "reference_mix_delta_95": part["ref_mix_delta_95"],
            "unprinted_numeric_ge100": part["computed_by_visibility"]["absent_ge100"],
            "computed_by_family": {
                k.split("/")[0]: v["trial"]
                for k, v in part["leaf_counts"].items()
                if k.endswith("/computed")
            },
            "family_proxy_points": part["proxy_contributions"]["quality_by_family"],
            "metric_proxy_points": part["proxy_contributions"]["quality_by_metric"],
            "speed_points": part["proxy_contributions"]["speed"],
            "perfect_gained": part["perfect_gained"],
            "perfect_lost": part["perfect_lost"],
            "hits": {k: part["leaf_counts"][k]["trial"] for k in ("computed", "direct", "meeting")},
        }
    return report


def payroll_diff(parent, candidate):
    """Bootstrap document pairs within each synthetic layout and credit only valid responses."""
    records = list(probe())
    results = []
    for folder in (parent, candidate):
        meta = json.loads((folder / "config.json").read_text())
        if meta.get("requested_gpu") != "RTX-PRO-6000" or meta["source"] != "probe":
            raise ValueError("Mismatched synthetic conditions")
        results.append(outputs(folder, records, meta["checkpoint"]))
    by_layout = defaultdict(list)
    totals = Counter()
    changes = Counter()
    for row in records:
        messages = row["messages"]
        schema = json.loads(
            messages[1]["content"].split("matching this schema:\n")[1].split("\n\nReturn ONLY")[0]
        )
        gold = flatten_leaf_paths(json.loads(messages[2]["content"]))
        pair = []
        for data in results:
            obj = data[row["case_seed"]][0]
            pair.append(flatten_leaf_paths(obj) if Draft7Validator(schema).is_valid(obj) else {})
        counts = Counter()
        for key, value in gold.items():
            path = key.lower().replace("_", "")
            if not path.startswith(("analysis", "computedfigures")):
                continue
            left, right = [key in t and t[key] == value for t in pair]
            counts["gains"] += int(right and not left)
            counts["losses"] += int(left and not right)
            counts["n"] += 1
            field = path.removeprefix("analysis").removeprefix("computedfigures").lstrip(".")
            changes[field] += int(right) - int(left)
        totals.update(counts)
        by_layout[row["layout"]].append((counts["gains"] - counts["losses"]) / counts["n"])
    rng = np.random.default_rng(21)
    samples = np.concatenate([rng.choice(x, (3000, len(x))) for x in by_layout.values()], axis=1)
    delta = 100 * (totals["gains"] - totals["losses"]) / totals["n"]
    return dict(
        totals,
        delta_pp=round(delta, 3),
        interval95_pp=np.percentile(100 * samples.mean(axis=1), [2.5, 97.5]).round(3).tolist(),
        net_hits_by_field=changes,
    )


def main():
    traces = {}
    summaries = {}
    for key in TRAINED:
        if not (RUNS / key / "trial.json").exists():
            continue
        traces[key] = trained(key)
        q = RUNS / (key + "-fp8") / "conversion.json"
        if q.exists():
            traces[key + "-fp8"] = json.loads(q.read_text())
    for key, checkpoint in PRACTICE.items():
        for suffix, n in [("-dev-schema", 98), ("-plain", 32)]:
            name = key + suffix
            if not completed(name, n):
                continue
            model = json.loads((RUNS / name / "config.json").read_text())["settings"]["revision"]
            if model != checkpoint:
                raise ValueError(f"Wrong model in {name}")
            summaries[name] = comparison("arith-v2-iid" + suffix, name)
            if key in PARENTS and completed(PARENTS[key] + suffix, n):
                base = PARENTS[key] + suffix
                summaries[name + " vs " + base] = comparison(base, name)
    payroll = {}
    paired_pay = {}
    reference = RUNS / "rtx-pay-e2-scale9"
    for folder in sorted([*RUNS.glob("e3-*-pay"), RUNS / "pay-base", RUNS / "rtx-pay-e2-scale9"]):
        outputs = folder / "outputs.jsonl"
        if not outputs.exists() or len(outputs.read_text().splitlines()) != 48:
            continue
        meta = json.loads((folder / "config.json").read_text())
        name = meta["checkpoint"]
        # The original synthetic probe was H100 only, before the GPU override was added.
        gpu = meta.get("requested_gpu", "H100")
        payroll.setdefault(gpu, {})[name] = evaluate(folder, name)
        if gpu == "RTX-PRO-6000" and folder != reference and (reference / "outputs.jsonl").exists():
            paired_pay[name] = payroll_diff(reference, folder)
    for file, data in [
        (
            "scores",
            {
                "vs_arith_or_named_parent": summaries,
                "payroll": payroll,
                "payroll_vs_e2_scale9": paired_pay,
            },
        ),
        ("training", traces),
    ]:
        dest = Path("experiments") / f"e3-{file}.json"
        dest.write_text(json.dumps(data, indent=2) + "\n")
    print("complete practice comparisons", list(summaries))
    print("complete payroll probes", list(payroll))
    print("training reports", list(traces))


if __name__ == "__main__":
    main()
