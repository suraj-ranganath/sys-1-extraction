"""Build a comparable shortlist from completed serial schema evaluations."""

import argparse
import json
from pathlib import Path

from .calibrate import BASE, break_even, scenarios
from .effects import paired


def candidate(folder, base=BASE):
    data = paired(base, folder)
    full = data["dev"]
    source, target = full["base"], full["trial"]
    leaves = full["leaf_counts"]
    summary = json.loads((folder / "config.json").read_text())["settings"]
    if summary["mode"] != "schema" or full["n"] != 98:
        raise ValueError("Expected a complete frozen development run")
    result = {
        "run": folder.name,
        "checkpoint": summary["revision"],
        **target,
        "eligible": target["valid"] == full["n"] and target["truncated"] == 0,
        "computed": leaves["computed"]["trial"],
        "direct": leaves["direct"]["trial"],
        "meeting": leaves["meeting"]["trial"],
        "perfect_delta": full["perfect_gained"] - full["perfect_lost"],
        "delta95": full["delta_95"],
        "sensitivity95": full["ref_mix_delta_95"],
        "extension_delta": data["extension"]["delta_95"]["event_proxy"],
        "contributions": full["proxy_contributions"]["quality_by_family"],
        "break_even": break_even(source, target),
        "timing": scenarios(source, target),
    }
    return result


def compact(result):
    r = result
    return (
        f"{r['checkpoint']:18s} {r['valid']:2d} {r['truncated']:1d} "
        f"{r['quality']:.3f} {r['leaf_value_em']:.2f} {r['seconds']:.3f} "
        f"{r['event_proxy']:.3f} {r['extension_delta'][0]:+.3f} "
        f"{r['computed']}/{r['direct']}/{r['meeting']} {r['perfect_delta']:+}  "
        + " ".join(f"{s['delta']:+.2f}" for s in r["timing"].values())
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", type=Path, nargs="+")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    results = [candidate(f) for f in args.folders]
    results.sort(key=lambda r: (r["eligible"], r["event_proxy"]), reverse=True)
    print(
        "checkpoint       valid cut Q    value  seconds proxy  ext66  hits C/D/M  exact Δfixed Δmeasured Δtoken"
    )
    for row in results:
        print(compact(row))
    if args.output:
        with args.output.open("x") as f:
            print(json.dumps(results, ensure_ascii=False, indent=2), file=f)


if __name__ == "__main__":
    main()
