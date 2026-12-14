"""Rebuild the claims in the research notes directly from pinned inputs."""

import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .practice import Example, load
from .score import Scores
from .vendor.evaluate import flatten_leaf_paths, split_path


def computed(path: str) -> bool:
    return path.lower().replace("_", "").startswith(("analysis", "computedfigures"))


def description(ex: Example, path: str) -> str:
    schema = ex.schema
    label = ""
    for step in split_path(path):
        schema = schema["properties"][step] if isinstance(step, str) else schema["items"]
        label = schema.get("description", label)
    return label or path


def fit_reference():
    with Path("experiments/reference.csv").open() as f:
        rows = list(csv.DictReader(f))
    # A weighted mean cannot exceed its largest constituent, even after rounding.
    features = np.array([[float(row[k]) for k in ("text", "image", "audio")] for row in rows])
    target = np.array([float(r["overall_value"]) for r in rows])
    valid = (target <= features.max(axis=1) + 0.1) & (target >= features.min(axis=1) - 0.1)

    def fit(mask):
        x = features[mask]
        w = np.linalg.lstsq(x[:, :2] - x[:, 2:], target[mask] - x[:, 2], rcond=None)[0]
        return np.r_[w, 1 - w.sum()]

    w = fit(valid)
    loo = np.array([fit(valid & (np.arange(len(rows)) != i)) for i in np.flatnonzero(valid)])
    return {
        "excluded": [r["model"] for r, b in zip(rows, valid, strict=True) if not b],
        "weights": w.tolist(),
        "max_residual_pp": float(abs(target - features @ w)[valid].max()),
        "loo_min": loo.min(axis=0).tolist(),
        "loo_max": loo.max(axis=0).tolist(),
    }


def audit(rows):
    counts = defaultdict(Counter)
    fields = []
    for x in rows:
        c = counts[x.family]
        c["records"] += 1
        for path, value in flatten_leaf_paths(x.gold).items():
            c["leaves"] += 1
            c["nulls"] += int(value is None)
            if computed(path):
                c["computed"] += 1
                fields.append((x, path, description(x, path)))
    image = [t for t in fields if t[0].modality == "image"]
    layouts = sorted({x.layout for x, _, _ in image})
    coverage = Counter()
    for layout in layouts:
        for j, label in [(1, "paths"), (2, "descriptions")]:
            seen = {t[j] for t in image if t[0].layout != layout}
            coverage[label] += sum(t[j] in seen for t in image if t[0].layout == layout)
    replay = Scores.evaluate(rows, {x.id: {"prediction": x.gold, "seconds": 0} for x in rows})
    metrics = replay.aggregate()
    return {
        "families": dict(counts),
        "computed": len(fields),
        "paths": len({p for _, p, _ in fields}),
        "descriptions": len({d for _, _, d in fields}),
        "ocr_computed": len(image),
        "ocr_descriptions": len({d for _, _, d in image}),
        "ocr_leave_layout_out": dict(coverage),
        "gold_replay": {
            k: float(v) for k, v in metrics.items() if k not in ("seconds", "event_proxy")
        },
    }


if __name__ == "__main__":
    import json

    print(json.dumps({"practice": audit(load()), "reference_fit": fit_reference()}, indent=2))
