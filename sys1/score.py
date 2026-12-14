"""Public SOB record metrics, adapted to the practice panel's difficulty mass."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .practice import Example
from .vendor import evaluate as sob

METRICS = (
    "leaf_value_em",
    "value_token_f1",
    "schema_compliance",
    "hier_path_recall",
    "path_set_f1",
    "type_precision",
    "strict_json_em",
)
# A sensitivity check fitted to the reference value-accuracy table, NOT official weights.
REFERENCE = {"text": 0.1558, "image": 0.6760, "audio": 0.1682}


def record(ex: Example, candidate) -> dict:
    row = {
        "metadata": {"record_id": ex.id, "schema_complexity": ex.complexity},
        "input": {"json_schema": ex.schema},
        "output": {"ground_truth": ex.gold, "candidate_response": candidate},
    }
    return sob.evaluate_record(row, ex.modality).row


def event(quality, seconds):
    """Quality in percentage points, arithmetic mean seconds per request."""
    return 0.90 * quality + 10 * np.maximum(0.0, 1 - seconds / 30)


@dataclass
class Scores:
    rows: list[Example]
    metrics: np.ndarray
    seconds: np.ndarray

    @classmethod
    def evaluate(cls, rows, preds):
        metrics = []
        for x in rows:
            result = record(x, preds[x.id]["prediction"])
            metrics.append([result[k] for k in METRICS])
        return cls(rows, np.array(metrics), np.array([preds[x.id]["seconds"] for x in rows]))

    def aggregate(self, indices=None, weights=None):
        """Supports a 1-D subset or a matrix of stratified bootstrap resamples."""
        if indices is None:
            indices = np.arange(len(self.rows))
        mod = np.array([x.modality for x in self.rows])[indices]
        mass = np.array([sob.DIFFICULTY_WEIGHTS[x.complexity] for x in self.rows])[indices]
        if weights is not None:
            mass = mass.copy()
            for key, share in weights.items():
                selection = mod == key
                total = (mass * selection).sum(axis=-1, keepdims=True)
                mass = np.where(selection, mass * share / np.maximum(total, 1), mass)
        values = self.metrics[indices]
        common = (values[..., :6] * mass[..., None]).sum(axis=-2) / mass.sum(axis=-1, keepdims=True)
        results = {k: 100 * common[..., i] for i, k in enumerate(METRICS[:6])}
        # The public leaderboard excludes audio only from perfect response.
        pr_mass = mass * (mod != "audio")
        if pr_mass.sum():
            results[METRICS[6]] = (
                100 * (values[..., 6] * pr_mass).sum(axis=-1) / pr_mass.sum(axis=-1)
            )
        results["quality"] = sum(results.values()) / len(results)
        results["seconds"] = self.seconds[indices].mean(axis=-1)
        results["event_proxy"] = event(results["quality"], results["seconds"])
        return results

    def grouped(self, field):
        groups = defaultdict(list)
        for i, x in enumerate(self.rows):
            groups[getattr(x, field)].append(i)
        return {
            g: {"n": len(idx), **self.aggregate(np.array(idx))} for g, idx in sorted(groups.items())
        }


def compare(a: Scores, b: Scores, n=3000, seed=21):
    if [x.id for x in a.rows] != [x.id for x in b.rows]:
        raise ValueError("Panel mismatch")
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, x in enumerate(a.rows):
        groups[x.family].append(i)
    samples = np.concatenate(
        [rng.choice(idx, size=(n, len(idx))) for idx in groups.values()], axis=1
    )
    result = {}
    for label, weights in [("practice", None), ("reference_sensitivity", REFERENCE)]:
        first, second = a.aggregate(weights=weights), b.aggregate(weights=weights)
        sa, sb = a.aggregate(samples, weights), b.aggregate(samples, weights)
        result[label] = {
            k: {
                "delta": second[k] - first[k],
                "interval95": np.percentile(sb[k] - sa[k], [2.5, 97.5]).tolist(),
            }
            for k in first
        }
    mask = np.array([x.modality != "audio" for x in a.rows])
    delta = b.metrics[mask, -1] - a.metrics[mask, -1]
    result["perfect_gained"] = int(sum(delta > 0))
    result["perfect_lost"] = int(sum(delta < 0))
    return result
