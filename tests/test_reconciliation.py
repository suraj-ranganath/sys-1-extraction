from datetime import date

import pytest

from sys1.practice import RAW
from sys1.reconcile import Observation, Summary, amounts, probe, reconcile


@pytest.mark.parametrize(
    "damaged",
    [
        [(200, 800), (500, 1300), (150, 1150)],
        [(800, 200), (500, 1300), (150, 1150)],
        [(200, 800), (500,), (150, 1150)],
        [(200, 800), (1300,), (150, 1150)],
        [(200, 800), (500, 130), (150, 1150)],
        [(200, 800, 500), (1300,), (150, 1150)],
    ],
)
def test_balance_path(damaged):
    start = date(2026, 2, 1)
    rows = [Observation(start, "UPI", values) for values in damaged]
    summary = Summary(start, 1000, 350, 500, 1150)
    path = reconcile(summary, rows)
    assert path == (800, 1300, 1150) and summary.checks(path)


def test_paise():
    assert list(amounts("14/02/2026 1,14,333.54 38.9 3.00,259.02")) == [11433354, 3890, 30025902]


@pytest.mark.skipif(not (RAW / "manifest.json").exists(), reason="fetch practice files first")
def test_dev_probe():
    results = probe()
    assert results["beam"]["fields"] == 160
    assert results["beam"]["hits"] > results["last_token"]["hits"]


@pytest.mark.skipif(not (RAW / "manifest.json").exists(), reason="fetch practice files first")
def test_replay_never_reads_gold_or_mutates_output():
    from copy import deepcopy
    from dataclasses import replace

    from sys1.practice import panels
    from sys1.replay import substitute

    ex = next(x for x in panels()["screen"] if x.family == "statement")
    candidate = {"analysisBalanceChange": None, "unrelated": "leave unchanged"}
    saved = deepcopy(candidate)
    result, ok = substitute(replace(ex, gold={}), candidate)
    assert ok and result["analysisBalanceChange"] is not None
    assert candidate == saved and result["unrelated"] == saved["unrelated"]
    assert substitute(ex, candidate) == (result, True)
    assert substitute(replace(ex, layout="unseen"), candidate) == (candidate, False)
