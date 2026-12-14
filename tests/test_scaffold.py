import json
import random
from collections import Counter
from decimal import Decimal

from sys1.scaffold import example, generate


def test_evidence_is_removed_without_answer_changes():
    for family in ["order", "invoice", "bank"]:
        for seed in range(25):
            long = example(random.Random(seed), family, 2, 6)
            short = example(random.Random(seed), family, 0, 6)
            assert (
                long[1]["content"].split("Question:")[0]
                == short[1]["content"].split("Question:")[0]
            )
            a, b = [json.loads(chat[-1]["content"], parse_float=Decimal) for chat in [long, short]]
            assert a["count"] == len(a["entries"])
            assert list(a.values())[2] == sum(a["entries"]) == list(b.values())[-2]
            assert list(a.values())[-1] == list(b.values())[-1]
            assert "entries" not in b


def test_removal_schedule():
    rows = list(generate(6, 112))
    assert len(rows) == 48
    assert Counter(r.get("level") for r in rows) == {2: 8, 1: 4, 0: 12, None: 24}
    assert all(r["messages"][-1]["role"] == "assistant" for r in rows)
