import json
import re
from decimal import Decimal

from sys1.orders import thread
from sys1.vendor.evaluate import flatten_leaf_paths


def test_order_threads_have_exact_subtotals_and_no_hidden_references():
    count = 0
    for seed in range(100):
        row = thread(seed, seed % 4, True)
        assert thread(seed, seed % 4, True) == row
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["system", "user", "assistant"]
        assert (
            json.dumps(json.loads(messages[-1]["content"]), indent=2, ensure_ascii=False)
            == messages[-1]["content"]
        )
        values = flatten_leaf_paths(json.loads(messages[-1]["content"]))
        amounts = [Decimal(str(v)) for k, v in values.items() if "extended" in k.lower()]
        if amounts:
            (total,) = [Decimal(str(v)) for k, v in values.items() if "extended" not in k.lower()]
            assert sum(amounts) == total
            count += 1
    assert 30 <= count <= 70


def test_full_negotiation_applies_accepted_terms():
    for seed in range(40):
        chat = thread(seed, 3, False)["messages"]
        text = chat[1]["content"].split("\n\nQuestion:")[0]
        assert "Accepted as amended" in text
        assert re.search(r"(PO|WO|P)-[0-9]{5}", text)
        values = flatten_leaf_paths(json.loads(chat[-1]["content"]))
        assert len(values) == 10


def test_amount_nearness_is_only_a_numeric_diagnostic():
    from collections import Counter

    from research.order_analysis import proximity

    counts = Counter()
    for value in (10.1, 11, 11.01, None, "10", True):
        proximity(counts, "trial", 10, value)
    proximity(counts, "trial", 0, 0)
    assert counts == {"trial_numeric": 3, "trial_within_1pct": 1, "trial_within_10pct": 2}
