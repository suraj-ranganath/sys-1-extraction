from collections import Counter

import pytest

from sys1.match_tokens import match
from sys1.pair_archive import positions


def test_two_constraints():
    paired = [(103, 11), (102, 8), (107, 12)]
    control = [(104, 11), (102, 8), (107, 11)]
    data = {"common": [{"family": "invoice"}] * 3, "pool": [{"family": "invoice"}] * 2}
    lengths = {
        "twins": paired,
        "control": control,
        "common": [(10, 10)] * 3,
        "pool": [(9, 10), (10, 11)],
    }
    # A correction cannot reuse one background slot.
    with pytest.raises(ValueError):
        match(data, lengths)
    lengths["pool"] = [(9, 11), (10, 11)]
    assert match(data, lengths) == {0: 0}
    data["pool"][0] = {"family": "statement"}
    with pytest.raises(ValueError):
        match(data, lengths)


def test_shuffled_and_complete():
    slots = positions()
    assert slots == positions()
    assert len(set(slots)) == len(slots)
    assert Counter(k for k, _ in slots) == {"common": 512, "zip": 256}
    assert all(slots[i][0] == slots[i + 1][0] for i in range(0, len(slots), 2))
