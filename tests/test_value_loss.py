import json

import pytest

from value_loss import value_groups, weights


def offsets(s):
    return [(i, i + 1) for i in range(len(s))]


def test_weighted_nested_values_eos_and_keys():
    s = json.dumps(
        {"n": [1, True, None, {"description": 'a:"quoted" ₹'}], "v": -2.45e-19}, ensure_ascii=False
    )
    positions = offsets(s)
    groups = value_groups(s, positions)
    assert [json.loads(s[g[0] : g[-1] + 1]) for g in groups[:3]] == [1, True, None]
    assert len(groups) == 5
    assert "quoted" in "".join(s[i] for i in groups[3])
    w = weights(s, positions, 0.6)
    assert len(w) == len(s) + 1
    assert sum(w) == pytest.approx(1.0)
    assert w[-1] == w[s.index("description")] == pytest.approx(0.4 / len(w))
    for g in groups:
        assert sum(w[i] - w[-1] for i in g) == pytest.approx(0.6 / 5)


def test_empty_shared_tokens_and_validation():
    assert weights("{}", [(0, 2)], 0.7) == [0.5, 0.5]
    assert value_groups('["",1]', [(0, 4), (4, 6)]) == [[0], [1]]
    assert value_groups("[1,2]", [(0, 5)]) == [[0], [0]]
    assert weights("[1,2]", [(0, 5)], 0.5) == [0.75, 0.25]
    with pytest.raises(ValueError):
        weights("1", [], 0.75)
    with pytest.raises(ValueError):
        weights("1", [(0, 1)], 1)
