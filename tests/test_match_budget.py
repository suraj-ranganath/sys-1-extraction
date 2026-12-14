import copy
import json

import pytest
from jsonschema import ValidationError

from research.match_budget import compact, totals
from sys1.infer import messages
from sys1.synthetic import obj


def fake():
    schema = obj({"x": {"type": "number"}})
    return {
        "messages": messages("UTR 1200.13", "What is the sum?", schema)
        + [{"role": "assistant", "content": json.dumps({"x": 1200.13}, indent=2)}]
    }


def test_completion_only():
    rows = [fake() for _ in range(256)]
    first = copy.deepcopy(rows[0]["messages"])
    chat = compact(rows)[0]
    assert chat[:-1] == first[:-1]
    assert chat[-1] == {"role": "assistant", "content": '{"x":1200.13}'}


def test_reject_bad_rows():
    with pytest.raises(ValueError, match="256"):
        compact([fake()])
    x = fake()
    x["messages"][-1]["content"] = '{"x":"1200.13"}'
    with pytest.raises(ValidationError):
        compact([x])


def test_counts_are_unpadded():
    assert totals([(21, 4), (33, 3)]) == {
        "rows": 2,
        "tokens": 61,
        "target_tokens": 7,
        "max_len": 36,
    }
