import json

from research.errors import errors
from research.pair_worker import inputs
from sys1.infer import messages


def test_only_prompts_go_to_modal():
    schema = {"type": "object", "properties": {"result": {"type": "integer"}}}
    chat = messages("Synthetic test", "Read the value", schema)
    row = {
        "context": "Synthetic test",
        "question": "Read the value",
        "json_schema": json.dumps(schema),
        "ground_truth": '{"result":123456789}',
        "record_id": 123456789,
        "group_id": 123456789,
    }
    assert inputs(row) == (chat, schema)
    assert "123456789" not in json.dumps(inputs(row))


def test_last_errors_track_strict_json_differences():
    assert errors({"a": 1}, {"a": 1.0}) == {"a"}
    assert errors({"a": None}, {"b": None}) == {"a", "b"}
    assert errors({"a": [2, 4]}, {"a": [2, 4]}) == set()


def test_repeated_target_and_stable_incorrect_are_separate():
    from research.pair_metrics import grade_pair

    rows = [
        {
            "context": "test",
            "question": "Choose",
            "source_category": "statement",
            "json_schema": json.dumps(
                {
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                }
            ),
            "ground_truth": json.dumps({"a": n, "b": 1}),
        }
        for n in (2, 3)
    ]
    wrong = {"raw": '{"a":2,"b":8}', "finish": "stop"}
    correct = [{"raw": r["ground_truth"], "finish": "stop"} for r in rows]
    counts = grade_pair(rows, [wrong, wrong])
    assert counts["correct_rows"] == counts["alternate_rows"] == counts["repeated"] == 1
    assert counts["unchanged_stable"] == 1
    assert counts["unchanged_correct"] == counts["both_targets"] == 0
    counts = grade_pair(rows, correct)
    assert counts["both_targets"] == counts["both_records"] == counts["unchanged_correct"] == 1
    counts = grade_pair(rows, [wrong, {"raw": "{", "finish": "length"}])
    assert counts["repeated"] == counts["unchanged_stable"] == 0
    assert counts["invalid"] == counts["truncated"] == 1


def test_independent_transfer_uses_no_labels_and_separates_layout_from_flip():
    from research.transfer import prompt, score

    schema = {"type": "object", "required": ["x", "y"]}
    data = {
        key: {
            "messages": messages("Document", "Question", schema)
            + [{"role": "assistant", "content": json.dumps({"x": n, "y": None})}],
            "schema": schema,
        }
        for key, n in zip("abcd", (1, 2, 3, 3), strict=True)
    }
    assert (
        prompt(data["a"]) == prompt(data["b"]) == (messages("Document", "Question", schema), schema)
    )
    metadata = {"family": "bank", "source_pair": None, "notes": None}
    pairs = [
        dict(metadata, ids="ab", kind="flip", changed=["x"], unchanged=["y"]),
        dict(metadata, ids="cd", kind="layout", changed=[], unchanged=["x", "y"]),
    ]
    outputs = [
        {"index": i, "raw": json.dumps({"x": n, "y": None}), "finish": "stop"}
        for i, n in enumerate((2, 2, 3, 3))
    ]
    counts = score(data, pairs, outputs)["pairs"]
    assert counts["bank_flip"]["repeated"] == counts["bank_flip"]["unchanged_correct"] == 1
    assert counts["bank_flip"]["both_targets"] == 0
    assert counts["bank_layout"]["both_records"] == 1
