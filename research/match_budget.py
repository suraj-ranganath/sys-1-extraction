"""Check the synthetic twin arms with the training tokenizer before GPU allocation."""

import modal

from modal_eval import MODEL, REVISION, cache
from modal_train import train_image

app = modal.App("e3-check")


@app.function(
    image=train_image.add_local_python_source("modal_train"),
    volumes={"/cache": cache},
    timeout=240,
    cpu=2,
)
def lengths(arms):
    from transformers import AutoProcessor

    tok = AutoProcessor.from_pretrained(MODEL, revision=REVISION, local_files_only=True).tokenizer

    def measure(chat):
        prompt = tok.apply_chat_template(
            chat[:-1], add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        x = tok.encode(prompt, add_special_tokens=False)
        y = tok.encode(chat[-1]["content"], add_special_tokens=False) + [tok.eos_token_id]
        return len(x), len(y)

    return {key: [measure(chat) for chat in value] for key, value in arms.items()}


def compact(lines, expected=256):
    import json

    from jsonschema import Draft7Validator

    chats = []
    for row in lines:
        chat = row["messages"]
        if [m["role"] for m in chat] != ["system", "user", "assistant"]:
            raise ValueError("Expected a 3-message chat")
        schema = json.loads(
            chat[1]["content"].split("matching this schema:\n")[1].split("\n\nReturn ONLY")[0]
        )
        target = json.loads(chat[2]["content"])
        Draft7Validator(schema).validate(target)
        chat[2]["content"] = json.dumps(target, separators=(",", ":"), ensure_ascii=False)
        chats.append(chat)
    if len(chats) != expected:
        raise ValueError(f"Expected {expected} rows")
    return chats


def totals(lengths):
    return {
        "rows": len(lengths),
        "tokens": sum(x + y for x, y in lengths),
        "target_tokens": sum(y for x, y in lengths),
        "max_len": max(x + y for x, y in lengths),
    }


@app.local_entrypoint()
def main():
    import json
    from pathlib import Path

    from sys1.pair_archive import assemble, prepare

    rows = prepare()
    arms = {
        name: compact(rows[name], size)
        for name, size in [("twins", 256), ("control", 256), ("common", 512), ("pool", 768)]
    }
    counts = lengths.remote(arms)
    Path("runs/e3-zip-lengths.json").write_text(json.dumps(counts))
    for name, group in counts.items():
        print(name, totals(group))
    assemble(rows, counts, Path("data"))
