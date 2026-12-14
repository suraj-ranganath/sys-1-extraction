"""Bound synthetic example lengths with the scale9 tokenizer on Modal CPU."""

import json
from pathlib import Path

import modal

from modal_train import cache, train_image

app = modal.App("e2-bank-lengths")


@app.function(
    image=train_image.add_local_python_source("modal_train"),
    volumes={"/cache": cache},
    cpu=3,
    timeout=240,
)
def lengths(chats):
    from transformers import AutoProcessor

    tok = AutoProcessor.from_pretrained(
        "/cache/checkpoints/scale9/merged", local_files_only=True
    ).tokenizer

    def measure(chat):
        prefix = tok.apply_chat_template(
            chat[:-1], add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        return len(tok.encode(prefix, add_special_tokens=False)), len(
            tok.encode(chat[-1]["content"], add_special_tokens=False)
        ) + 1

    return [measure(chat) for chat in chats]


@app.local_entrypoint()
def main(dataset: str = "data/e2-bank.jsonl"):
    rows = [json.loads(line) for line in Path(dataset).read_text().splitlines()]
    sizes = lengths.remote([row["messages"] for row in rows])
    print(len(sizes), max(map(sum, sizes)), sum(map(sum, sizes)), sum(x[1] for x in sizes))
    for typ in ("ocr", "columns", "tag", "other"):
        lengths_in_group = [
            sum(v)
            for v, row in zip(sizes, rows, strict=True)
            if (row.get("layout") if row["family"] == "statement" else "other") == typ
        ]
        if lengths_in_group:
            print(typ, max(lengths_in_group), len(lengths_in_group))
    Path(".cache", Path(dataset).stem + "-sizes.json").write_text(json.dumps(sizes))
