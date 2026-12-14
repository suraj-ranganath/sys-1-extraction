"""Resumable, sequential chat completions. No gold fields enter the request."""

import argparse
import json
import math
import os
import subprocess
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import httpx

from .practice import REV, Example, panels
from .vendor.prompt import SYSTEM_PROMPT
from .vendor.utils import extract_json


def messages(context: str, question: str, schema: dict) -> list[dict]:
    # Mirrors the public SOB vLLM provider, including its final instruction.
    user = (
        f"Context:\n{context}\n\nQuestion: {question}\n\n"
        f"Respond with JSON matching this schema:\n{json.dumps(schema, indent=2)}\n\n"
        "Return ONLY the JSON object.\n\n"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def request(ex: Example, model: str, structured: bool, max_tokens: int, no_thinking: bool):
    payload = {
        "model": model,
        "messages": messages(ex.context, ex.question, ex.schema),
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if structured:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "extraction", "schema": ex.schema},
        }
    if no_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    return payload


def parse(raw: str, structured: bool):
    if not structured:
        return extract_json(raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def read_predictions(path: Path, rows: list[Example], partial=False) -> dict:
    expected = {r.id for r in rows}
    found = {}
    for line in path.read_text().splitlines():
        item = json.loads(line)
        key = item["id"]
        if key not in expected or key in found:
            raise ValueError(f"Unexpected or duplicate ID {key}")
        if "prediction" not in item or not math.isfinite(item["seconds"]) or item["seconds"] < 0:
            raise ValueError(f"Invalid prediction or duration for {key}")
        found[key] = item
    if not partial and set(found) != expected:
        raise ValueError(f"Incomplete panel: {len(found)}/{len(rows)}. Resume inference first.")
    return found


def run(out: Path, rows: list[Example], args):
    requests = [
        request(x, args.model, args.structured, args.max_tokens, args.no_thinking) for x in rows
    ]
    digest = sha256(json.dumps(requests).encode()).hexdigest()
    settings = {
        "dataset": REV,
        "requests_sha256": digest,
        "ids": [x.id for x in rows],
        "model": args.model,
        "endpoint": args.url,
        "panel": args.panel,
        "revision": args.revision,
        "structured": args.structured,
        "no_thinking": args.no_thinking,
        "max_tokens": args.max_tokens,
    }
    out.mkdir(parents=True, exist_ok=True)
    config = out / "config.json"
    target = out / "predictions.jsonl"
    if config.exists():
        if json.loads(config.read_text())["settings"] != settings:
            raise ValueError("Run settings changed. Use a fresh run directory.")
    else:
        if target.exists():
            raise ValueError("Refusing to append without run metadata")
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=False, capture_output=True, text=True
        )
        with config.open("x") as f:
            json.dump({"settings": settings, "git": git.stdout.strip()}, f, indent=2)
    done = read_predictions(target, rows, partial=True) if target.exists() else {}
    headers = {}
    if key := os.environ.get("SYS1_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    with httpx.Client(timeout=600, headers=headers) as client, target.open("a") as f:
        for i, (ex, body) in enumerate(zip(rows, requests, strict=True), 1):
            if ex.id in done:
                continue
            start = perf_counter()
            res = client.post(args.url.rstrip("/") + "/chat/completions", json=body)
            elapsed = perf_counter() - start
            res.raise_for_status()
            response = res.json()
            choice = response["choices"][0]
            raw = choice["message"]["content"] or ""
            entry = {
                "id": ex.id,
                "prediction": parse(raw, args.structured),
                "raw": raw,
                "seconds": elapsed,
                "usage": response.get("usage", {}),
                "finish": choice.get("finish_reason"),
            }
            print(json.dumps(entry, ensure_ascii=False), file=f, flush=True)
            print(f"{i}/{len(rows)} {ex.layout} {elapsed:.2f}s {entry['finish']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--url", required=True, help="Remote chat completions base URL including /v1")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True, help="Immutable checkpoint ID or model digest")
    p.add_argument("--structured", action="store_true")
    p.add_argument("--no-thinking", action="store_true", help="vLLM chat template override")
    p.add_argument("--max-tokens", type=int, default=2048)
    sets = panels()
    p.add_argument("--panel", choices=sets, default="screen")
    args = p.parse_args()
    run(args.out, sets[args.panel], args)


if __name__ == "__main__":
    main()
