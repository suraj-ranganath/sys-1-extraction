"""Synthetic twin inference only. Keep references, pair metadata and grading local."""

import hashlib
import json
import re
from pathlib import Path

import modal

from modal_eval import VLLM, cache, image

app = modal.App("e2-twins")
ARCHIVE = Path("data/extraction_pairs.zip")
PANELS = ("check", "direction_check")
GPU = "H100"
LIMIT = 2048
MAX_LEN = 16384
BATCH = 64


def digest(obj):
    return hashlib.sha256(json.dumps(obj).encode()).hexdigest()


def inputs(row):
    """Only system/user text and the requested schema can enter a task."""
    from sys1.infer import messages

    schema = json.loads(row["json_schema"])
    chat = messages(row["context"], row["question"], schema)
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("Expected a JSON object schema")
    return chat, schema


def panels():
    from zipfile import ZipFile

    with ZipFile(ARCHIVE) as z:
        data = {
            name: [json.loads(line) for line in z.read(f"{name}.jsonl").splitlines()]
            for name in PANELS
        }
    if [len(rows) for rows in data.values()] != [64, 32]:
        raise ValueError("Expected the original 32 check and 16 explicit bank pairs")
    return data


@app.function(
    image=image.add_local_python_source("modal_eval"),
    gpu=GPU,
    volumes={"/cache": cache},
    timeout=480,
    max_containers=1,
)
def predict(tasks, checkpoint):
    import torch
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    engine = LLM(
        model=f"/cache/checkpoints/{checkpoint}/merged",
        dtype="bfloat16",
        max_model_len=MAX_LEN,
        max_num_seqs=BATCH,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enforce_eager=True,
        enable_prefix_caching=False,
        seed=42,
        gpu_memory_utilization=0.82,
    )
    tokenizer = engine.get_tokenizer()
    for i in range(0, len(tasks), BATCH):
        batch = tasks[i : i + BATCH]
        prompts = [
            tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for chat, schema in batch
        ]
        params = [
            SamplingParams(
                temperature=0,
                max_tokens=LIMIT,
                structured_outputs=StructuredOutputsParams(json=schema),
            )
            for chat, schema in batch
        ]
        outputs = engine.generate(prompts, params, use_tqdm=False)
        yield [
            {
                "index": i + j,
                "raw": o.outputs[0].text,
                "finish": o.outputs[0].finish_reason,
                "tokens": len(o.outputs[0].token_ids),
                "device": torch.cuda.get_device_name(0),
            }
            for j, o in enumerate(outputs)
        ]


@app.local_entrypoint()
def main(checkpoint: str = "arith-v2-iid", run: str = "e2-base-check"):
    import subprocess

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", run) or not re.fullmatch(r"[\w-]+", checkpoint):
        raise ValueError("Unexpected run name")
    data = panels()
    if not all(data.values()):
        raise ValueError("Empty panel")
    tasks = [inputs(r) for rows in data.values() for r in rows]
    settings = {
        "panels": {name: len(rows) for name, rows in data.items()},
        "digest": digest(data),
        "requests": digest(tasks),
        "worker": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "gpu": GPU,
        "vllm": VLLM,
        "max_len": MAX_LEN,
        "max_tokens": LIMIT,
        "batch": BATCH,
        "mode": "schema",
        "thinking": False,
    }
    if checkpoint != "arith-v2-iid":
        baseline = json.loads(Path("runs/e2-base-check/config.json").read_text())
        if baseline["settings"] != settings:
            raise ValueError("Inputs or conditions changed. Re-run both arms.")
    out = Path("runs") / run
    out.mkdir(exist_ok=False)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    meta = {"settings": settings, "git": git, "checkpoint": checkpoint}
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(checkpoint, settings, flush=True)
    count = 0
    with (out / "outputs.jsonl").open("x") as f:
        for batch in predict.remote_gen(tasks, checkpoint):
            for output in batch:
                if output["index"] != count:
                    raise ValueError("Duplicate or missing result")
                print(json.dumps(output), file=f)
                count += 1
            f.flush()
            print(f"{count}/{len(tasks)}", flush=True)
    if count != len(tasks):
        raise ValueError("Incomplete response")
