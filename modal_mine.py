"""Collect deterministic synthetic predictions in batches. Durations here are not latency scores."""

import os

import modal

from modal_eval import cache, image

app = modal.App("sys1-mine")
worker_image = image.add_local_python_source("modal_eval")
GPU = os.environ.get("SYS1_PROBE_GPU", "H100")


@app.function(
    image=worker_image, gpu=GPU, volumes={"/cache": cache}, timeout=1200, max_containers=2
)
def predict(tasks, checkpoint, limit):
    from vllm import LLM, SamplingParams

    engine = LLM(
        model=f"/cache/checkpoints/{checkpoint}/merged",
        dtype="bfloat16",
        max_model_len=6144,
        max_num_seqs=96,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enforce_eager=True,
        seed=42,
        gpu_memory_utilization=0.86,
    )
    tokenizer = engine.get_tokenizer()
    settings = SamplingParams(temperature=0, max_tokens=limit)
    for i in range(0, len(tasks), 192):
        batch = tasks[i : i + 192]
        prompts = [
            tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for _, chat in batch
        ]
        outputs = engine.generate(prompts, settings, use_tqdm=False)
        yield [
            (key, a.outputs[0].text, a.outputs[0].finish_reason, len(a.outputs[0].token_ids))
            for (key, _), a in zip(batch, outputs, strict=True)
        ]


@app.local_entrypoint()
def main(checkpoint: str, output: str, source: str = "pool"):
    import hashlib
    import json
    import subprocess
    from pathlib import Path

    from sys1.mining import pool, requests

    if source == "pool":
        rows = list(pool())
    elif source == "probe":
        from sys1.payroll import probe

        rows = list(probe())
    elif source == "layout":
        from sys1.layout_probe import probe

        rows = list(probe())
    else:
        raise ValueError(source)
    tasks = requests(rows)
    folder = Path("runs") / output
    folder.mkdir(parents=True, exist_ok=False)
    meta = {
        "checkpoint": checkpoint,
        "requested_gpu": GPU,
        "source": source,
        "n": len(tasks),
        "sha256": hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    (folder / "config.json").write_text(json.dumps(meta, indent=2))
    with (folder / "outputs.jsonl").open("x") as f:
        done = 0
        for batch in predict.remote_gen(tasks, checkpoint, 512):
            for record in batch:
                print(json.dumps(record, ensure_ascii=False), file=f)
            f.flush()
            done += len(batch)
            print(f"{done}/{len(tasks)}", flush=True)
