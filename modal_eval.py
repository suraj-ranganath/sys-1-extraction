"""Evaluate on one ephemeral Modal GPU. Only prompts, schemas and IDs go to the worker."""

import modal

app = modal.App("sys1-eval")
MODEL = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
VLLM = "0.29.0"
GPU = "RTX-PRO-6000"
cache = modal.Volume.from_name("sys1-weights-v1", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM}")
    .env(
        {
            "HF_HOME": "/cache/hf",
            "VLLM_CACHE_ROOT": "/cache/vllm",
            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "TRITON_CACHE_DIR": "/cache/triton",
        }
    )
)


@app.function(image=image, gpu=GPU, volumes={"/cache": cache}, timeout=1200, max_containers=1)
def evaluate(tasks, model: str, revision: str):
    from time import perf_counter

    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import StructuredOutputsParams

    device = torch.cuda.get_device_name(0)
    llm = LLM(
        model=model,
        revision=revision,
        tokenizer_revision=revision,
        max_model_len=49152,
        max_num_seqs=1,
        limit_mm_per_prompt={"image": 0, "video": 0},
        enable_prefix_caching=False,
        dtype="bfloat16",
        gpu_memory_utilization=0.8,
        seed=42,
    )
    tok = llm.get_tokenizer()
    llm.generate(["Warm up"], SamplingParams(max_tokens=4, temperature=0), use_tqdm=False)
    for mode, key, chat, schema in tasks:
        start = perf_counter()
        prompt = tok.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        kwargs = {}
        if mode == "schema":
            kwargs["structured_outputs"] = StructuredOutputsParams(json=schema)
        params = SamplingParams(max_tokens=2048, temperature=0, **kwargs)
        answer = llm.generate([prompt], params, use_tqdm=False)[0]
        duration = perf_counter() - start
        out = answer.outputs[0]
        yield (
            mode,
            {
                "id": key,
                "seconds": duration,
                "raw": out.text,
                "finish": out.finish_reason,
                "usage": {
                    "prompt_tokens": len(answer.prompt_token_ids),
                    "completion_tokens": len(out.token_ids),
                },
                "device": device,
                "vllm": vllm.__version__,
            },
        )


@app.local_entrypoint()
def main(
    run: str,
    panel: str = "screen",
    decoding: str = "both",
    model: str = MODEL,
    revision: str = REVISION,
):
    import hashlib
    import json
    import subprocess
    from pathlib import Path

    from sys1.infer import messages, parse, read_predictions
    from sys1.practice import REV, panels

    rows = panels()[panel]
    modes = {"plain": ["plain"], "schema": ["schema"], "both": ["plain", "schema"]}[decoding]
    requests = [(x.id, messages(x.context, x.question, x.schema), x.schema) for x in rows]
    digest = hashlib.sha256(json.dumps(requests).encode()).hexdigest()
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    paths = {}
    done = {}
    for mode in modes:
        folder = Path("runs") / f"{run}-{mode}"
        folder.mkdir(parents=True, exist_ok=True)
        config = folder / "config.json"
        path = folder / "predictions.jsonl"
        settings = {
            "panel": panel,
            "dataset": REV,
            "model": model,
            "revision": revision,
            "mode": mode,
            "requests_sha256": digest,
            "vllm": VLLM,
            "gpu": GPU,
            "max_tokens": 2048,
            "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        if config.exists():
            if json.loads(config.read_text())["settings"] != settings:
                raise ValueError(f"Run changed: choose another name for {folder}")
        else:
            if path.exists():
                raise ValueError(f"Missing metadata in {folder}")
            with config.open("x") as f:
                json.dump({"git": git, "settings": settings}, f, indent=2)
        paths[mode] = path
        done[mode] = read_predictions(path, rows, partial=True) if path.exists() else {}
    # Alternate order within each pair to reduce warm-up and time drift bias.
    tasks = [
        (m, key, chat, schema)
        for i, (key, chat, schema) in enumerate(requests)
        for m in (modes if i % 2 == 0 else modes[::-1])
        if key not in done[m]
    ]
    if not tasks:
        print("Panel complete")
        return
    for i, (mode, entry) in enumerate(evaluate.remote_gen(tasks, model, revision), 1):
        entry["prediction"] = parse(entry["raw"], mode == "schema")
        with paths[mode].open("a") as f:
            print(json.dumps(entry, ensure_ascii=False), file=f)
        print(f"{i}/{len(tasks)} {mode} {entry['seconds']:.2f}s {entry['finish']}", flush=True)
