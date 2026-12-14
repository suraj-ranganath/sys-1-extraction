"""A bounded assistant-only Qwen3.5 LoRA trial. Outputs stay on the Modal volume."""

import os

import modal

from modal_eval import MODEL, REVISION, cache, image

app = modal.App("sys1-train")
GPU = os.environ.get("SYS1_TRAIN_GPU", "H100")
TRAIN_TIMEOUT = int(os.environ.get("SYS1_TRAIN_TIMEOUT", "1200"))
if not 60 <= TRAIN_TIMEOUT <= 4800:
    raise ValueError("Training timeout must be between 60 and 4800 seconds")
train_image = image.uv_pip_install(
    "peft==0.22.0", "transformers==5.27.1", "torch==2.13.0"
).add_local_python_source("modal_eval", "value_loss")


def lr_factor(step, steps, schedule):
    import math

    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError("Unknown learning rate schedule")
    warmup = max(1, round(0.03 * steps))
    if step < warmup:
        return (step + 1) / warmup
    progress = (step + 1 - warmup) / (steps - warmup)
    return 0.55 + 0.45 * math.cos(math.pi * progress)


@app.function(
    image=train_image, gpu=GPU, volumes={"/cache": cache}, timeout=TRAIN_TIMEOUT, max_containers=1
)
def train(chats, config):
    import json
    from pathlib import Path
    from time import perf_counter

    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, set_seed

    from value_loss import weights

    root = Path("/cache/checkpoints") / config["run"]
    if root.exists():
        raise FileExistsError(f"Use a fresh trial name, {root} exists")
    set_seed(config["seed"])
    source = config["model"]
    revision = config["revision"]
    processor = AutoProcessor.from_pretrained(source, revision=revision)
    tok = processor.tokenizer
    encoded = []
    token_weights = []
    share = config.get("value_share", 0.0)
    for chat in chats:
        prompt = tok.apply_chat_template(
            chat[:-1], add_generation_prompt=True, enable_thinking=False, tokenize=False
        )
        prefix = tok.encode(prompt, add_special_tokens=False)
        # Explicit continuation keeps the same non-thinking prefix as the vLLM worker.
        target = tok.encode(chat[-1]["content"], add_special_tokens=False) + [tok.eos_token_id]
        if share:
            text = chat[-1]["content"]
            aligned = tok(text, add_special_tokens=False, return_offsets_mapping=True)
            if aligned.input_ids != target[:-1]:
                raise ValueError("Tokenization changed during value alignment")
            token_weights.append(weights(text, aligned.offset_mapping, share))
        if len(prefix) + len(target) > config["max_len"]:
            raise ValueError("Training sample exceeds max_len, no truncation allowed")
        encoded.append((prefix, target))
    print(
        f"Loaded {len(encoded)} examples, {sum(len(y) for _, y in encoded)} answer tokens",
        flush=True,
    )
    base = Qwen3_5ForConditionalGeneration.from_pretrained(
        source,
        revision=revision,
        dtype=torch.bfloat16,
        device_map={"": "cuda:0"},
        attn_implementation="sdpa",
    )
    rank = config["rank"]
    adapter = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        lora_dropout=0.0,
        bias="none",
        target_modules=r".*language_model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|linear_attn\.(?:in_proj_qkv|out_proj)|mlp\.(?:up|down|gate)_proj)",
    )
    model = get_peft_model(base, adapter)
    model.train()
    model.print_trainable_parameters()
    learnable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(learnable, lr=config["lr"], weight_decay=0.01, fused=True)
    batch = config["batch"]
    accum = config["accum"]
    losses = []
    start = perf_counter()
    for step in range(config["steps"]):
        factor = lr_factor(step, config["steps"], config.get("schedule", "constant"))
        for group in opt.param_groups:
            group["lr"] = config["lr"] * factor
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for j in range(accum):
            idx = (step * accum + j) * batch
            chunk = encoded[idx : idx + batch]
            # Left-pad to align the ends. Keep logits only where an answer token is supervised.
            size = max(len(x) + len(y) for x, y in chunk)
            width = max(len(y) for _, y in chunk)
            inputs = []
            mask = []
            targets = []
            for x, y in chunk:
                pad = size - len(x) - len(y)
                inputs.append([tok.pad_token_id] * pad + x + y[:-1])
                mask.append([0] * pad + [1] * (size - pad - 1))
                targets.append([-100] * (width - len(y)) + y)
            logits = model(
                input_ids=torch.tensor(inputs, device="cuda"),
                attention_mask=torch.tensor(mask, device="cuda"),
                use_cache=False,
                logits_to_keep=width,
            ).logits
            labels = torch.tensor(targets, device="cuda")
            ce = F.cross_entropy(
                logits.float().flatten(0, 1),
                labels.flatten(),
                ignore_index=-100,
                reduction="none" if share else "mean",
            )
            if share:
                padded = [[0.0] * (width - len(w)) + w for w in token_weights[idx : idx + batch]]
                factors = torch.tensor(padded, device="cuda", dtype=torch.float32)
                ce = (ce.view_as(factors) * factors).sum(dim=1).mean()
            loss = ce / accum
            loss.backward()
            loss_sum += loss.detach().item()
            del logits, loss, ce
        norm = torch.nn.utils.clip_grad_norm_(learnable, 1.0, error_if_nonfinite=True)
        opt.step()
        losses.append(loss_sum)
        print(
            f"step {step + 1} loss={loss_sum:.4f} grad_norm={float(norm):.3f} elapsed={perf_counter() - start:.1f}s",
            flush=True,
        )
    elapsed = perf_counter() - start
    result = {
        **config,
        "losses": losses,
        "seconds_train": elapsed,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "tokens": sum(len(x) + len(y) for x, y in encoded),
        "target_tokens": sum(len(y) for _, y in encoded),
        "device": torch.cuda.get_device_name(0),
        "path": str(root / "merged"),
    }
    root.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(root / "adapter")
    merged = model.merge_and_unload(safe_merge=True)
    merged.save_pretrained(root / "merged", max_shard_size="5GB")
    processor.save_pretrained(root / "merged")
    (root / "trial.json").write_text(json.dumps(result, indent=2))
    cache.commit()
    return result


@app.local_entrypoint()
def main(
    run: str,
    dataset: str,
    steps: int = 12,
    batch: int = 2,
    accum: int = 4,
    rank: int = 32,
    lr: float = 5e-5,
    seed: int = 42,
    max_len: int = 4096,
    model: str = MODEL,
    revision: str = REVISION,
    value_share: float = 0.0,
    schedule: str = "constant",
):
    import hashlib
    import json
    import re
    import subprocess
    from pathlib import Path

    from sys1.practice import load

    if not re.fullmatch(r"[A-Za-z0-9_-]+", run) or min(steps, batch, accum, rank, lr, max_len) <= 0:
        raise ValueError("Invalid run name or trial settings")
    if not 0 <= value_share < 1:
        raise ValueError("Invalid field loss share")
    lr_factor(0, steps, schedule)
    data = Path(dataset).read_bytes()
    records = [json.loads(line) for line in data.splitlines()]
    size = steps * batch * accum
    if len(records) < size:
        raise ValueError(f"Need at least {size} examples")
    chats = [r["messages"] for r in records[:size]]
    practice = [x.context for x in load()]
    for chat in chats:
        if [x["role"] for x in chat] != ["system", "user", "assistant"]:
            raise ValueError("Expected system, user and assistant messages")
        if any(context in chat[1]["content"] for context in practice):
            raise ValueError("Practice context in training set")
        json.loads(chat[-1]["content"])
    folder = Path("runs") / run
    folder.mkdir(parents=True, exist_ok=False)
    config = {
        "run": run,
        "model": model,
        "requested_gpu": GPU,
        "revision": revision,
        "steps": steps,
        "batch": batch,
        "accum": accum,
        "seed": seed,
        "lr": lr,
        "rank": rank,
        "max_len": max_len,
        "value_share": value_share,
        "schedule": schedule,
        "timeout_s": TRAIN_TIMEOUT,
        "dataset_sha256": hashlib.sha256(data).hexdigest(),
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    (folder / "train.json").write_text(json.dumps(config, indent=2))
    result = train.remote(chats, config)
    (folder / "trial.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
