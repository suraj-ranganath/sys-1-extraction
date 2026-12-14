"""Serialize a merged Qwen3.5 as stock vLLM dynamic FP8. No data or calibration."""

import json
import re
from pathlib import Path

import modal

GPU = "RTX-PRO-6000"
cache = modal.Volume.from_name("sys1-weights-v1")
image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.29.0")

app = modal.App("e2-quant")
INDEX = "model.safetensors.index.json"
FILES = (
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
)


def plan(names, method):
    """Specify HF module names. vLLM maps and packs these at load time."""
    if method not in ("block", "tensor", "mlp"):
        raise ValueError(method)
    selected = set()
    keep = {"lm_head"}
    for name in names:
        if not name.endswith(".weight"):
            continue
        module = name.removesuffix(".weight")
        if module.startswith("model.language_model.layers.") and (
            ".mlp." in module
            or (method != "mlp" and ".self_attn." in module and module.endswith("_proj"))
            or (method != "mlp" and module.endswith(".linear_attn.out_proj"))
            or (method == "block" and module.endswith(("in_proj_qkv", "in_proj_z")))
        ):
            selected.add(name)
        else:
            keep.add(module)
    if not selected:
        raise ValueError("No Qwen3.5 text projections found")
    config = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "fmt": "e4m3",
        "modules_to_not_convert": sorted(keep),
    }
    if method == "block":
        config["weight_block_size"] = [128, 128]
    return selected, config


def encode(weight, block):
    import torch

    m, n = weight.shape
    x = weight.cuda().float()
    if block:
        x = x.reshape(m // 128, 128, n // 128, 128)
    scale = x.abs().amax(dim=(1, 3) if block else None, keepdim=True).clamp_min_(1e-12) / 448
    q = (x / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
    return q.reshape(m, n).cpu(), scale.reshape((m // 128, n // 128) if block else (1,)).cpu()


@app.function(image=image, gpu=GPU, memory=24576, volumes={"/cache": cache}, timeout=420)
def export(source, run, method):
    import shutil
    from time import perf_counter

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    start = perf_counter()
    root = Path("/cache/checkpoints")
    src = root / source / "merged"
    out = root / run
    cfg = json.loads((src / "config.json").read_text())
    if "quantization_config" in cfg or cfg["model_type"] != "qwen3_5":
        raise ValueError("Expected unquantized dense Qwen3.5")
    idx = json.loads((src / INDEX).read_text())
    original = idx["weight_map"]
    selected, cfg["quantization_config"] = plan(original, method)
    out.mkdir()
    dst = out / "building"
    dst.mkdir()
    for filename in FILES:
        shutil.copyfile(src / filename, dst / filename)
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    mapping = {}
    total = params = 0
    for shard in sorted(set(original.values())):
        tensors = {}
        with safe_open(src / shard, framework="pt", device="cpu") as f:
            for key in sorted(f.keys()):
                w = f.get_tensor(key)
                if key in selected:
                    block = method == "block"
                    params += w.numel()
                    w, s = encode(w, block)
                    if not torch.isfinite(s).all():
                        raise ValueError(key)
                    tensors[key + ("_scale_inv" if block else "_scale")] = s
                tensors[key] = w
        total += sum(t.nbytes for t in tensors.values())
        mapping.update({k: shard for k in tensors})
        save_file(tensors, dst / shard, metadata={"format": "pt"})
        with safe_open(dst / shard, framework="pt", device="cpu") as check:
            assert set(check.keys()) == set(tensors)
            for key, value in tensors.items():
                assert check.get_tensor(key).dtype == value.dtype
        del tensors
        print("Validated", shard, round(perf_counter() - start, 1), flush=True)
    assert set(original) <= mapping.keys() and len(mapping) == len(original) + len(selected)
    idx["weight_map"] = mapping
    idx["metadata"]["total_size"] = total
    (dst / INDEX).write_text(json.dumps(idx, indent=2, sort_keys=True) + "\n")
    dst.rename(out / "merged")
    cache.commit()
    return {
        "source": source,
        "run": run,
        "method": method,
        "fp8_params": params,
        "bytes": total,
        "matrices": len(selected),
        "device": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "seconds": round(perf_counter() - start, 1),
    }


@app.local_entrypoint()
def main(run: str, source: str = "arith-v2-iid", method: str = "block"):
    import hashlib
    import subprocess

    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", run) or not re.fullmatch(r"[\w-]+", source):
        raise ValueError("Bad checkpoint name")
    record = Path("runs") / run
    record.mkdir(exist_ok=False)
    git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    digest = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report = export.remote(source, run, method)
    report.update(git=git, exporter_sha256=digest)
    print(report)
    (record / "conversion.json").write_text(json.dumps(report, indent=2) + "\n")
