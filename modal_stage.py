"""Stage a merged checkpoint privately. Publication and contest entry are separate steps."""

import modal

app = modal.App("sys1-stage")
volume = modal.Volume.from_name("sys1-weights-v1")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface_hub==1.7.2", "jinja2==3.1.6")
    .env({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_XET_HIGH_PERFORMANCE": "1"})
)


def extraction_template(template):
    """Keep explicit thinking flags and match the non-thinking evaluation default."""
    old = "enable_thinking is defined and enable_thinking is false"
    if template.count(old) != 1:
        raise ValueError("Unknown template")
    return template.replace(old, "enable_thinking is not defined or enable_thinking is false")


def provenance(folder):
    """Follow one FP8 export back to its actual BF16 training trial."""
    import json
    import re

    converted = folder / "conversion.json"
    conversion = json.loads(converted.read_text()) if converted.exists() else None
    if conversion is not None:
        if (
            conversion["run"] != folder.name
            or not re.fullmatch(r"[\w-]+", conversion["source"])
            or conversion["method"] not in {"block", "tensor", "mlp"}
        ):
            raise ValueError("Bad conversion metadata")
        folder = folder.parent / conversion["source"]
    trial = json.loads((folder / "trial.json").read_text())
    if trial["run"] != folder.name:
        raise ValueError("Wrong training source")
    return trial, conversion


def precision_note(conversion, quant, index):
    if conversion is None:
        if quant:
            raise ValueError("Unexpected quantization")
        return "BF16"
    block = conversion["method"] == "block"
    if (
        quant.get("quant_method") != "fp8"
        or quant.get("activation_scheme") != "dynamic"
        or quant.get("weight_block_size") != ([128, 128] if block else None)
        or index["metadata"]["total_size"] != conversion["bytes"]
        or sum(k.endswith("_scale_inv" if block else "_scale") for k in index["weight_map"])
        != conversion["matrices"]
    ):
        raise ValueError("FP8 export mismatch")
    kind = "128×128 block" if block else "per-tensor"
    return f"mixed-precision ({kind} FP8 text projections with dynamic activations, BF16 elsewhere)"


@app.function(image=image, volumes={"/cache": volume}, cpu=6, memory=16384, timeout=900)
def stage(run, name, source, revision, resume, conversion):
    from pathlib import Path

    root = Path("/cache/checkpoints") / run / "merged"
    return upload_files(root, name, source, revision, resume, conversion)


def verify_shards(root, manifest):
    """Check each safetensors header and byte count without loading any weights."""
    import json
    from pathlib import Path

    index = manifest["weight_map"]
    shards = set(index.values())
    if not shards or any(Path(s).name != s or not s.endswith(".safetensors") for s in shards):
        raise ValueError("Unexpected shards")
    total = 0
    for name in shards:
        path = root / name
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 0 < size <= 100_000_000:
                raise ValueError("Invalid shard header")
            table = json.loads(stream.read(size))
        table.pop("__metadata__", None)
        if set(table) != {k for k, v in index.items() if v == name}:
            raise ValueError("Shard tensor names do not match index")
        offset = 0
        for start, end in sorted(v["data_offsets"] for v in table.values()):
            if start != offset or end < start:
                raise ValueError("Invalid tensor offsets")
            offset = end
        if path.stat().st_size != 8 + size + offset:
            raise ValueError("Incomplete shard")
        total += offset
    if manifest["metadata"]["total_size"] != total:
        raise ValueError("Weight byte count mismatch")
    return shards


def upload_files(root, name, source, revision, resume, conversion):
    """Transfer an existing merged export into a new private repository."""
    import hashlib
    import json
    from pathlib import Path

    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    api = HfApi()
    repo = f"{api.whoami()['name']}/{name}"
    index = "model.safetensors.index.json"
    manifest = json.loads((root / index).read_text())
    cfg = json.loads((root / "config.json").read_text())
    precision = precision_note(conversion, cfg.get("quantization_config", {}), manifest)
    shards = verify_shards(root, manifest)
    names = shards | {
        index,
        "config.json",
        "generation_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
    }
    files = {f: root / f for f in names}
    template = (root / "chat_template.jinja").read_text()
    changed = extraction_template(template)
    env = ImmutableSandboxedEnvironment()
    original, patched = map(env.from_string, [template, changed])
    params = {
        "messages": [{"role": "user", "content": "Extract JSON."}],
        "add_generation_prompt": True,
    }
    assert patched.render(**params) == original.render(**params, enable_thinking=False)
    for flag in (True, False):
        assert patched.render(**params, enable_thinking=flag) == original.render(
            **params, enable_thinking=flag
        )
    files["chat_template.jinja"] = changed.encode()
    files["LICENSE"] = Path(hf_hub_download(source, "LICENSE", revision=revision))
    files["README.md"] = f"""---
license: apache-2.0
base_model: {source}
library_name: transformers
tags:
- information-extraction
- structured-output
---

# {name}

A merged {precision} fine-tune of [{source}](https://huggingface.co/{source}/tree/{revision})
for schema-guided JSON extraction. The language model weights were updated with
LoRA on synthetic documents and transcripts. The chat template defaults to
non-thinking generation and honors explicit thinking settings.

Use temperature zero with a document, a question and a JSON schema in the prompt.
Use schema-constrained generation when available. Check monetary calculations and
long inputs independently. The full native context window has not been validated.
""".encode()
    print("Validated template and index", repo, len(shards), flush=True)
    if not resume:
        api.create_repo(repo, private=True, exist_ok=False)
    remote = api.model_info(repo)
    if not remote.private or {x.rfilename for x in remote.siblings} - {".gitattributes"}:
        raise ValueError("Expected an empty private repo")
    ops = [CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in sorted(files.items())]
    print("Uploading", repo, flush=True)
    commit = api.create_commit(
        repo_id=repo,
        operations=ops,
        commit_message="Add merged extraction model",
        parent_commit=remote.sha,
        num_threads=4,
    )
    print("Uploaded", commit.oid, flush=True)
    info = api.model_info(repo, revision=commit.oid, files_metadata=True)
    objects = {x.rfilename: x for x in info.siblings}
    for key, obj in files.items():
        metadata = objects[key]
        assert metadata.size == (obj.stat().st_size if isinstance(obj, Path) else len(obj))
        if key in shards:
            with obj.open("rb") as fp:
                assert hashlib.file_digest(fp, "sha256").hexdigest() == metadata.lfs.sha256
    return repo, commit.oid, len(shards), sum(objects[key].size for key in shards)


@app.local_entrypoint()
def main(run: str, name: str, resume: bool = False):
    import re
    from pathlib import Path

    from huggingface_hub import get_token

    if not all(re.fullmatch(r"[a-zA-Z0-9-]+", s) for s in (run, name)):
        raise ValueError("Bad name")
    cfg, conversion = provenance(Path("runs") / run)
    token = get_token()
    if not token:
        raise ValueError("Hugging Face login required")
    worker = stage.with_options(secrets=[modal.Secret.from_dict({"HF_TOKEN": token})])
    result = worker.remote(run, name, cfg["model"], cfg["revision"], resume, conversion)
    print("Verified private checkpoint", result)
