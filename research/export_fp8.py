"""Use the Modal FP8 exporter on second-stage merges, preserving upstream provenance."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path

import modal

import modal_quantize


def record_lineage(folder):
    """Retain the exact trainer report. Give staging the original licensed HF source."""
    path = folder / "trial.json"
    raw = path.read_bytes()
    trained = json.loads(raw)
    if "parent_checkpoint" in trained:
        return trained
    name = trained["revision"]
    if not re.fullmatch(r"[\w-]+", name) or trained["model"] != f"/cache/checkpoints/{name}/merged":
        raise ValueError("Expected an unmodified local second-stage training report")
    parent_file = folder.parent / name / "trial.json"
    prior = parent_file.read_bytes()
    parent = json.loads(prior)
    if (
        parent["path"] != trained["model"]
        or parent["run"] != name
        or not re.fullmatch(r"Qwen/Qwen3\.5-[49]B", parent["model"])
        or not re.fullmatch(r"[0-9a-f]{40}", parent["revision"])
        or trained["run"] != folder.name
    ):
        raise ValueError("Training source or HF revision mismatch")
    report = {
        **trained,
        "model": parent["model"],
        "revision": parent["revision"],
        "parent_checkpoint": name,
        "training_input": trained["model"],
        "training_input_revision": trained["revision"],
        "parent_trial_sha256": hashlib.sha256(prior).hexdigest(),
        "raw_trial_sha256": hashlib.sha256(raw).hexdigest(),
        "parent_trial": parent,
    }
    with (folder / "e3-raw-trial.json").open("xb") as f:
        f.write(raw)
    tmp = folder / "e3-provenance.json"
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(path)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source")
    p.add_argument("--first-stage", action="store_true")
    p.add_argument("--resume", action="store_true", help="Recover an existing detached export")
    args = p.parse_args()
    source = args.source
    if not re.fullmatch(r"e3-[a-z0-9-]+", source):
        raise ValueError("Expected an E3 source")
    trial = Path("runs") / source
    if not args.first_stage:
        record_lineage(trial)
    run = source + "-fp8"
    folder = trial.parent / run
    call_file = folder / "e3-export-call.json"
    if args.resume:
        if (folder / "conversion.json").exists():
            raise FileExistsError("Export is already complete")
        info = json.loads(call_file.read_text())
        report = modal.FunctionCall.from_id(info["id"]).get(timeout=480)
    else:
        folder.mkdir(exist_ok=False)
        git = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        digest = hashlib.sha256(Path(modal_quantize.__file__).read_bytes()).hexdigest()
        with modal.enable_output(), modal_quantize.app.run(name=run, detach=True):
            call = modal_quantize.export.spawn(source, run, "block")
            info = {"id": call.object_id, "git": git, "exporter_sha256": digest}
            call_file.write_text(json.dumps(info) + "\n")
            report = call.get(timeout=600)
    if (report["run"], report["source"], report["method"]) != (run, source, "block"):
        raise ValueError("Unexpected detached export")
    report.update(git=info["git"], exporter_sha256=info["exporter_sha256"])
    (folder / "conversion.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
