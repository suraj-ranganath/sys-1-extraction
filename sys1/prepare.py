"""Rebuild the synthetic training inputs for both released checkpoints, CPU only."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from .practice import verify


def check(file: Path, expected: dict) -> None:
    data = file.read_bytes()
    if (
        len(data.splitlines()) != expected["examples"]
        or hashlib.sha256(data).hexdigest() != expected["sha256"]
    ):
        raise ValueError(f"{file} differs from the training manifest. Move it aside and retry.")
    print(f"Verified {file} ({expected['examples']} examples)", flush=True)


def prepare() -> None:
    verify()
    folder = Path("data")
    manifest = json.loads(Path("experiments/training-files.json").read_text())

    def run(module: str, *args: str | Path) -> None:
        subprocess.run([sys.executable, "-m", f"sys1.{module}", *args], check=True)

    # All generators use fixed seeds. Check existing inputs before writing anything.
    for name, expected in manifest.items():
        if (folder / name).exists():
            check(folder / name, expected)

    def build(name: str, module: str, *args: str | Path) -> None:
        dest = folder / f"{name}.jsonl"
        if not dest.exists():
            run(module, *args)
            check(dest, manifest[dest.name])

    build("e3-real", "documents", folder / "e3-real.jsonl")
    with TemporaryDirectory(dir=folder) as tmp:
        twins = Path(tmp) / "pairs"
        if not (folder / "e4-stage-wide.jsonl").exists():
            run("contrast_pairs", twins, "--absent", "0.5")
            build(
                "e4-stage-wide",
                "contrast_mix",
                folder / "e4-stage-wide.jsonl",
                "--variant",
                "stage-wide",
                "--twins",
                twins,
            )
        build("e3-correct", "corrections", folder / "e3-correct.jsonl")
        build("e3-slip9", "ocr", folder / "e3-slip9.jsonl")
        build(
            "e4-nulls",
            "missing_values",
            Path(tmp) / "nulls",
            "--stage",
            folder / "e4-nulls.jsonl",
            "--replay",
            folder / "e3-real.jsonl",
        )
    build("e2-bank", "bank", folder / "e2-bank.jsonl")
    build("contracts9-v2", "contracts", folder / "contracts9-v2.jsonl")
    build("sprint9", "sprint")


if __name__ == "__main__":
    prepare()
