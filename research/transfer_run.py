"""Run the paired synthetic transfer probe through the original batched Modal worker."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import modal

import modal_mine
from sys1.mining import requests
from sys1.transfer_probe import probe


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint")
    args = p.parse_args()
    name = args.checkpoint
    if not re.fullmatch(r"[a-z0-9-]+", name) or modal_mine.GPU != "RTX-PRO-6000":
        raise ValueError("Require a local checkpoint name and RTX-PRO-6000")
    folder = Path("runs") / ("e3-transfer-" + name)
    folder.mkdir(exist_ok=False)
    tasks = requests(list(probe()))
    assert len(tasks) == 96 and all([m["role"] for m in t] == ["system", "user"] for _, t in tasks)
    cfg = {
        "checkpoint": name,
        "source": "e3-transfer",
        "requested_gpu": modal_mine.GPU,
        "n": len(tasks),
        "sha256": hashlib.sha256(json.dumps(tasks).encode()).hexdigest(),
        "worker_sha256": hashlib.sha256(Path(modal_mine.__file__).read_bytes()).hexdigest(),
    }
    (folder / "config.json").write_text(json.dumps(cfg, indent=2))
    with (
        (folder / "outputs.jsonl").open("x") as out,
        modal.enable_output(),
        modal_mine.app.run(name=folder.name, detach=True),
    ):
        for batch in modal_mine.predict.remote_gen(tasks, name, 512):
            for record in batch:
                print(json.dumps(record, ensure_ascii=False), file=out)
            out.flush()
            print("Finished", len(batch))


if __name__ == "__main__":
    main()
