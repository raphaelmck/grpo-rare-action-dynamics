"""Collect small pilot outputs and evaluation probabilities, excluding optimizer state."""
import argparse
import io
import tarfile
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser()
    groups = parser.add_mutually_exclusive_group()
    groups.add_argument("--replication", action="store_true")
    groups.add_argument("--mechanism", action="store_true")
    groups.add_argument("--onpolicy", action="store_true")
    groups.add_argument("--transfer", action="store_true")
    groups.add_argument("--anchor", action="store_true")
    groups.add_argument("--copy-anchor", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = Path("results")
    name, count = ("replication", 60) if args.replication else ("pilot", 24)
    if args.mechanism:
        name, count = "mechanism", 80
    if args.onpolicy:
        name, count = "onpolicy", 60
    if args.transfer:
        name, count = "transfer", 60
    if args.anchor:
        name, count = "anchor", 80
    if args.copy_anchor:
        name, count = "copyanchor", 80
    output = Path(f"{name}-data.tar.gz")
    tmp = output.with_suffix(".gz.tmp")
    with tarfile.open(tmp, "w:gz", compresslevel=1) as archive:
        archive.add("manifest.sha256")
        if args.mechanism:
            archive.add("tapes.json")
        for i in range(count):
            path = root / str(i)
            archive.add(path / "run.json")
            archive.add(path / "prompts.json")
            if args.transfer or args.copy_anchor:
                archive.add(path / "generalization.json")
            if args.mechanism and i % 4 == 0:
                archive.add(path / "fork.json")
            state = torch.load(path / "checkpoint.pt", map_location="cpu", mmap=True, weights_only=True)
            panel = state["panel"]
            assert state["config"]["index"] == i and panel.shape == (2400, 128, 3)
            data = panel.numpy().astype("<f4", copy=False).tobytes()
            entry = tarfile.TarInfo(str(path / "panel.f32"))
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    tmp.replace(output)


if __name__ == "__main__":
    main()
