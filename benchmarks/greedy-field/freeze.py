"""Bind a development-selected, packaged single network to both pre-locked references."""

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural_decoder.greedy_receiver import CHUNK_MS, THREADS
from neural_decoder.select_field import digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--published", type=Path, default=Path("runs/strict-field/20m.json"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    folder = Path(__file__).resolve().parent
    lock = json.loads((folder / "reference-lock.json").read_bytes())
    for name, expected in lock["files"].items():
        if digest(folder / name) != expected:
            raise ValueError(f"A pre-locked reference changed: {name}")
    winner = json.loads(args.selection.read_bytes())["neural"]
    defaults = {"beam": 1}
    if "startup_silence_ms" in winner:
        defaults["startup_silence_ms"] = winner["startup_silence_ms"]
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (
        ckpt.get("source_sha256") != winner["sha256"]
        or winner["mode"] != "greedy"
        or ckpt.get("decoder_defaults") != defaults
        or "prior_state" in ckpt
        or "members" in ckpt
        or ckpt.get("profile") == "ensemble"
    ):
        raise ValueError("Package differs from the standalone greedy development winner")
    shared = {
        "checkpoint": digest(args.checkpoint),
        "startup_silence_ms": defaults.get("startup_silence_ms", 0),
        "startup_protocol": digest(folder / "startup-study.md"),
        "source": winner["sha256"],
        "selection": digest(args.selection),
        "reference_lock": digest(folder / "reference-lock.json"),
        "beam": 1,
        "chunk_ms": CHUNK_MS,
        "threads": THREADS,
        "interop_threads": 1,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "soundfile": sf.__version__,
        "libsndfile": sf.__libsndfile_version__,
        "python": platform.python_version(),
        "runtime": "PyTorch CPU FP32",
        "code_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for name, manifest in [("archive", folder / "archive.json"), ("published_20m", args.published)]:
        sha = digest(manifest)
        if sha != lock[name + "_manifest_sha256"]:
            raise ValueError(f"Reference changed since lock: {name}")
        result = dict(**shared, corpus=name, manifest=sha)
        path = args.out / (name + "-lock.json")
        if path.exists() and json.loads(path.read_bytes()) != result:
            raise ValueError(f"Choose a new output directory for a different configuration: {path}")
        path.write_bytes((json.dumps(result, indent=2) + "\n").encode())
        print(name, sha, shared["checkpoint"])


if __name__ == "__main__":
    main()
