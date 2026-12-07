"""Pack deterministic train/validation review channels without exposing the RF source map."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--remaining",
        action="store_true",
        help="All other channels of the training partition",
    )
    args = parser.parse_args()
    survey = json.loads((args.partition / "survey.json").read_bytes())
    records = survey["channels"]
    tiles = sorted({r["start_frame"] for r in records.values()})
    if survey["split"] == "train":
        # Both acoustic reviewers see the same two channels in each source-time stratum.
        picked = {
            tiles[j]
            for j in np.linspace(0, len(tiles) - 1, min(12, len(tiles)), dtype=int)
        }
        selected = [
            k
            for k, r in records.items()
            if r["start_frame"] in picked and r["selection"] in ("strong", "median")
        ]
    else:
        if args.remaining:
            raise ValueError("The complete reserved partition must stay together")
        selected = list(records)
    if args.remaining:
        initial = set(selected)
        selected = [k for k in records if k not in initial]
    folder = args.out / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    for k in selected:
        source = args.partition / "blind" / (k + ".wav")
        if (
            hashlib.sha256(source.read_bytes()).hexdigest()
            != records[k]["reader_sha256"]
        ):
            raise ValueError(f"Survey PCM changed: {k}")
        shutil.copyfile(source, folder / source.name)
    (args.out / "channels.json").write_bytes(
        (json.dumps(sorted(selected)) + "\n").encode()
    )
    print(len(selected), sum(records[k]["seconds"] for k in selected), flush=True)


if __name__ == "__main__":
    main()
