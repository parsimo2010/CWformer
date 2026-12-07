"""Compare retained development checkpoints and final within-run EMAs in CPU FP32."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import torch


def module(name, *args):
    subprocess.run([sys.executable, "-m", "neural_decoder." + name, *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/strict-field"))
    parser.add_argument(
        "--baseline", type=Path, default=Path("runs/v3-publication/cwformer-field-v3-single.pt")
    )
    parser.add_argument("--catalog", type=Path, default=Path("data/morsedecode-cw/corpus.json"))
    parser.add_argument("--challenge", type=Path, default=Path("runs/v3-challenge-valid/cases.json"))
    parser.add_argument(
        "--completed-only", action="store_true", help="Populate cache while later trials train"
    )
    args = parser.parse_args()
    trials = {f"seed-{s}-gap-{g}": 1800 for s in (284113, 837349) for g in ("0.14", "0")}
    trials.update({a: 3000 for a in ["keycode-empirical", "rhythm-empirical", "rhythm-control"]})
    trials.update({"argmax-" + a: 2100 for a in ["control", "edges", "margin"]})
    trials.update({"conditioning-" + a: 3500 for a in ["keycode", "interctc"]})
    paths = [args.baseline]
    for name, steps in trials.items():
        trial = args.run / "train" / name
        log = trial / "log.txt"
        records = (
            [
                record
                for line in log.read_text(encoding="utf8").splitlines()
                if line.startswith("{") and line.endswith("}") and '"valid":' in line
                for record in [json.loads(line)]
                if "step" in record and isinstance(record.get("valid"), dict)
            ]
            if log.exists()
            else []
        )
        last = trial / "last.pt"
        if (
            not records
            or records[-1]["step"] != steps
            or not last.exists()
            or torch.load(last, mmap=True, map_location="cpu", weights_only=True)["step"] != steps
        ):
            if args.completed_only:
                continue
            raise ValueError(f"Trial is incomplete: {trial}")
        ema = trial / "final-ema.pt"
        if not ema.exists() or ema.stat().st_mtime_ns < last.stat().st_mtime_ns:
            module("average_field", ema, last, "--ema")
        paths.extend([trial / "best.pt", ema])
    output = args.run / ("interim-selection.json" if args.completed_only else "selection.json")
    module(
        "select_greedy",
        *paths,
        "--cache",
        args.run / "dev-cache",
        "--catalog",
        args.catalog,
        "--challenge",
        args.challenge,
        "--out",
        output,
    )
    if not args.completed_only:
        module(
            "calibrate_startup",
            "--selection",
            output,
            "--out",
            output,
            "--catalog",
            args.catalog,
            "--challenge",
            args.challenge,
        )


if __name__ == "__main__":
    main()
