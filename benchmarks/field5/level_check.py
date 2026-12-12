"""Isolate the effect of past-only gain correction with identical v4 weights on development."""

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.level_control import LevelControlledReceiver
from neural_decoder.rf_pairs import sha256
from neural_decoder.select_field5 import (
    V4,
    old_cohorts,
    predict,
    prepare,
    read,
    summarize,
)
from neural_decoder.train_field import make_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "causal-gain.json")
    parser.add_argument("--reference", type=float, help="Natural log of target peak power")
    args = parser.parse_args()
    if args.reference is not None and args.out == HERE / "causal-gain.json":
        parser.error("Choose a separate output for the changed calibration")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parent = read(V4)["neural"]
    path = Path(parent["path"])
    if sha256(path) != parent["sha256"]:
        raise ValueError("Changed single receiver")
    snapshot = load_checkpoint(path)
    if snapshot["profile"] != "receiver":
        raise ValueError("Expected the single v4 wide receiver")
    weights = snapshot["model_state_dict"]
    sets = old_cohorts()
    baseline = read(HERE / "incumbent.json")
    if baseline["sha256"] != parent["sha256"]:
        raise ValueError("Changed incumbent")
    metrics = {}
    model = make_model("receiver-level", weights).eval()
    if args.reference is not None:
        (layer,) = [x for x in model.modules() if isinstance(x, LevelControlledReceiver)]
        layer.reference = args.reference
    for name in ["minus36", "natural", "stress", "club", "new-20m", "new-40m"]:
        pred = predict(model, prepare(name, sets[name]))
        obs = summarize(name, sets[name], pred)
        b = baseline["development"][name]
        if (obs["clips"], obs["characters"]) != (b["clips"], b["characters"]):
            raise ValueError("Mismatched cohort")
        metrics[name] = dict(previous=b, level=obs)
        print(name, b["edits"], obs["edits"], obs["characters"], flush=True)
    report = dict(
        parent=parent["sha256"],
        metrics=metrics,
        method="receiver-level",
        layer=sha256(Path("neural_decoder/level_control.py")),
    )
    if args.reference is not None:
        report["reference"] = args.reference
    args.out.write_bytes((json.dumps(report, sort_keys=True, indent=2) + "\n").encode())


if __name__ == "__main__":
    main()
