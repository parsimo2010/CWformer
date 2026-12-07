"""Package the validation-selected acoustic model and optional neural text prior."""

import argparse
import json
from pathlib import Path

import torch
from neural_decoder.checkpoint_io import load_checkpoint

from neural_decoder.select_field import digest
from neural_decoder.train_field import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.selection.read_bytes())
    row = report["neural"]
    path = Path(row["path"])
    if digest(path) != row["sha256"] or row["mode"] not in {"greedy", "beam", "lm"} or row.get("focus_mix"):
        raise ValueError("Expected the frozen single-view neural selection")
    snapshot = load_checkpoint(path)
    result = {k: snapshot[k] for k in ("profile", "model_state_dict", "step", "catalog_sha256", "config")}
    result["config"]["inference_chunk_ms"] = 120
    for k in ("members", "second_weight", "parents", "spelling_offset"):
        if k in snapshot:
            result[k] = snapshot[k]
    result["decoder_defaults"] = dict(beam=5 if row["mode"] == "lm" else row["value"])
    if "startup_silence_ms" in row:
        if row["mode"] != "greedy" or row["startup_silence_ms"] not in (0,160):
            raise ValueError("Unsupported development-selected greedy startup")
        result["decoder_defaults"]["startup_silence_ms"] = row["startup_silence_ms"]
    result["source_sha256"] = row["sha256"]
    if row["mode"] == "lm":
        prior = Path(row["text_prior"])
        if digest(prior) != row["prior_sha256"]:
            raise ValueError("The selected text prior has changed")
        result["prior_state"] = torch.load(prior, map_location="cpu", weights_only=True)
        result["decoder_defaults"]["prior_weight"] = row["value"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output)
    load_model(args.output, torch.device("cpu"))
    print(args.output, digest(args.output), result["decoder_defaults"])


if __name__ == "__main__":
    main()
