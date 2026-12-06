"""Choose checkpoint and decoding width on validation, then score unseen audio."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from neural_decoder.field_data import catalog
from neural_decoder.field_eval import batch, batched_scores, score, streaming, transcribe
from neural_decoder.train_field import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", required=True, type=Path)
    p.add_argument("--classical", required=True, type=Path, help="MorseDecode JSONL predictions")
    p.add_argument("--out", required=True, type=Path)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", action="append", type=Path)
    source.add_argument("--selection-report", type=Path, help="Reuse an existing validation-only selection")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--timing-clips", type=int, default=36)
    p.add_argument("--valid-only", action="store_true", help="Do not open stored evaluation clips")
    args = p.parse_args()
    if min(args.threads, args.timing_clips) < 1:
        p.error("Thread and timing clip counts must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    clips, meta = catalog(args.catalog)
    valid = [c for c in clips if c.split == "valid"]
    classic = {row["id"]: row["text"] for row in (json.loads(x) for x in args.classical.read_text(
        encoding="utf-8-sig").splitlines())}
    candidates = []
    device = torch.device("cpu")
    for path in args.checkpoint or ():
        with path.open("rb") as weight_file:
            digest = hashlib.file_digest(weight_file, "sha256").hexdigest()
        model = load_model(path, device)
        logits = dict(batched_scores(args.catalog, valid, model))
        grid = [(1, 0, 0), (5, 0, 0), (1, 0, -.9), (1, 0, .9), (1, -.8, 0), (1, .8, 0)]
        for width, blank_bias, space_bias in grid:
            guesses = {i: transcribe(x, model, width, blank_bias, space_bias) for i, x in logits.items()}
            stats = score(valid, guesses)
            candidate = {"checkpoint": str(path), "beam": width, "blank_bias": blank_bias, "space_bias": space_bias,
                         "valid": stats, "sha256": digest}
            candidates.append(candidate)
            print(json.dumps({k: candidate[k] for k in ("checkpoint", "beam", "blank_bias", "space_bias")}
                             | {"valid": stats["all"]}), flush=True)
    if args.selection_report:
        prior = json.loads(args.selection_report.read_text(encoding="utf-8"))
        selected, candidates = prior["selected"], prior["candidates"]
        with Path(selected["checkpoint"]).open("rb") as weight_file:
            digest = hashlib.file_digest(weight_file, "sha256").hexdigest()
        if "test" in prior or prior["catalog"]["sha256"] != meta["sha256"] or digest != selected["sha256"]:
            raise ValueError("Use a matching validation-only report and the exact checkpoint it selected")
    else:
        selected = min(candidates, key=lambda x: (x["valid"]["all"]["edits"], x["beam"],
                                                 abs(x["blank_bias"]) + abs(x["space_bias"])))
    report = {"catalog": meta, "threads": args.threads, "candidates": candidates, "selected": selected,
              "classical": {"valid": score(valid, classic)}}

    if not args.valid_only:
        # The candidate and search settings are fixed before reading any test audio.
        model = load_model(selected["checkpoint"], device)
        bias = dict(blank_bias=selected["blank_bias"], space_bias=selected["space_bias"])
        for name in ("test", "original_holdout"):
            examples = [c for c in clips if c.split == name]
            guesses = batch(args.catalog, examples, model, selected["beam"], **bias)
            report[name] = score(examples, guesses)
            report["classical"][name] = score(examples, classic)
            (args.out / f"{name}-predictions.jsonl").write_text("".join(json.dumps({"id": c.id, "text": guesses[c.id]})
                        + "\n" for c in examples), encoding="utf-8")
            if name == "test":
                idx = np.linspace(0, len(examples)-1, min(len(examples), args.timing_clips), dtype=int)
                small = [examples[i] for i in idx]
                playback, timing = streaming(args.catalog, small, model, selected["beam"], 120, **bias)
                report["streaming_timing"] = timing | {
                    "clips": len(small), "differs_from_batched_transcript": sum(
                        playback[c.id].strip() != guesses[c.id].strip() for c in small)}
    path = args.out / "comparison.json"
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    main()
