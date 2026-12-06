"""Choose one acoustic checkpoint on the two development manifests."""

import argparse
import json
from pathlib import Path

import torch

from neural_decoder.field_challenge import load_challenge
from neural_decoder.field_data import catalog
from neural_decoder.field_eval import batch, score
from neural_decoder.greedy_receiver import acoustic_model
from neural_decoder.select_field import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path, nargs="+", help="List the published baseline first")
    parser.add_argument("--catalog", type=Path, default=Path("data/morsedecode-cw/corpus.json"))
    parser.add_argument("--challenge", type=Path, default=Path("runs/v3-challenge-valid/cases.json"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    clips, meta = catalog(args.catalog)
    valid = [c for c in clips if c.split == "valid"]
    stress, _ = load_challenge(args.challenge, meta["sha256"], "valid")
    valid_ids = {c.id for c in valid}
    for case in json.loads(args.challenge.read_bytes())["cases"]:
        if case["parent"] not in valid_ids or (case["rival"] and case["rival"] not in valid_ids):
            raise ValueError("Stress-case parent or interference source outside development")
    rows = []
    for checkpoint in args.checkpoints:
        model = acoustic_model(checkpoint)
        scores = {}
        for key, path, subset in [("natural", args.catalog, valid), ("stress", args.challenge, stress)]:
            scores[key] = score(subset, batch(path, subset, model, 1))["all"]
        objective = .7 * scores["natural"]["cer"] + .3 * scores["stress"]["cer"]
        rows.append(dict(path=checkpoint.as_posix(), sha256=digest(checkpoint), mode="greedy", value=1,
                         development=scores, objective=objective))
        print(checkpoint, scores["natural"]["edits"], scores["stress"]["edits"], objective, flush=True)
    winner = min(rows, key=lambda r: (r["objective"], r["development"]["natural"]["cer"]))
    report = dict(catalog=meta["sha256"], stress_sha256=digest(args.challenge), torch=str(torch.__version__),
                  device="cpu", precision="float32", candidates=rows, neural=winner)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
