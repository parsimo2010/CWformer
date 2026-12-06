"""Choose one acoustic checkpoint on the two development manifests."""

import argparse
import hashlib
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
    parser.add_argument(
        "--cache", type=Path, help="Reuse development scores keyed by complete input identities"
    )
    args = parser.parse_args()
    clips, meta = catalog(args.catalog)
    valid = [c for c in clips if c.split == "valid"]
    stress, _ = load_challenge(args.challenge, meta["sha256"], "valid")
    valid_ids = {c.id for c in valid}
    for case in json.loads(args.challenge.read_bytes())["cases"]:
        if case["parent"] not in valid_ids or (case["rival"] and case["rival"] not in valid_ids):
            raise ValueError("Stress-case parent or interference source outside development")
    source_dir = Path(__file__).resolve().parent
    dependencies = [
        "select_greedy",
        "field_eval",
        "field_data",
        "train_field",
        "cwformer",
        "dual_frontend",
        "conformer",
        "carrier_encoder",
        "morse_head",
        "rope",
        "greedy_receiver",
    ]
    code = hashlib.sha256(
        "".join(digest(source_dir / (name + ".py")) for name in dependencies).encode()
    ).hexdigest()
    rows = []
    for checkpoint in args.checkpoints:
        sha = digest(checkpoint)
        key = "|".join(
            [sha, meta["sha256"], digest(args.challenge), str(torch.__version__), code, "cpu-fp32-2x1"]
        )
        cached = args.cache / (hashlib.sha256(key.encode()).hexdigest() + ".json") if args.cache else None
        if cached and cached.exists():
            scores = json.loads(cached.read_bytes())
        else:
            model = acoustic_model(checkpoint)
            scores = {}
            for split, path, subset in [
                ("natural", args.catalog, valid),
                ("stress", args.challenge, stress),
            ]:
                scores[split] = score(subset, batch(path, subset, model, 1))["all"]
            if digest(checkpoint) != sha:
                raise ValueError(f"Checkpoint changed during evaluation: {checkpoint}")
            if cached:
                cached.parent.mkdir(parents=True, exist_ok=True)
                cached.write_text(json.dumps(scores), encoding="utf8")
        objective = 0.7 * scores["natural"]["cer"] + 0.3 * scores["stress"]["cer"]
        rows.append(
            {
                "path": checkpoint.as_posix(),
                "sha256": sha,
                "mode": "greedy",
                "value": 1,
                "development": scores,
                "objective": objective,
            }
        )
        print(checkpoint, scores["natural"]["edits"], scores["stress"]["edits"], objective, flush=True)
    winner = min(rows, key=lambda r: (r["objective"], r["development"]["natural"]["cer"]))
    report = {
        "catalog": meta["sha256"],
        "stress_sha256": digest(args.challenge),
        "torch": str(torch.__version__),
        "device": "cpu",
        "precision": "float32",
        "candidates": rows,
        "neural": winner,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
