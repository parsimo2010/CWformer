"""Choose a cold-start acoustic state on complete natural and perturbed development sessions."""

import argparse
import io
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from neural_decoder.field_challenge import load_challenge
from neural_decoder.field_data import catalog
from neural_decoder.field_eval import score
from neural_decoder.greedy_receiver import acoustic_model, receive_file
from neural_decoder.select_field import digest


def setup(checkpoint):
    global network
    network = acoustic_model(checkpoint)


def evaluate(task):
    split, path, name = task
    copies = {}
    for initial_ms in (0, 160):
        network.decoder_defaults = {"beam": 1, "startup_silence_ms": initial_ms}
        sink = io.StringIO()
        receive_file(network, path, sink)
        copies[initial_ms] = sink.getvalue()
    return split, name, copies


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--catalog", type=Path, default=Path("data/morsedecode-cw/corpus.json"))
    parser.add_argument(
        "--challenge", type=Path, default=Path("runs/v3-challenge-valid/cases.json")
    )
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    report = json.loads(args.selection.read_bytes())
    row = report["neural"]
    checkpoint = Path(row["path"])
    if row["sha256"] != digest(checkpoint) or row["mode"] != "greedy" or row["value"] != 1:
        raise ValueError("Development acoustic selection does not match checkpoint")
    clips, meta = catalog(args.catalog)
    valid = [c for c in clips if c.split == "valid"]
    challenge, _ = load_challenge(args.challenge, meta["sha256"], "valid")
    parts = [("natural", args.catalog, valid), ("stress", args.challenge, challenge)]
    tasks = [
        (split, path.parent / "audio" / (c.id + ".wav"), c.id)
        for split, path, subset in parts
        for c in subset
    ]
    guesses = {ms: {split: {} for split, _, _ in parts} for ms in (0, 160)}
    with ProcessPoolExecutor(args.workers, initializer=setup, initargs=(checkpoint,)) as workers:
        for split, name, copies in workers.map(evaluate, tasks, chunksize=2):
            for ms, text in copies.items():
                guesses[ms][split][name] = text
    options = []
    if "scoring" in report:
        from neural_decoder import verified_cw as cw
        from neural_decoder.select_field5 import scoring_lock

        if report["scoring"] != scoring_lock():
            raise ValueError("Startup scoring amendment mismatch")
        rules = cw.rules()
    for ms, outputs in guesses.items():
        scores = {split: score(subset, outputs[split])["all"] for split, _, subset in parts}
        retained = {}
        if "scoring" in report:
            retained["strict"] = scores
            scores = {}
            for split, _, subset in parts:
                cases, predictions, _, _ = cw.evaluated(subset, outputs[split], rules[split])
                scores[split] = score(cases, predictions)["all"]
        objective = 0.7 * scores["natural"]["cer"] + 0.3 * scores["stress"]["cer"]
        options.append(
            {"startup_silence_ms": ms, "scores": scores, "objective": objective, **retained}
        )
    choice = min(
        options,
        key=lambda r: (r["objective"], r["scores"]["natural"]["cer"], r["startup_silence_ms"]),
    )
    row["startup_silence_ms"] = choice["startup_silence_ms"]
    report["startup_development"] = {
        "options": options,
        "selected": choice["startup_silence_ms"],
        "catalog": meta["sha256"],
        "challenge": digest(args.challenge),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(args.out.suffix + ".tmp")
    temporary.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    temporary.replace(args.out)
    print(json.dumps(report["startup_development"]), flush=True)


if __name__ == "__main__":
    main()
