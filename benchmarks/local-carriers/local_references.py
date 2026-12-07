"""Adjudicate both extra training bands using the frozen anonymous acoustic reads."""

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.rf_pairs import sha256
from neural_decoder.session_training import training_survey


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reader-a", type=Path)
    p.add_argument("--reader-b", type=Path)
    root = Path("runs/local-carriers")
    args = p.parse_args()
    combined = None
    if bool(args.reader_a) != bool(args.reader_b):
        p.error("Supply both independent reads")
    if args.reader_a:
        a = json.loads(args.reader_a.read_bytes())
        b = json.loads(args.reader_b.read_bytes())
        by_id = {r["id"]: r for r in a["channels"]}
        if len(by_id) != len(a["channels"]) or by_id.keys() != b["files"].keys():
            raise ValueError("Incomplete or repeated anonymous inputs")
        combined = by_id, b["files"]
    found = set()
    for band in ("new-20m", "new-40m"):
        folder = root / band
        survey = training_survey(folder)
        if survey["source_survey_sha256"] != sha256(
            Path("runs") / band / "train/survey.json"
        ):
            raise ValueError("Parent training survey changed")
        ids = sorted(survey["channels"])
        bundle = HERE / (band + "-reads.json.gz")
        if combined:
            first, second = combined
            data = {
                "a": {"channels": [first[i] for i in ids]},
                "b": {"files": {i: second[i] for i in ids}},
                "original_reader_hashes": [
                    sha256(args.reader_a),
                    sha256(args.reader_b),
                ],
            }
            body = gzip.compress(
                json.dumps(data, separators=(",", ":")).encode(), mtime=0
            )
            if bundle.exists() and bundle.read_bytes() != body:
                raise ValueError("A different set of frozen reads already exists")
            bundle.write_bytes(body)
        subprocess.run(
            [
                sys.executable,
                str(HERE.parent / "receiver-views/reference.py"),
                "--all-training",
                "--root",
                str(folder),
                "--reads",
                str(bundle),
                "--out",
                str(HERE / (band + "-train.json")),
            ],
            check=True,
        )
        found.update(ids)
    if combined and found != set(combined[0]):
        raise ValueError(
            "The additional receiver surveys must account for every reader input"
        )


if __name__ == "__main__":
    main()
