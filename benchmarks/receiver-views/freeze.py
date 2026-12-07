"""Bind the previously locked sources and one development-selected standalone receiver."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.rf_pairs import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--selection", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    report = json.loads(args.selection.read_bytes())
    if report.get("partial", True) or set(report["inputs"]) != {
        "natural",
        "stress",
        "rf",
        "dec5",
        "new-20m",
        "new-40m",
        "club",
    }:
        raise ValueError(
            "Final selection requires the complete, prospectively specified development comparison"
        )
    reference = HERE / "reference-lock.json"
    if (
        report.get("phase_protocol") != sha256(HERE / "phase-study.md")
        or len(report["candidates"]) != 27
        or report.get("contest_protocol") != sha256(HERE / "contest-study.md")
        or len(set(report.get("contest_finalists", []))) != 5
        or report["neural"]["path"] not in report["contest_finalists"]
    ):
        raise ValueError(
            "Complete the registered receiver and cross-station comparisons before scoring"
        )
    frozen = json.loads(reference.read_bytes())
    for name, expected in frozen["files"].items():
        if sha256(HERE / name) != expected:
            raise ValueError(f"Prospective reference changed after locking {name}")
    subprocess.run(
        [
            sys.executable,
            str(HERE.parent / "greedy-field" / "freeze.py"),
            "--checkpoint",
            str(args.checkpoint),
            "--selection",
            str(args.selection),
            "--out",
            str(args.out),
        ],
        check=True,
    )
    base = json.loads((args.out / "archive-lock.json").read_bytes())
    value = dict(
        base,
        corpus="replication",
        reference_lock=sha256(reference),
        manifest=frozen["files"]["replication.json"],
    )
    dest = args.out / "replication-lock.json"
    if dest.exists() and json.loads(dest.read_bytes()) != value:
        raise ValueError(
            "Choose a new freeze directory for a different replication attempt"
        )
    dest.write_bytes((json.dumps(value, indent=2) + "\n").encode())
    print(value["corpus"], value["manifest"], value["checkpoint"], flush=True)


if __name__ == "__main__":
    main()
