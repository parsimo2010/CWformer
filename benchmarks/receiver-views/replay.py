"""Measure the same single frozen CPU receiver serially on the three field benchmarks."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "greedy-field"))
from results import summarize


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/receiver-views/final"))
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--corpus",
        choices=("replication", "archive", "20m"),
        nargs="+",
        default=["replication", "archive", "20m"],
    )
    args = p.parse_args()
    root = args.root
    sets = {
        "replication": (
            HERE / "replication.json",
            "replication",
            Path("runs/receiver-views/replication/originals"),
        ),
        "archive": (
            HERE.parent / "greedy-field/archive.json",
            "archive",
            Path("runs/strict-field/sources"),
        ),
        "20m": (
            Path("runs/strict-field/20m.json"),
            "published_20m",
            Path("data/morsedecode-cw"),
        ),
    }
    report_path = root / "results.json"
    results = json.loads(report_path.read_bytes()) if report_path.exists() else {}
    for stem in args.corpus:
        manifest, name, audio = sets[stem]
        lock = root / "frozen" / (name + "-lock.json")
        args_base = [
            sys.executable,
            "-m",
            "neural_decoder.field_replay",
            "--checkpoint",
            str(args.checkpoint),
            "--manifest",
            str(manifest),
            "--lock",
            str(lock),
            "--audio-root",
            str(audio),
        ]
        fast, live = (root / f"{stem}-{mode}.json" for mode in ("unpaced", "paced"))
        subprocess.run([*args_base, "--out", str(fast)], check=True)
        subprocess.run(
            [*args_base, "--out", str(live), "--paced", "--compare", str(fast)],
            check=True,
        )
        results[stem] = summarize(root, stem)
        temp = report_path.with_suffix(".partial")
        temp.write_bytes((json.dumps(results, indent=2) + "\n").encode())
        temp.replace(report_path)
        print(stem, results[stem]["gates"], flush=True)
        if stem == "replication":
            subprocess.run(
                [sys.executable, str(HERE / "continuous_turns.py"), "--root", str(root), "--checkpoint", str(args.checkpoint)],
                check=True,
            )
            subprocess.run(
                [sys.executable, str(HERE / "baseline.py"), "--root", str(root)],
                check=True,
            )


if __name__ == "__main__":
    main()
