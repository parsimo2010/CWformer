"""Replay the identical frozen model on all three independent RF origins and complete receiver windows."""

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "continuous-field"))
from replay import measured, summarize
from native_coverage import continuous_coverage
from neural_decoder.rf_pairs import sha256


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/local-carriers/final"))
    root = p.parse_args().root
    ref = HERE / "rf-reference.json"
    lock = root / "frozen/rf-lock.json"
    model = root / "cwformer-field-greedy.pt"
    manifest = json.loads(ref.read_bytes())
    record = json.loads(lock.read_bytes())
    if record["manifest"] != sha256(ref) or record["checkpoint"] != sha256(model):
        raise ValueError("Different acoustic weights or RF cases")
    fast = root / "rf-unpaced.json"
    for paced in (False, True):
        out = root / ("rf-paced.json" if paced else "rf-unpaced.json")
        if not measured(out, lock, paced):
            args = [
                sys.executable,
                "-m",
                "neural_decoder.field_replay",
                "--checkpoint",
                str(model),
                "--lock",
                str(lock),
                "--manifest",
                str(ref),
                "--audio-root",
                "runs/local-carriers/rf-holdout/audio",
                "--out",
                str(out),
            ]
            if paced:
                args.extend(("--paced", "--compare", str(fast)))
            subprocess.run(args, check=True)
    summary = summarize(root, "rf")
    full = root / "rf-continuous-turns.json"
    if not full.is_file():
        subprocess.run(
            [
                sys.executable,
                str(HERE.parent / "receiver-views/continuous_turns.py"),
                "--rf",
                "--root",
                str(root),
                "--checkpoint",
                str(model),
            ],
            check=True,
        )
    windows = json.loads(full.read_bytes())
    if windows["summary"]["lock"] != sha256(lock):
        raise ValueError("Complete-window timing belongs to a different configuration")
    summary["uninterrupted_windows"] = windows["summary"]
    coverage = continuous_coverage(manifest, windows)
    (root / "rf-uninterrupted-coverage.json").write_bytes(
        (json.dumps(coverage, indent=2) + "\n").encode()
    )
    summary["uninterrupted_timing"] = {k: v for k, v in coverage.items() if k != "keys"}
    per_source = json.loads(fast.read_bytes())["slices"]
    sessions = np.array(
        [
            [per_source[s]["edits"], per_source[s]["characters"]]
            for s in manifest["sources"]
        ]
    )
    draws = np.array(
        list(itertools.product(range(len(sessions)), repeat=len(sessions)))
    )
    totals = sessions[draws].sum(1)
    valid = totals[:, 1] > 0
    summary["cer_percent_original_session_bootstrap_95"] = np.percentile(
        100 * totals[valid, 0] / totals[valid, 1], [2.5, 97.5]
    ).tolist()
    (root / "rf-results.json").write_bytes(
        (json.dumps(summary, indent=2) + "\n").encode()
    )
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
