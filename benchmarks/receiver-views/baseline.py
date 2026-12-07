"""Compare the original acoustic weights on matched session windows after the final freeze."""

import argparse
import itertools
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.rf_pairs import sha256


def read(path):
    return json.loads(path.read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/receiver-views/final"))
    p.add_argument("--conversations", action="store_true")
    args = p.parse_args()
    root = args.root
    stem = "confirmation" if args.conversations else "replication"
    manifest = (
        HERE.parent / "continuous-field/confirmation.json"
        if args.conversations
        else HERE / "replication.json"
    )
    originals = (
        "runs/continuous-field/originals"
        if args.conversations
        else "runs/receiver-views/replication/originals"
    )
    dest = root / (
        "conversation-released-comparison"
        if args.conversations
        else "released-comparison"
    )
    dest.mkdir(exist_ok=True)
    selected_file = root / "frozen" / (stem + "-lock.json")
    selected = read(selected_file)
    measured = read(root / (stem + "-paced.json"))
    if (
        measured["lock"] != sha256(selected_file)
        or not measured["same_copy_as_unpaced"]
    ):
        raise ValueError(
            "The development-selected candidate must be frozen and measured first"
        )
    prior = read(HERE.parent / "greedy-field/workstation/released-greedy-baseline.json")
    source = Path("runs/v3-publication/cwformer-field-v3-single.pt")
    if sha256(source) != prior["source_weights"] or selected["manifest"] != sha256(
        manifest
    ):
        raise ValueError(
            "Expected the pinned v3 single and independent replication manifest"
        )
    row = {
        "path": source.as_posix(),
        "sha256": sha256(source),
        "mode": "greedy",
        "value": 1,
        "startup_silence_ms": prior["development_startup"]["selected"],
    }
    selection = dest / "selection.json"
    selection.write_bytes(
        (
            json.dumps(
                {"neural": row, "development": prior["development_startup"]}, indent=2
            )
            + "\n"
        ).encode()
    )
    package = dest / "released-single.pt"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_decoder.package_field",
            str(selection),
            str(package),
        ],
        check=True,
    )
    lock = {
        **selected,
        "checkpoint": sha256(package),
        "source": row["sha256"],
        "selection": sha256(selection),
        "startup_silence_ms": row["startup_silence_ms"],
        "purpose": "Matched released-model comparison after final freeze",
    }
    file = dest / (stem + "-lock.json")
    file.write_bytes((json.dumps(lock, indent=2) + "\n").encode())
    out = dest / (stem + "-unpaced.json")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "neural_decoder.field_replay",
            "--checkpoint",
            str(package),
            "--manifest",
            str(manifest),
            "--lock",
            str(file),
            "--audio-root",
            originals,
            "--out",
            str(out),
        ],
        check=True,
    )
    a, b = read(out), read(root / (stem + "-unpaced.json"))
    counts = defaultdict(lambda: [0, 0, 0])
    wins = ties = losses = 0
    with (
        out.with_suffix(".jsonl").open(encoding="utf8") as src,
        (root / (stem + "-unpaced.jsonl")).open(encoding="utf8") as hyp,
    ):
        for line, other in zip(src, hyp, strict=True):
            x, y = json.loads(line), json.loads(other)
            if x["id"] != y["id"] or x["expected"] != y["expected"]:
                raise ValueError("Unmatched comparison intervals")
            n = counts[x["source"]]
            n[0] += x["characters"]
            n[1] += x["edits"]
            n[2] += y["edits"]
            wins += x["edits"] > y["edits"]
            ties += x["edits"] == y["edits"]
            losses += x["edits"] < y["edits"]
    sessions = np.array(list(counts.values()))
    if (
        len(sessions) != (6 if args.conversations else 5)
        or not (sessions[:, 0] > 0).all()
    ):
        raise ValueError(
            "Each registered original must contribute reference characters"
        )
    draws = np.array(
        list(itertools.product(range(len(sessions)), repeat=len(sessions)))
    )
    summed = sessions[draws].sum(1)
    interval = np.percentile(
        100 * (summed[:, 2] - summed[:, 1]) / summed[:, 0], [2.5, 97.5]
    ).tolist()
    result = {
        "baseline": a["all"],
        "selected": b["all"],
        "selected_lock": sha256(selected_file),
        "baseline_lock": sha256(file),
        "paired_cases": {"fewer_edits": wins, "equal": ties, "more": losses},
        "sessions": {
            k: {"characters": n[0], "baseline_edits": n[1], "selected_edits": n[2]}
            for k, n in counts.items()
        },
        "paired_delta_percentage_points_cluster_bootstrap_95": interval,
        "selected_cer_percent_cluster_bootstrap_95": np.percentile(
            100 * summed[:, 2] / summed[:, 0], [2.5, 97.5]
        ).tolist(),
        "baseline_cer_percent_cluster_bootstrap_95": np.percentile(
            100 * summed[:, 1] / summed[:, 0], [2.5, 97.5]
        ).tolist(),
        "bootstrap": (
            "Exact resampling of six distinct recording dates with replacement from one receiver archive."
            if args.conversations
            else "Exact resampling of five original sessions with replacement. The sessions came from two operators."
        ),
    }
    (dest / "comparison.json").write_bytes(
        (json.dumps(result, indent=2) + "\n").encode()
    )
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
