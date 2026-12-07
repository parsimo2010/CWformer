"""Replay the released single receiver on the two independent corpora without training assets."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONVERSATIONS = HERE.parent / "continuous-field"
CLUB = HERE.parent / "receiver-views"
sys.path.insert(0, str(CONVERSATIONS))
from acquire import acquire, render
from native_coverage import continuous_coverage
from replay import measured, summarize
from received_pool import measure, read, reference, sha, whole_windows


def run(*args):
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def bind(root, name, checkpoint, manifest):
    published = HERE / "workstation" / (name + "-lock.json")
    frozen = read(published)
    if frozen["checkpoint"] != checkpoint or frozen["manifest"] != sha(manifest):
        raise ValueError(
            "The checkpoint or references differ from the published configuration"
        )
    dest = root / "frozen" / published.name
    if dest.exists() and dest.read_bytes() != published.read_bytes():
        raise ValueError(f"Another configuration already occupies {dest}")
    if not dest.exists():
        dest.write_bytes(published.read_bytes())
    return dest


def prepare(name, manifest):
    if name == "confirmation":
        parent = Path("runs/continuous-field")
        mapping = parent / name / "map.json"
        originals = parent / "originals"
    else:
        parent = Path("runs/receiver-views/replication")
        mapping = parent / "map.json"
        originals = parent / "originals"
    if not mapping.exists() or any(
        not (originals / r["path"]).exists() for r in manifest["files"]
    ):
        if name == "confirmation":
            originals.mkdir(parents=True, exist_ok=True)
            dates = [
                r for r in read(CONVERSATIONS / "sources.json") if r["split"] == name
            ]
            render(parent, [acquire(parent, d) for d in dates])
        else:
            run(CLUB / "prepare_replication.py", "--out", parent)
    if read(mapping) != manifest["reviewed_windows"]:
        raise ValueError("Receiver windows differ from the locked field inputs")
    return originals


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/released-greedy-benchmark"))
    p.add_argument(
        "--historical-audio",
        type=Path,
        help="Pinned companion benchmarks/cw directory for the 1,174-clip regression",
    )
    args = p.parse_args()
    root = args.out
    (root / "frozen").mkdir(parents=True, exist_ok=True)
    weight_hash = sha(args.checkpoint)
    reports = {}
    for name, folder in (("confirmation", CONVERSATIONS), ("replication", CLUB)):
        manifest = folder / (name + ".json")
        lock = bind(root, name, weight_hash, manifest)
        labels = read(manifest)
        audio = prepare(name, labels)
        base = (
            "-m",
            "neural_decoder.field_replay",
            "--checkpoint",
            args.checkpoint,
            "--manifest",
            manifest,
            "--lock",
            lock,
            "--audio-root",
            audio,
        )
        fast = root / (name + "-unpaced.json")
        if not measured(fast, lock, False):
            run(*base, "--out", fast)
        live = root / (name + "-paced.json")
        if not measured(live, lock, True):
            run(*base, "--out", live, "--paced", "--compare", fast)
        reports[name] = summarize(root, name)
        prefix = "conversation-continuous" if name == "confirmation" else "continuous"
        turns = root / (prefix + "-turns.json")
        if not turns.exists():
            extra = ["--conversations"] if name == "confirmation" else []
            run(
                CLUB / "continuous_turns.py",
                "--root",
                root,
                "--checkpoint",
                args.checkpoint,
                *extra,
            )
        continuous = read(turns)
        handoffs = continuous["summary"]
        if handoffs["lock"] != sha(lock):
            raise ValueError("Uninterrupted replay used another configuration")
        reports[name]["continuous_windows"] = handoffs
        coverage = continuous_coverage(labels, continuous)
        reports[name]["continuous_coverage"] = {
            k: v for k, v in coverage.items() if k != "keys"
        }
    pool = reference()
    reports["received_only"] = measure(root, pool)
    reports["received_only"]["continuous_windows"] = whole_windows(root, pool)
    if args.historical_audio:
        manifest = HERE / "published-20m.json"
        lock = bind(root, "published_20m", weight_hash, manifest)
        fast = root / "20m-unpaced.json"
        if not measured(fast, lock, False):
            run(
                "-m",
                "neural_decoder.field_replay",
                "--checkpoint",
                args.checkpoint,
                "--manifest",
                manifest,
                "--lock",
                lock,
                "--audio-root",
                args.historical_audio,
                "--out",
                fast,
            )
        reports["historical_20m"] = read(fast)["all"]
    (root / "release-benchmark.json").write_bytes(
        (json.dumps(reports, indent=2) + "\n").encode()
    )
    print(json.dumps({k: v.get("all_three", v.get("cer")) for k, v in reports.items()}))


if __name__ == "__main__":
    main()
