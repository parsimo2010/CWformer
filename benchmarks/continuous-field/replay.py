"""Replay the frozen continuous-context receiver on both conversation and club sessions."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "greedy-field"))
from results import summarize
from neural_decoder.rf_pairs import sha256


def read(path):
    return json.loads(path.read_bytes())


def measured(path, lock, paced):
    if not path.exists():
        return False
    r = read(path)
    if (
        r["lock"] != sha256(lock)
        or r["paced"] != paced
        or (paced and not r["same_copy_as_unpaced"])
    ):
        raise ValueError(f"A different receiver has already been scored at {path}")
    with path.with_suffix(".jsonl").open(encoding="utf8") as f:
        if sum(1 for _ in f) != r["all"]["cases"]:
            raise ValueError("Incomplete saved replay ledger")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/continuous-field/final"))
    args = p.parse_args()
    root = args.root
    weight = root / "cwformer-field-greedy.pt"
    summary = {}
    pools = [
        (
            "confirmation",
            "confirmation",
            HERE / "confirmation.json",
            Path("runs/continuous-field/originals"),
        ),
        (
            "replication",
            "replication",
            HERE.parent / "receiver-views/replication.json",
            Path("runs/receiver-views/replication/originals"),
        ),
        (
            "20m",
            "published_20m",
            Path("runs/strict-field/20m.json"),
            Path("data/morsedecode-cw"),
        ),
    ]
    for name, kind, ref, audio in pools:
        fast = root / (name + "-unpaced.json")
        lock = root / "frozen" / (kind + "-lock.json")
        if read(lock)["checkpoint"] != sha256(weight) or read(lock)[
            "manifest"
        ] != sha256(ref):
            raise ValueError("Freeze changed before replay")
        base = [
            sys.executable,
            "-m",
            "neural_decoder.field_replay",
            "--checkpoint",
            str(weight),
            "--lock",
            str(lock),
            "--manifest",
            str(ref),
            "--audio-root",
            str(audio),
        ]
        if not measured(fast, lock, False):
            subprocess.run([*base, "--out", str(fast)], check=True)
        if name == "20m":
            summary[name] = {"unpaced": read(fast)["all"]}
        else:
            live = root / (name + "-paced.json")
            if not measured(live, lock, True):
                subprocess.run(
                    [*base, "--out", str(live), "--paced", "--compare", str(fast)],
                    check=True,
                )
            summary[name] = summarize(root, name)
            full = root / (
                "conversation-continuous-turns.json"
                if name == "confirmation"
                else "continuous-turns.json"
            )
            if not full.exists():
                cmd = [
                    sys.executable,
                    str(HERE.parent / "receiver-views/continuous_turns.py"),
                    "--root",
                    str(root),
                    "--checkpoint",
                    str(weight),
                ]
                if name == "confirmation":
                    cmd.append("--conversations")
                subprocess.run(cmd, check=True)
            turns = read(full)["summary"]
            if turns["lock"] != sha256(lock):
                raise ValueError(
                    "Complete-window handoffs belong to a different receiver"
                )
            summary[name]["continuous_windows"] = turns
            comparison = (
                root
                / (
                    "conversation-released-comparison"
                    if name == "confirmation"
                    else "released-comparison"
                )
                / "comparison.json"
            )
            if not comparison.exists():
                cmd = [
                    sys.executable,
                    str(HERE.parent / "receiver-views/baseline.py"),
                    "--root",
                    str(root),
                ]
                if name == "confirmation":
                    cmd.append("--conversations")
                subprocess.run(cmd, check=True)
            prior = read(comparison)
            if prior["selected_lock"] != sha256(lock):
                raise ValueError(
                    "Released-model comparison used different frozen weights"
                )
            summary[name]["released_model"] = prior
        out = root / "results.json"
        tmp = out.with_suffix(".partial")
        tmp.write_bytes((json.dumps(summary, indent=2) + "\n").encode())
        tmp.replace(out)
        print(
            name,
            summary[name].get("gates", summary[name]["unpaced"]["cer"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
