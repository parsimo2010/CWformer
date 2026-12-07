"""Select the final single receiver from the registered acoustic and character-risk continuations."""

import argparse
import json
from pathlib import Path

from filelock import FileLock

from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.continuous_training import read
from neural_decoder.rf_pairs import sha256
from neural_decoder.select_contests import score_candidate
from neural_decoder.select_continuous import conversation_objective, development_cohorts

SOURCE = Path("runs/continuous-field")
ROOT = Path("runs/greedy-risk")
BENCH = Path("benchmarks/greedy-risk")
ARMS = ("mixed", "spacing", "risk")
STEPS = (1500, 4500)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--cache-arm",
        choices=ARMS,
        help="Score only already saved eligible snapshots for this arm",
    )
    args = p.parse_args()
    base = read(Path("runs/receiver-views/selection-base.json"))
    if base["partial"] or len(base["candidates"]) != 23:
        raise ValueError("Expected complete original development inventory")
    sets = development_cohorts(base, SOURCE)
    inputs = {k: sha256(v[0]) for k, v in sets.items()}
    protocol = sha256(BENCH / "protocol.md")
    parent = sha256(SOURCE / "trials/crop/ema-1500.pt")
    scores = []
    for arm in (args.cache_arm,) if args.cache_arm else ARMS:
        for step in STEPS:
            path = ROOT / "trials" / arm / f"ema-{step}.pt"
            if not path.exists() and args.cache_arm:
                continue
            state = load_checkpoint(path, mmap=True, map_location="meta")
            recipe = state["args"]
            refs = recipe["reference_sha256"]
            if (
                state["step"],
                recipe["arm"],
                recipe["seed"],
                recipe["steps"],
                recipe["lr"],
                recipe["parent_sha256"],
                refs["benchmarks/greedy-risk/protocol.md"],
            ) != (step, arm, 741926, 4500, 0.000012, parent, protocol):
                raise ValueError(f"Unregistered acoustic snapshot {path}")
            if arm != "mixed" and refs[
                "benchmarks/greedy-risk/training-gaps.json"
            ] != sha256(BENCH / "training-gaps.json"):
                raise ValueError("Training spacing labels changed")
            with FileLock(str(path) + ".development.lock"):
                row = score_candidate(path, sets, base)
            row.update(
                step=step,
                continuous_objective=conversation_objective(row["development"]),
                incumbent=False,
            )
            scores.append(row)
            print(
                path,
                row["continuous_objective"],
                {k: v["edits"] for k, v in row["development"].items()},
                flush=True,
            )
    if args.cache_arm:
        return
    source = SOURCE / "selection.json"
    prior = read(source)
    if prior["partial"] or len(prior["candidates"]) != 12 or prior["inputs"] != inputs:
        raise ValueError(
            "Expected the complete incumbent selection on identical development sessions"
        )
    incumbent = dict(prior["neural"], incumbent=True)
    if incumbent["sha256"] != sha256(Path(incumbent["path"])) or incumbent[
        "continuous_objective"
    ] != conversation_objective(incumbent["development"]):
        raise ValueError("Incumbent weights or development objective changed")
    scores.append(incumbent)
    winner = min(
        scores,
        key=lambda r: (
            r["continuous_objective"],
            r["development"]["natural"]["cer"],
            r["params"],
            not r["incumbent"],
            r["step"],
        ),
    )
    selection = dict(
        partial=False,
        candidates=scores,
        neural=winner,
        catalog=base["catalog"],
        inputs=inputs,
        protocol=protocol,
        previous_selection=sha256(source),
    )
    out = ROOT / "selection.json"
    tmp = out.with_suffix(".partial")
    tmp.write_bytes((json.dumps(selection, indent=2) + "\n").encode())
    tmp.replace(out)


if __name__ == "__main__":
    main()
