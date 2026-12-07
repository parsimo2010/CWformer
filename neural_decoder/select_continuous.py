"""Select the registered context-study receiver using the training-independent development sessions."""

import argparse
import json
from pathlib import Path

from neural_decoder.checkpoint_io import load_checkpoint
from neural_decoder.continuous_training import CONVERSATIONS, read
from neural_decoder.rf_pairs import sha256
from neural_decoder.select_contests import development, score_candidate
from neural_decoder.select_receiver import ROOT


def development_cohorts(base, root):
    sets = development(base)
    ref = CONVERSATIONS / "development.json"
    data = read(ref)
    audio = root / "originals"
    events = [
        r for r in read(CONVERSATIONS / "sources.json") if r["split"] == "development"
    ]
    if len(events) != 2 or {r["source"] for r in data["cases"]} != {
        r["id"] for r in events
    }:
        raise ValueError("Both development events must contribute")
    for event in events:
        if sha256(audio / event["path"]) != event["playback_sha256"]:
            raise ValueError("Changed conversation development audio")
        name = "conversation-" + event["date"]
        sets[name] = (
            ref,
            {"cases": [r for r in data["cases"] if r["source"] == event["id"]]},
            audio,
        )
    return sets


def conversation_objective(dev):
    conversations = [
        r["cer"] for name, r in dev.items() if name.startswith("conversation-")
    ]
    if len(conversations) != 2:
        raise ValueError("Expected the two registered development conversation dates")
    return (
        0.25 * dev["natural"]["cer"]
        + 0.10 * dev["stress"]["cer"]
        + 0.10 * dev["rf"]["cer"]
        + 0.075 * (dev["new-20m"]["cer"] + dev["new-40m"]["cer"])
        + 0.15 * dev["club"]["cer"]
        + 0.125 * sum(conversations)
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/continuous-field"))
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    original = ROOT / "selection.json"
    base_path = ROOT / "selection-base.json"
    base = read(base_path if base_path.exists() else ROOT / "interim.json")
    # An early development run may predate the second local recording.
    base["inputs"]["new-40m"] = sha256(
        Path("benchmarks/receiver-views/new-40m-valid.json")
    )
    sets = development_cohorts(base, args.root)
    parent = ROOT / "trials/receiver-wide/best.pt"
    paths = [(parent, 0), (Path("runs/v3-publication/cwformer-field-v3-single.pt"), 0)]
    old_rows = base["candidates"]
    if original.exists():
        previous = read(original)
        if previous.get("partial") or len(previous["candidates"]) != 27:
            raise ValueError("Expected the complete previous selection")
        winner = previous["neural"]
        source = Path(winner["path"])
        if winner["sha256"] != sha256(source):
            raise ValueError("Previous winner changed")
        paths.append((source, 0))
        old_rows = previous["candidates"]
    elif not args.partial:
        raise ValueError("Freeze the previous registered comparison first")
    for arm in ("crop", "context", "context-marks"):
        for step in (1500, 3000, 4500):
            path = args.root / "trials" / arm / f"ema-{step}.pt"
            if not path.exists() and args.partial:
                continue
            state = load_checkpoint(path, mmap=True, map_location="meta")
            recipe = state["args"]
            if (
                state["step"] != step
                or recipe["steps"] != 4500
                or recipe["arm"] != arm
                or recipe["seed"] != 921703
                or recipe["parent_sha256"] != sha256(parent)
            ):
                raise ValueError(
                    "Unregistered snapshot in the continuous context comparison"
                )
            paths.append((path, step))
    scores = []
    for path, step in paths:
        prior = next(
            (
                r
                for r in old_rows
                if r["path"] == path.as_posix() and r["sha256"] == sha256(path)
            ),
            None,
        )
        row = score_candidate(path, sets, base, prior)
        dev = row["development"]
        row.update(step=step, continuous_objective=conversation_objective(dev))
        scores.append(row)
        print(
            path,
            row["continuous_objective"],
            {k: v["edits"] for k, v in dev.items()},
            flush=True,
        )
    selected = min(
        scores,
        key=lambda r: (
            r["continuous_objective"],
            r["development"]["natural"]["cer"],
            r["params"],
            r["step"],
        ),
    )
    report = dict(
        partial=args.partial,
        catalog=base["catalog"],
        candidates=scores,
        neural=selected,
        protocol=sha256(CONVERSATIONS / "protocol.md"),
        inputs={k: sha256(v[0]) for k, v in sets.items()},
        previous_selection=sha256(original) if original.exists() else None,
    )
    out = args.root / ("interim.json" if args.partial else "selection.json")
    tmp = out.with_suffix(".partial")
    tmp.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    tmp.replace(out)


if __name__ == "__main__":
    main()
