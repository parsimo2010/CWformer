"""Measure incoming Morse on entire original receiver windows, including all uncertain gaps."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.field_replay import symbols
from neural_decoder.greedy_receiver import acoustic_model, receive_file
from neural_decoder.rf_pairs import sha256


def read(path):
    return json.loads(path.read_bytes())


def prefix_delivery(keys, events, start):
    """First contiguous three-symbol copy whose permanent emissions follow their final marks within 800 ms."""
    stream = [
        (token, start + e["wall_s"])
        for e in events
        if not e["eof"]
        for token in symbols(e["text"])
    ]
    expected = [c["symbol"] for c in keys]
    for i in range(len(stream) - len(keys) + 1):
        part = stream[i : i + len(keys)]
        if [x[0] for x in part] != expected:
            continue
        delays = [1000 * (time - key["end"]) for (_, time), key in zip(part, keys)]
        if all(0 <= delay < 800 for delay in delays):
            return delays
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--conversations", action="store_true", help="Measure the six independent conversation dates")
    mode.add_argument("--rf", action="store_true", help="Measure the three observing-station I/Q sessions")
    args = p.parse_args()
    root = args.root
    stem = "confirmation" if args.conversations else "replication"
    parent = Path("runs/continuous-field/confirmation" if args.conversations else "runs/receiver-views/replication")
    originals = (parent.parent if args.conversations else parent) / "originals"
    ref_file = HERE.parent / "continuous-field/confirmation.json" if args.conversations else HERE / "replication.json"
    if args.rf:
        stem = "rf"
        parent = Path("runs/local-carriers/rf-holdout")
        originals = parent / "audio"
        ref_file = HERE.parent / "local-carriers/rf-reference.json"
    lock_file = root / "frozen" / (stem + "-lock.json")
    lock = read(lock_file)
    scored = read(root / (stem + "-paced.json"))
    if (
        lock["checkpoint"] != sha256(args.checkpoint)
        or lock["manifest"] != sha256(ref_file)
        or scored["lock"] != sha256(lock_file)
        or not scored["same_copy_as_unpaced"]
    ):
        raise ValueError(
            "Measure the frozen primary receiver before continuous-window replay"
        )
    manifest = read(ref_file)
    mapping = read(parent / "map.json")
    expected = {r["path"]: r["sha256"] for r in manifest["files"]}
    if (
        set(mapping) != set(manifest["reviewed_windows"])
        or mapping != manifest["reviewed_windows"]
    ):
        raise ValueError("Original sampling windows differ from the acoustic reference")
    for name, digest in expected.items():
        if sha256(originals / name) != digest:
            raise ValueError("Original audio changed")
    model = acoustic_model(args.checkpoint)
    copies = {}
    for paced in (False, True):
        mode = "paced" if paced else "unpaced"
        rows = {}
        prefix = "rf-continuous" if args.rf else "conversation-continuous" if args.conversations else "continuous"
        with (root / (prefix + "-" + mode + ".txt")).open(
            "w", encoding="utf8"
        ) as output:
            for name, window in sorted(mapping.items()):
                r = receive_file(
                    model,
                    originals / window["path"],
                    output,
                    start=window["start"],
                    end=window["end"],
                    channel=window["channel"],
                    paced=paced,
                    record=True,
                )
                rows[name] = {
                    "seconds": r.seconds,
                    "elapsed": r.elapsed,
                    "emissions": r.events,
                }
                output.write("\n")
        copies[mode] = rows
    if any(
        [e["text"] for e in copies["paced"][k]["emissions"]]
        != [e["text"] for e in r["emissions"]]
        for k, r in copies["unpaced"].items()
    ):
        raise ValueError("Pacing changed a complete window's delivered text")
    with (root / (stem + "-paced.jsonl")).open(encoding="utf8") as f:
        passages = {r["id"]: r for r in map(json.loads, f)}
    turns = []
    for case in manifest["cases"]:
        window = mapping[case["window"]]
        for idx in case["handoffs"]:
            next_sender = next((i for i in case["handoffs"] if i > idx), len(case["characters"]))
            keys = case["characters"][idx : min(idx + 3, next_sender)]
            if len(keys) != 3:
                continue
            passage = passages[case["id"]]
            turns.append(
                dict(
                    case=case["id"],
                    index=idx,
                    expected=[c["symbol"] for c in keys],
                    station_mode=keys[0]["station_mode"],
                    complete_window_lag_ms=prefix_delivery(
                        keys,
                        copies["paced"][case["window"]]["emissions"],
                        window["start"],
                    ),
                    scored_passage_lag_ms=prefix_delivery(
                        keys, passage["emissions"], passage["source_start"]
                    ),
                )
            )
    if len(turns) != scored["all"]["complete_prefixes"]:
        raise ValueError(
            "The continuous comparison must cover every complete incoming prefix"
        )
    fast = copies["unpaced"].values()
    seconds = sum(r["seconds"] for r in fast)
    summary = dict(
        lock=sha256(lock_file),
        windows=len(mapping),
        seconds=seconds,
        rtf=sum(r["elapsed"] for r in fast) / seconds,
        handoffs=len(turns),
        full_window_prefix_hits=sum(
            t["complete_window_lag_ms"] is not None for t in turns
        ),
        passage_prefix_hits=sum(t["scored_passage_lag_ms"] is not None for t in turns),
    )
    boundary_events = []
    if args.conversations or args.rf:
        if args.rf:
            events = manifest["whole_window_turns"]
        else:
            registry = HERE.parent / "continuous-field/reference-lock.json"
            labels = HERE.parent / "continuous-field/confirmation-whole-window-turns.json"
            tagged = read(labels)
            if sha256(registry)!=lock["reference_lock"] or read(registry)["files"][labels.name]!=sha256(labels) or tagged["manifest"]!=lock["manifest"]:
                raise ValueError("Whole-window handoff labels changed after freezing")
            events = tagged["events"]
        for t in events:
            source = mapping[t["window"]]
            lag = prefix_delivery(t["characters"],copies["paced"][t["window"]]["emissions"],source["start"])
            boundary_events.append(dict(**t, prefix_lag_ms=lag))
        summary["all_independently_measured_prefixes"]=len(boundary_events)
        summary["all_independently_measured_prefix_hits"]=sum(t["prefix_lag_ms"] is not None for t in boundary_events)
    (root / (prefix + "-turns.json")).write_bytes(
        (
            json.dumps(dict(summary=summary, turns=turns, windows=copies, full_window_references=boundary_events), indent=2)
            + "\n"
        ).encode()
    )
    print("Complete-window handoffs", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
