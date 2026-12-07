"""Freeze and score the complete received-only passages across both registered field corpora."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference():
    inputs = {}
    records = []
    for name, folder in (
        ("replication", "receiver-views"),
        ("confirmation", "continuous-field"),
    ):
        directory = HERE.parent / folder
        manifest = directory / (name + ".json")
        inputs[folder + "/" + manifest.name] = sha(manifest)
        condition = {}
        if name == "confirmation":
            extra = directory / "confirmation-conditions.json"
            if read(extra)["source"] != sha(manifest):
                raise ValueError("Station annotation has different original references")
            inputs[folder + "/" + extra.name] = sha(extra)
            condition = read(extra)["cases"]
        for row in read(manifest)["cases"]:
            marks = condition.get(row["id"], row["characters"])
            if [c["symbol"] for c in marks] != [c["symbol"] for c in row["characters"]]:
                raise ValueError("Station annotation changed keyed text")
            if any(
                c.get("mode", c.get("station_mode"))
                not in ("received", "received carrier")
                for c in marks
            ):
                continue
            records.append(
                dict(
                    corpus=name,
                    id=row["id"],
                    source=row["source"],
                    characters=len(row["text"]),
                    keyed=len(marks),
                    handoffs=len(row["handoffs"]),
                )
            )
    return dict(inputs=inputs, cases=records)


def measure(root, ref):
    from neural_decoder.field_replay import aggregate

    copies = {k: [] for k in ("unpaced", "paced")}
    sources = defaultdict(list)
    for name in ("confirmation", "replication"):
        selected = {r["id"]: r for r in ref["cases"] if r["corpus"] == name}
        lock = root / "frozen" / (name + "-lock.json")
        if read(lock)["received_pool_sha256"] != sha(HERE / "received-pool.json"):
            raise ValueError(
                "Received-only manifest changed after configuration freeze"
            )
        for mode, out in copies.items():
            path = root / (name + "-" + mode + ".json")
            if read(path)["lock"] != sha(lock) or (
                mode == "paced" and not read(path)["same_copy_as_unpaced"]
            ):
                raise ValueError("Received-only passage belongs to a different replay")
            with path.with_suffix(".jsonl").open(encoding="utf8") as stream:
                rows = [r for r in map(json.loads, stream) if r["id"] in selected]
            if {r["id"] for r in rows} != set(selected) or len(rows) != len(selected):
                raise ValueError("Incomplete received-only replay")
            for row in rows:
                reg = selected[row["id"]]
                if (reg["source"], reg["characters"]) != (
                    row["source"],
                    row["characters"],
                ):
                    raise ValueError("Registered received passage changed")
                if mode == "paced":
                    sources[row["source"]].append(row)
            out.extend(rows)
    fast, live = aggregate(copies["unpaced"], False), aggregate(copies["paced"], True)
    if (fast["edits"], fast["characters"]) != (live["edits"], live["characters"]):
        raise ValueError("Received-only copy changed between runs")
    columns = [
        "source",
        "case",
        "index",
        "expected",
        "end",
        "status",
        "observed",
        "wall_s",
    ]
    for name, statuses in (
        ("eof-only", {"eof_only"}),
        ("misses", {"deletion", "substitution", "before_reference", "unverified_end"}),
    ):
        with (root / ("received-" + name + ".csv")).open(
            "w", newline="", encoding="utf8"
        ) as out:
            writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            for row in copies["paced"]:
                for item in row["ledger"]:
                    if item["status"] in statuses:
                        writer.writerow(
                            dict(source=row["source"], case=row["id"], **item)
                        )
    return dict(
        unpaced=fast,
        paced=live,
        all_three=(
            100 * fast["edits"] < 9 * fast["characters"]
            and fast["rtf"] < 1
            and bool(live["latency_ms_p50_p95_p99"])
            and live["latency_ms_p50_p95_p99"][1] < 800
        ),
        per_session={name: aggregate(rows, True) for name, rows in sources.items()},
    )


def whole_windows(root, pool):
    """Count the registered received keys and incoming prefixes in uninterrupted copy."""
    sys.path.insert(0, str(HERE.parent / "continuous-field"))
    from native_coverage import continuous_coverage

    keyed = timely = switches = correct_prefixes = windows = 0
    seconds = elapsed = 0.0
    for stem, folder, output in (
        ("confirmation", "continuous-field", "conversation-continuous"),
        ("replication", "receiver-views", "continuous"),
    ):
        selected = {r["id"] for r in pool["cases"] if r["corpus"] == stem}
        manifest = HERE.parent / folder / (stem + ".json")
        lock = root / "frozen" / (stem + "-lock.json")
        record = read(root / (output + "-turns.json"))
        if record["summary"]["lock"] != sha(lock) or read(lock)["manifest"] != sha(
            manifest
        ):
            raise ValueError("Continuous copy or reference changed")
        labels = read(manifest)
        names = {r["window"] for r in labels["cases"] if r["id"] in selected}
        for name in names:
            fast = record["windows"]["unpaced"][name]
            seconds += fast["seconds"]
            elapsed += fast["elapsed"]
        windows += len(names)
        verified = continuous_coverage(labels, record)
        for row in verified["keys"]:
            if row["case"] in selected:
                keyed += 1
                timely += row["lag_ms"] is not None
        for turn in record["turns"]:
            if turn["case"] in selected:
                switches += 1
                correct_prefixes += turn["complete_window_lag_ms"] is not None
    if keyed != sum(r["keyed"] for r in pool["cases"]):
        raise ValueError("Continuous copy must include every registered received key")
    return dict(
        windows=windows,
        seconds=seconds,
        rtf=elapsed / seconds,
        reference_keyed=keyed,
        matched_within_800ms=timely,
        complete_prefixes=switches,
        correct_prefixes_within_800ms=correct_prefixes,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--score", type=Path, help="Directory with both completed frozen replays"
    )
    args = p.parse_args()
    ref = reference()
    path = HERE / "received-pool.json"
    if path.exists() and read(path) != ref:
        raise ValueError("Previously registered receive-only reference changed")
    if args.score:
        result = measure(args.score, ref)
        (args.score / "received-results.json").write_bytes(
            (json.dumps(result, indent=2) + "\n").encode()
        )
        print(result["unpaced"], result["paced"], flush=True)
    else:
        path.write_bytes((json.dumps(ref, separators=(",", ":")) + "\n").encode())
        print(len(ref["cases"]), sum(r["characters"] for r in ref["cases"]), sha(path))


if __name__ == "__main__":
    main()
