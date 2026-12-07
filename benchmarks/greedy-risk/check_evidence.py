"""Verify the published evidence and recompute its main scores with the standard library."""

import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter
from pathlib import Path


FINAL = "runs/greedy-risk/final/"
POOL = "benchmarks/greedy-risk/received-pool.json"


def edits(reference, observed):
    previous = list(range(len(observed) + 1))
    for i, target in enumerate(reference, 1):
        current = [i]
        for j, output in enumerate(observed, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (target != output)))
        previous = current
    return previous[-1]


def score(rows):
    total = sum(edits(r["expected"], r["observed"]) for r in rows)
    chars = sum(len(r["expected"]) for r in rows)
    return dict(cases=len(rows), edits=total, characters=chars, cer=total / chars,
                rtf=sum(r["elapsed"] for r in rows) / sum(r["audio_seconds"] for r in rows))


def check(measured, calculated):
    for name, value in calculated.items():
        if not math.isclose(measured[name], value, rel_tol=1e-10, abs_tol=1e-9):
            raise ValueError(f"Disagreement for {name}: published {measured[name]}, recomputed {value}")


def verify(bundle, checkpoint):
    sums = json.loads(bundle.read("sha256.json"))
    with checkpoint.open("rb") as f:
        weights = hashlib.file_digest(f, "sha256").hexdigest()
    if sums.pop(FINAL + "cwformer-field-greedy.pt") != weights:
        raise ValueError("Checkpoint differs from the measured receiver")
    if sorted(bundle.namelist()) != sorted([*sums, "sha256.json"]):
        raise ValueError("The evidence archive has duplicate, missing or extra members")
    for name, expected in sums.items():
        with bundle.open(name) as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != expected:
                raise ValueError("Evidence file checksum differs: " + name)
    pool = json.loads(bundle.read(POOL))
    desired = {(r["corpus"], r["id"]) for r in pool["cases"]}
    fast, live, seen, results = [], [], set(), {}
    for stem in ("confirmation", "replication", "20m", "archival-regression/archive"):
        base = FINAL + stem
        reference = json.loads(bundle.read(base + "-unpaced.json"))
        rows = list(map(json.loads, bundle.read(base + "-unpaced.jsonl").splitlines()))
        results[stem] = score(rows)
        check(reference["all"], results[stem])
        if stem not in ("confirmation", "replication"):
            continue
        lock = json.loads(bundle.read(FINAL + "frozen/" + stem + "-lock.json"))
        if lock["checkpoint"] != weights or lock["received_pool_sha256"] != sums[POOL]:
            raise ValueError("Pool membership or weights differ from the frozen run")
        paced = map(json.loads, bundle.read(base + "-paced.jsonl").splitlines())
        for row, timed in zip(rows, paced, strict=True):
            key = (stem, row["id"])
            if key not in desired:
                continue
            if key in seen or any(row[k] != timed[k] for k in ("id", "expected", "observed")):
                raise ValueError("Duplicate passage or paced copy changed")
            seen.add(key)
            fast.append(row)
            live.append(timed)
    if seen != desired or len(seen) != len(pool["cases"]):
        raise ValueError("Registered received-only passages differ")
    primary = score(fast)
    reported = json.loads(bundle.read(FINAL + "received-results.json"))
    check(reported["unpaced"], primary)
    times, statuses = [], Counter()
    for row in live:
        for mark in row["ledger"]:
            statuses[mark["status"]] += 1
            if mark["status"] == "timed":
                times.append(1000 * (mark["wall_s"] - (mark["end"] - row["source_start"])))
    times.sort()
    rank = 0.95 * (len(times) - 1)
    lower, upper = math.floor(rank), math.ceil(rank)
    p95 = times[lower] + (rank - lower) * (times[upper] - times[lower])
    paced = reported["paced"]
    if statuses != paced["statuses"] or not math.isclose(p95, paced["latency_ms_p50_p95_p99"][1]):
        raise ValueError("Independent latency or timing coverage differs")
    results["received_only"] = dict(**primary, p95_ms=p95, keyed_outcomes=statuses)
    return dict(checkpoint=weights, validated_members=len(sums), results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    with zipfile.ZipFile(args.evidence) as archive:
        result = verify(archive, args.checkpoint)
    display = json.dumps(result, indent=2)
    if args.out:
        args.out.write_bytes((display + "\n").encode())
    print(display)


if __name__ == "__main__":
    main()
