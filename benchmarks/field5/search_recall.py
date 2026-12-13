"""Compare an already sealed find-cw search against the previous keyed intervals.

Use only key clocks, tuning, receiver metadata and splits. The decoder and
transcriptions play no part in this check of search center coverage.
"""

import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RATE = 48000
HDSDR = ("primary", "deep", "transient", "burst")
EXTERNAL = (
    "receiver-views/contest-reference",
    "receiver-views/replication",
    "continuous-field/train",
    "continuous-field/development",
    "continuous-field/confirmation",
    "greedy-field/archive",
    "local-carriers/rf-reference",
)
LOCAL = (
    "receiver-views/local-development",
    "receiver-views/new-20m-train",
    "receiver-views/new-20m-remaining",
    "receiver-views/new-20m-valid",
    "receiver-views/new-40m-train",
    "receiver-views/new-40m-valid",
    "local-carriers/new-20m-train",
    "local-carriers/new-40m-train",
)


def data(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifests(group):
    return [
        BASE / "benchmarks" / (s + ".json") for s in (LOCAL if group == "hdsdr" else EXTERNAL)
    ]


def mapper(row, registry, windows, december):
    source = row["source"]
    entry = registry[source]
    clock = 0.0
    shift = 0.0
    stream = row.get("channel", 0)
    if entry.get("family") == "quadrature":
        w = windows[row["window"]]
        if (
            w["source"] != source
            or w["original_sha256"] != entry["sha256"]
            or w["source_rate"] != entry["rate"]
        ):
            raise ValueError("Different quadrature source")
        clock = w["original_start_frame"] / w["source_rate"]
        shift = w["original_offset_hz"] - 700
        stream = 0
    elif not entry.get("family"):
        if december:
            w = december[Path(row["path"]).stem]
            if w["source"] != entry["sha256"] or w["rate"] != RATE:
                raise ValueError("Different December 5 receiver")
            shift = w["frequency_offset_hz"] - 700
        else:
            w = windows[row["window"]]
            if w["source"] != source or entry["rate"] != RATE:
                raise ValueError("Different local source")
            clock = w["start_frame"] / RATE
            shift = w["native_offset_hz"] - 700
        stream = 0
    elif entry.get("identical_stereo"):
        stream = 0
    if stream not in entry.get("streams", [0]):
        raise ValueError("Missing channel in search")
    return clock, shift, stream


def intervals(group, registry):
    rows = defaultdict(list)
    for path in manifests(group):
        manifest = data(path)
        windows = manifest.get("reviewed_windows", {})
        december = (
            {r["blind_id"]: r for r in manifest.get("survey", [])}
            if path.stem == "local-development"
            else {}
        )
        for case in manifest["cases"]:
            name = case["source"]
            origin, tune, ch = mapper(case, registry, windows, december)
            for k in case["characters"]:
                first = round(RATE * (origin + k["start"]))
                stop = round(RATE * (origin + k["end"]))
                if not 0 <= first < stop:
                    raise ValueError("Invalid key clock")
                hz = tune + float(k["pitch"])
                rows[name].append((ch, first, stop, hz))
    return rows


def full(first, stop, bounds):
    cursor = first
    for a, b in sorted(bounds):
        if a > cursor:
            return False
        cursor = max(cursor, b)
        if cursor >= stop:
            return True
    return False


def measure(rows, channels, stages):
    index = defaultdict(list)
    for ch, a, b, hz, stage in channels:
        if stage not in stages:
            raise ValueError("Unknown search stage")
        index[ch, math.floor(hz / 20)].append((a, b, hz, stage))
    summary = Counter()
    for ch, a, b, f in rows:
        summary["keys"] += 1
        center = math.floor(f / 20)
        by_stage = defaultdict(list)
        for i in range(center - 1, center + 2):
            for start, stop, hz, stage in index[ch, i]:
                if stop > a and start < b and abs(hz - f) <= 18:
                    by_stage[stage].append((start, stop, abs(hz - f)))
        for tolerance in (10, 18):
            spans = []
            for stage in stages:
                spans.extend(
                    (start, stop) for start, stop, df in by_stage[stage] if df <= tolerance
                )
                summary[stage + "_" + str(tolerance)] += int(full(a, b, spans))
            summary["overlap_" + str(tolerance)] += int(bool(spans))
    return summary


def search(name, work, review):
    root = work if name == "primary" else work / name
    report = review / (name + "-coverage.json") if name in HDSDR else root / "coverage.json"
    filename = review / (name + "-survey.jsonl.gz") if name in HDSDR else root / "survey.jsonl.gz"
    meta = data(report)
    source = meta.get("survey", meta.get("survey_sha256"))
    if digest(filename) != source:
        raise ValueError("Survey changed since sealing")
    return filename, source, meta["total"]["channels"]


def centers(paths, needed):
    """Use sealed channel records directly, including neighboring cell overlap."""
    results = defaultdict(list)
    for name, (file, _, count) in paths.items():
        seen = 0
        with gzip.open(file, "rb") as stream:
            for tile in map(json.loads, stream):
                sha = tile["sha256"]
                seen += len(tile["channels"])
                if sha in needed:
                    first, stop = tile["bounds"]
                    for ch in tile["channels"]:
                        hz = tile.get("center", 0) + ch["k"] / tile["n"]
                        results[sha].append(
                            (tile.get("stream", 0), first, stop, hz, ch.get("search", name))
                        )
        if seen != count:
            raise ValueError("Changed survey size")
    return results


def run(group, work, review, drift):
    cap = HERE / ("captures.json" if group == "hdsdr" else "external-captures.json")
    registry = {r.get("event", r["sha256"]): r for r in data(cap)}
    original = intervals(group, registry)
    names = list(HDSDR) if group == "hdsdr" else ["external"]
    stages = list(HDSDR)
    if drift:
        names.append(group + "-drift")
        stages.append("drift")
    packs = {s: search(s, work, review) for s in names}
    channels = centers(packs, {registry[name]["sha256"] for name in original})
    per_source = {}
    aggregate = Counter()
    for name, entry in registry.items():
        rows = original.get(name, [])
        if rows:
            stats = measure(rows, channels[entry["sha256"]], stages)
            per_source[name] = stats
            aggregate.update(stats)
        else:
            per_source[name] = {"keys": 0}
    return dict(
        surveys={name: d for name, (_, d, _) in packs.items()},
        sources=digest(cap),
        earlier={p.relative_to(BASE).as_posix(): digest(p) for p in manifests(group)},
        aggregate=aggregate,
        by_source=per_source,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("hdsdr", "external"))
    p.add_argument("work", type=Path)
    p.add_argument("--drift", action="store_true")
    p.add_argument(
        "--review",
        type=Path,
        default=BASE.parent.parent / "MorseDecode/benchmarks/cw/review/dec12",
    )
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    result = run(args.group, args.work, args.review, args.drift)
    args.out.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(result["aggregate"])
