"""Check earlier off-air negative supervision against independently read keyed intervals.

The search is already frozen. This study uses only the earlier train labels and
a separate development diagnostic. No holdout transcripts or decoder predictions.
"""

import argparse
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path("benchmarks/field5")
ROOT = Path("runs/field5")


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


def stamp(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contexts(split):
    if split not in ("train", "valid"):
        raise ValueError("This audit does not consider test or guard regions")
    base = Path("benchmarks/receiver-views")
    for band in ("new-20m", "new-40m"):
        yield band, base / (band + "-" + split + ".json")
        if split == "train":
            yield band, Path("benchmarks/local-carriers") / (band + "-train.json")
    if split == "train":
        yield "new-20m", base / "new-20m-remaining.json"
        yield "club", base / "contest-reference.json"
        yield "conversation", Path("benchmarks/continuous-field/train.json")


def negatives(split, edges=False):
    aliases = {
        r["event"]: r["sha256"]
        for r in load(HERE / "external-captures.json")
        if r["partition"][0][2] == split
    }
    rows = []
    for band, path in contexts(split):
        ref = load(path)
        for c in ref["cases"]:
            if bool(c["characters"]) != edges:
                continue
            w = ref["reviewed_windows"][c["window"]]
            if "native_offset_hz" in w:
                orig = w["start_frame"] / 48000
                key = w["source"]
                freq = w["native_offset_hz"]
                stream = 0
            else:
                if w["source"] not in aliases:
                    continue
                orig = 0
                key = aliases[w["source"]]
                freq = 700
                stream = w["channel"]
            if edges:
                first, last = c["characters"][0], c["characters"][-1]
                # Stay at least 50 ms away from accepted mark edges.
                bounds = [
                    (c["start"], first["start"] - 0.05, first["pitch"] - 700, "left"),
                    (last["end"] + 0.05, c["end"], last["pitch"] - 700, "right"),
                ]
            else:
                if c["text"].strip():
                    raise ValueError("Negative has a transcript")
                if split == "train" and round(c["end"] * 8000) - round(c["start"] * 8000) < 8000:
                    continue
                bounds = [(c["start"], c["end"], 0, "quiet")]
            for a, b, tune, side in bounds:
                if b > a:
                    rows.append(
                        dict(
                            id=c["id"],
                            path=path.as_posix(),
                            window=c["window"],
                            local_origin=w.get("start", 0),
                            side=side,
                            start=a,
                            stop=b,
                            band=band,
                            source=key,
                            hz=freq + tune,
                            stream=stream,
                            offset=orig,
                        )
                    )
    return rows


def confirmed(folders, split, search, withhold=HERE / "withhold.json"):
    index = defaultdict(list)
    discard = {r["id"] for r in load(withhold)["clips"]}
    for d in folders:
        receipt = load(d / "lock.json")
        for kind in ("catalog", "evidence"):
            if stamp(d / (kind + ".jsonl.gz")) != receipt[kind]:
                raise ValueError("Review changed")
        keep = {}
        for r in lines(d / "catalog.jsonl.gz"):
            ch = r["channel"]
            source = ch["capture_sha256"]
            if source not in search or ch["split"] != split:
                continue
            for c in r["clips"]:
                if c["id"] not in discard:
                    keep[c["id"]] = (ch, c)
        for e in lines(d / "evidence.jsonl.gz"):
            if e["id"] not in keep:
                continue
            ch, c = keep.pop(e["id"])
            if e["pcm_sha256"] != c["pcm_sha256"] or not e["guide"]["relative"]:
                raise ValueError("Wrong guide")
            origin = ch["render_start_capture_seconds"] + c["start_frame"] / 8000
            freq = ch["offset_hz"] + e["guide"]["pitch"] - 700
            for i, s in enumerate(e["guide"]["edges"]):
                left = origin + s[0][0]
                right = origin + s[-1][1]
                for sec in range(int(left), int(right) + 1):
                    index[ch["capture_sha256"], ch["stream"], sec].append(
                        (left, right, freq, e["id"], i)
                    )
        if keep:
            raise ValueError("Missing timing evidence")
    return index


def match(row, index):
    start = row["start"] + row["offset"]
    stop = row["stop"] + row["offset"]
    matched = set()
    for sec in range(int(start), int(stop) + 1):
        for a, b, f, uid, i in index.get((row["source"], row["stream"], sec), ()):
            distance = abs(row["hz"] - f)
            if min(stop, b) - max(start, a) > 0.014 and distance <= 250:
                matched.add(
                    (
                        round(distance, 3),
                        uid,
                        i,
                        round(a - row["offset"], 6),
                        round(b - row["offset"], 6),
                    )
                )
    return sorted(matched)


def audit(split, folders, withhold=HERE / "withhold.json"):
    rows = negatives(split) + negatives(split, edges=True)
    data = confirmed(folders, split, {r["source"] for r in rows}, withhold)
    summary = defaultdict(Counter)
    ledger = []
    for row in rows:
        overlaps = match(row, data)
        group = summary[row["band"] + "-" + row["side"]]
        group.update(windows=1, seconds=round(row["stop"] - row["start"], 5))
        if overlaps:
            ledger.append(dict(**row, other_keys=overlaps))
        for radius in (24, 50, 100, 250):
            n = sum(t[0] <= radius for t in overlaps)
            if n:
                group.update({"within_" + str(radius): 1, "keys_" + str(radius): n})
    for group in summary.values():
        group["seconds"] = round(group["seconds"], 6)
    result = dict(
        split=split,
        surveys={d.name: stamp(d / "lock.json") for d in folders},
        references={p.as_posix(): stamp(p) for _, p in contexts(split)},
        withhold=stamp(withhold),
        summary=summary,
        overlap=ledger,
    )
    print(dict(summary))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--split", required=True, choices=["train", "valid"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--withhold", type=Path, default=HERE / "withhold.json")
    args = p.parse_args()
    result = audit(args.split, args.folders, args.withhold)
    args.out.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
