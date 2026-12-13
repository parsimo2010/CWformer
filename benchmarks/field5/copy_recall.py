"""Check sealed copies against earlier train-only evidence without a decoder.

Compare full keyed patterns and inter-character spacing on the original source
clock. A previously accepted key need not be present in a new scored clip.
Keep repeated older observations, then provide a separate de-duplicated count.
"""

import argparse
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from quiet_audit import HERE, ROOT, contexts, lines, load, stamp


@dataclass(frozen=True)
class Key:
    source: str
    stream: int
    first: float
    stop: float
    hz: float
    code: str
    group: str
    offset: int
    space: bool


def spaces(text, count):
    symbols = re.findall(r"<[A-Z]+>|.", text)
    pos = [i for i, s in enumerate(symbols) if s != " "]
    if not pos or len(pos) != count:
        raise ValueError("Bad timed symbol count")
    return [False] + [b - a > 1 for a, b in zip(pos, pos[1:])]


def timing(letters):
    samples = []
    for k in letters:
        if len(k["code"]) != len(k["mark_ms"]):
            raise ValueError("Missing timing")
        samples.extend(
            ms / (3 if s == "-" else 1) for ms, s in zip(k["mark_ms"], k["code"], strict=True)
        )
    if not samples or min(samples) <= 0:
        raise ValueError("Invalid mark duration")
    categories = ["all"]
    if len(samples) >= 4:
        dit = statistics.median(samples)
        wpm = 1200 / dit
        categories += ["le10" if wpm <= 10 else "gt40" if wpm > 40 else "middle"]
        if wpm > 50:
            categories.append("gt50")
        if statistics.median(abs(s / dit - 1) for s in samples) > 0.1:
            categories.append("uneven")
    else:
        categories.append("few_marks")
    return categories


def earlier(group):
    names = {
        r["event"]: r
        for r in load(HERE / "external-captures.json")
        if r["partition"][0][2] == "train"
    }
    local = {r["sha256"]: r for r in load(HERE / "captures.json")}
    for band, path in contexts("train"):
        if (band in ("club", "conversation")) != (group == "external"):
            continue
        d = load(path)
        for case in d["cases"]:
            window = d["reviewed_windows"][case["window"]]
            if case["source"] != window["source"]:
                raise ValueError("Changed event")
            if group == "external":
                if case["source"] not in names:
                    continue
                entry = names[case["source"]]
                origin = shift = 0
                stream = 0 if entry.get("identical_stereo") else window["channel"]
            else:
                entry = local[case["source"]]
                origin = window["start_frame"] / 48000
                stream = 0
                shift = window["native_offset_hz"] - 700
            chars = case["characters"]
            if not chars:
                continue
            region = timing(chars)
            previous = None
            for pos, (char, space) in enumerate(
                zip(chars, spaces(case["text"], len(chars)), strict=True)
            ):
                first, stop = origin + char["start"], origin + char["end"]
                if not any(
                    split == "train"
                    and a <= round(entry["rate"] * first) < round(entry["rate"] * stop) <= b
                    for a, b, split in entry["partition"]
                ):
                    raise ValueError("Non-training interval")
                k = Key(
                    entry["sha256"],
                    stream,
                    first,
                    stop,
                    shift + char["pitch"],
                    char["code"],
                    case["id"],
                    pos,
                    space,
                )
                yield band, k, region, previous
                previous = k


def observations(folders, exclude, allowed):
    for d in folders:
        lock = load(d / "lock.json")
        for s in ("catalog", "evidence"):
            if stamp(d / (s + ".jsonl.gz")) != lock[s]:
                raise ValueError("Changed survey")
        keep = {}
        for r in lines(d / "catalog.jsonl.gz"):
            ch = r["channel"]
            if ch["split"] != "train" or ch["capture_sha256"] not in allowed:
                continue
            for c in r["clips"]:
                if c["id"] not in exclude:
                    keep[c["id"]] = (ch, c)
        for e in lines(d / "evidence.jsonl.gz"):
            if e["id"] not in keep:
                continue
            ch, c = keep.pop(e["id"])
            if c["pcm_sha256"] != e["pcm_sha256"] or not e["guide"]["relative"]:
                raise ValueError("Changed timing evidence")
            origin = ch["bounds_48k"][0] / 48000 + c["start_frame"] / 8000
            freq = ch["offset_hz"] + e["guide"]["pitch"] - 700
            edges = e["guide"]["edges"]
            for i, (marks, gap) in enumerate(
                zip(edges, spaces(c["text"], len(edges)), strict=True)
            ):
                yield Key(
                    ch["capture_sha256"],
                    ch["stream"],
                    origin + marks[0][0],
                    origin + marks[-1][1],
                    freq,
                    "".join(m[2] for m in marks),
                    c["id"],
                    i,
                    gap,
                )
        if keep:
            raise ValueError("Missing timing evidence")


def match(k, index, tolerance=0.070):
    def error(j):
        return max(abs(j.first - k.first), abs(j.stop - k.stop))

    nearby = [
        j
        for t in range(int(k.first - tolerance), int(k.first + tolerance) + 1)
        for j in index.get((k.source, k.stream, t), [])
        if abs(k.hz - j.hz) <= 18 and error(j) <= tolerance
    ]
    if not nearby:
        return None
    return min(nearby, key=lambda j: (error(j), abs(j.hz - k.hz), j.group, j.offset))


def score(old, new):
    index = defaultdict(list)
    for j in new:
        index[j.source, j.stream, int(j.first)].append(j)
    counts = defaultdict(Counter)
    unique = defaultdict(list)
    for band, k, region, prev in old:
        j = match(k, index)
        row = Counter(keys=1)
        if j:
            row["same_extent"] += 1
            row["same_code" if k.code == j.code else "other_code"] += 1
        if prev:
            row["gaps"] += 1
            if j and k.code == j.code:
                last = match(prev, index)
                if (
                    last
                    and last.code == prev.code
                    and j.group == last.group
                    and j.offset == last.offset + 1
                ):
                    row["same_both_codes"] += 1
                    row["same_gap" if k.space == j.space else "other_gap"] += 1
        for label in (*region, band):
            counts[label].update(row)
        if not match(k, unique, tolerance=0.035):
            unique[k.source, k.stream, int(k.first)].append(k)
            counts["unique"].update(row)
    return counts


def main():
    import json

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("group", choices=("hdsdr", "external"))
    p.add_argument("parts", nargs="+")
    p.add_argument("--withhold", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    folders = [ROOT / n for n in args.parts]
    exclude = {r["id"] for r in load(args.withhold)["clips"]}
    old = list(earlier(args.group))
    allowed = {k.source for _, k, _, _ in old}
    metrics = score(old, observations(folders, exclude, allowed))
    report = dict(
        parts={d.name: stamp(d / "lock.json") for d in folders},
        prior={
            p.as_posix(): stamp(p)
            for _, p in contexts("train")
            if (p.stem in ("contest-reference", "train")) == (args.group == "external")
        },
        withhold=stamp(args.withhold),
        sources=len(allowed),
        metrics=metrics,
    )
    args.out.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    print(dict(metrics["all"]), flush=True)


if __name__ == "__main__":
    main()
