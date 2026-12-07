"""Collapse the same keyed transmission heard in overlapping simultaneous RF renders."""

import re
from collections import defaultdict


def unique_source_marks(cases, windows, rate):
    groups = defaultdict(list)
    removed = defaultdict(set)
    audit = []
    for r in cases:
        w = windows[r["window"]]
        for i, k in enumerate(r["characters"]):
            first = w["start_frame"] / rate + k["start"]
            end = w["start_frame"] / rate + k["end"]
            hz = w["native_offset_hz"] + k["pitch"] - 700
            # Group by immutable original, simultaneous survey tile and literal Morse pattern.
            groups[(w["source"], w["start_frame"], k["code"])].append(
                (abs(k["pitch"] - 700), r["id"], i, r["window"], first, end, hz)
            )
    for rows in groups.values():
        retained = []
        for entry in sorted(rows):
            _distance, case, i, channel, first, end, hz = entry
            match = next(
                (
                    p
                    for p in retained
                    if p[3] != channel
                    and abs(p[4] - first) <= 0.035
                    and abs(p[5] - end) <= 0.035
                    and abs(p[6] - hz) <= 32
                ),
                None,
            )
            if match is None:
                retained.append(entry)
                continue
            removed[case].add(i)
            audit.append(
                {
                    "excluded_case": case,
                    "excluded_index": i,
                    "retained_case": match[1],
                    "retained_index": match[2],
                    "source_end": end,
                    "source_offset_hz": hz,
                }
            )
    results = []
    for r in cases:
        excluded = removed[r["id"]]
        if not excluded:
            results.append(r)
            continue
        keys = r["characters"]
        tokens = re.findall(r"<[A-Z]+>|.", r["text"])
        pos = [i for i, x in enumerate(tokens) if x != " "]
        if [tokens[p] for p in pos] != [k["symbol"] for k in keys]:
            raise ValueError("Word boundaries do not match the timed source marks")
        start = 0
        for stop in sorted(excluded | {len(keys)}):
            if stop > start:
                row = dict(r)
                row["id"] = f"{r['id']}-unique-{start}"
                row["text"] = "".join(tokens[pos[start] : pos[stop - 1] + 1])
                row["characters"] = keys[start:stop]
                row["handoffs"] = [
                    i - start
                    for i in r.get("handoffs", [])
                    if start < i and i + 3 <= stop
                ]
                if start:
                    row["start"] = (keys[start - 1]["end"] + keys[start]["start"]) / 2
                if stop < len(keys):
                    row["end"] = (keys[stop - 1]["end"] + keys[stop]["start"]) / 2
                results.append(row)
            start = stop + 1
    return results, audit
