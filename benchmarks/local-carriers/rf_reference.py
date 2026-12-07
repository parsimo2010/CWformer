"""Verify literal RF passages and protect their boundaries using an independent full-window read."""

import argparse
import copy
import gzip
import json
import re
import sys
from pathlib import Path

import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent / "receiver-views"))
sys.path.insert(0, str(HERE.parent / "continuous-field"))
from reference import reconcile, sha, write
from turn_reference import b_turns, match
from neural_decoder.source_marks import unique_source_marks


def adjacent_words(channel_a, channel_b):
    """Index explicit consecutive keyed groups within each reader's primary spans."""
    first, second = {}, {}
    for span in channel_a["spans"]:
        letters = span["letters"]
        for x, y in zip(letters, letters[1:]):
            if (
                x.get("confirmed")
                and y.get("confirmed")
                and x.get("word_end_confirmed")
            ):
                first[round(x["end"], 4), round(y["end"], 4)] = bool(x["word_end"])
    for span in channel_b["spans"]:
        if span.get("role", "primary") != "primary":
            continue
        prev, spaces = None, []
        for char in span["characters"]:
            if char["text"] == " ":
                spaces.append(char)
                continue
            if (
                prev
                and prev.get("confirmed")
                and char.get("confirmed")
                and all(s["confirmed"] for s in spaces)
            ):
                second[round(prev["end"], 4), round(char["end"], 4)] = bool(spaces)
            prev, spaces = char, []
    return first, second


def continuous_passages(rows, evidence, adjacency):
    """Preserve a verified gap when only activity on another carrier split the first pass."""
    accepted = []
    merged = []
    a, b = adjacency
    for row in rows:
        if accepted and accepted[-1]["characters"] and row["characters"]:
            prev = accepted[-1]
            x, y = prev["characters"][-1], row["characters"][0]
            gap_a = a.get((x["a_end"], y["a_end"]))
            gap_b = b.get((x["b_end"], y["b_end"]))
            if (
                gap_a is not None
                and gap_a == gap_b
                and abs(x["pitch"] - y["pitch"]) <= 40
            ):
                obstacle = any(
                    k["start"] >= x["end"] - 0.010
                    and k["end"] <= y["start"] + 0.010
                    and min(k["end"], y["start"]) - max(k["start"], x["end"]) >= 0.012
                    and min(abs(k["pitch"] - x["pitch"]), abs(k["pitch"] - y["pitch"]))
                    <= 40
                    for k in evidence
                )
                if not obstacle:
                    merged.append([prev["id"], row["id"], gap_a])
                    prev["text"] += (" " if gap_a else "") + row["text"]
                    prev["handoffs"].extend(
                        len(prev["characters"]) + i for i in row["handoffs"]
                    )
                    prev["characters"].extend(row["characters"])
                    prev["tags"] = sorted(set(prev["tags"]) | set(row["tags"]))
                    prev["end"] = row["end"]
                    continue
        accepted.append(copy.deepcopy(row))
    return accepted, merged


def window_turns(name, rows, channel_b, edge, source):
    """Require both switch readings and accepted foreground copy on both sides."""
    accepted = [k for r in rows if r["window"] == name for k in r["characters"]]
    result = []
    for t in edge["confirmed_handoffs"]:
        old = t["outgoing_final_mark"]["end"]
        inc = t["first_mark_start_s"]
        hz = t["incoming_frequency_hz"]
        for last, first, old_hz, new_hz, prefix in b_turns(channel_b):
            if (
                abs(old - last) > 0.035
                or abs(inc - first) > 0.035
                or abs(hz - new_hz) > 40
                or abs(t["outgoing_frequency_hz"] - old_hz) > 40
            ):
                continue
            incoming = [
                dict(
                    k,
                    character=k["symbol"],
                    pattern="".join(m["mark"] for m in k["marks"]),
                )
                for k in t["incoming_first_three"]
            ]
            keys = match(incoming, prefix, 0)
            if not keys or not any(
                abs(k["end"] - old) <= 0.035 and abs(k["pitch"] - old_hz) <= 40
                for k in accepted
            ):
                continue
            if not all(
                any(
                    k["symbol"] == c["symbol"]
                    and abs(k["end"] - c["end"]) <= 0.035
                    and abs(k["pitch"] - hz) <= 40
                    for k in accepted
                )
                for c in keys
            ):
                continue
            result.append(
                dict(
                    window=name,
                    source=source,
                    previous_end=(old + last) / 2,
                    incoming_start=(inc + first) / 2,
                    incoming_hz=hz,
                    outgoing_hz=old_hz,
                    characters=keys,
                )
            )
            break
    return result


def reception_labels(key, conditions):
    tags = set()
    for note in conditions:
        if abs(note["pitch"] - key["pitch"]) > 25:
            continue
        overlap = min(key["end"], note["end"]) - max(key["start"], note["start"])
        if overlap < 0.012:
            continue
        if note["condition"] == "weak_reception" and note["snr_db"] <= 5:
            tags.add("weak signal")
        elif note["condition"] == "irregular_keying":
            tags.add("irregular timing")
        elif note.get("moderate_qrm") and any(
            min(key["end"], p["end"]) - max(key["start"], p["start"]) >= 0.012
            and -14 <= p["relative_level_db"] <= -4
            for p in note["simultaneous_plateaus"]
        ):
            tags.add("moderate QRM")
    return sorted(tags)


def bounded_parts(row, independent):
    """Split only around unreferenced same-lane keying and retain the original source clock."""
    keys = row["characters"]
    if not keys:
        overlaps = [
            k
            for k in independent
            if k["end"] > row["start"] and k["start"] < row["end"]
        ]
        if overlaps:
            return [], [{"quiet_disputed": row["id"], "observed": overlaps}]
        return [row], []
    text = re.findall(r"<[A-Z]+>|.", row["text"])
    positions = [i for i, t in enumerate(text) if t != " "]
    if [text[i] for i in positions] != [k["symbol"] for k in keys]:
        raise ValueError("Reference text disagrees with its own physical symbols")
    gaps = []
    audit = []
    for i in range(len(keys) + 1):
        lo = row["start"] if i == 0 else keys[i - 1]["end"]
        hi = row["end"] if i == len(keys) else keys[i]["start"]
        nearby = keys[max(0, i - 1) : min(len(keys), i + 1)]
        extra = [
            k
            for k in independent
            if (i == 0 or k["start"] >= lo - 0.010)
            and (i == len(keys) or k["end"] <= hi + 0.010)
            and min(k["end"], hi) - max(k["start"], lo) >= 0.012
            and min(abs(k["pitch"] - r["pitch"]) for r in nearby) <= 40
        ]
        if not extra:
            continue
        first, last = min(k["start"] for k in extra), max(k["end"] for k in extra)
        # The midpoint lies in key-up time. A slight difference in measured endpoints
        # cannot clip any accepted keyed closure.
        before = max(lo, (lo + first) / 2)
        after = min(hi, (last + hi) / 2)
        gaps.append((i, before, after))
        audit.append(
            dict(
                case=row["id"],
                gap=i,
                previous_end=lo,
                next_start=hi,
                observations=[(k["start"], k["end"], k["pitch"]) for k in extra],
            )
        )
    cuts = {i: (b, a) for i, b, a in gaps}
    parts = []
    bounds = [0, *sorted(i for i in cuts if 0 < i < len(keys)), len(keys)]
    for k, j in zip(bounds, bounds[1:]):
        part = copy.deepcopy(row)
        part["id"] = row["id"] if len(bounds) == 2 else row["id"] + "-part-" + str(k)
        part["characters"] = keys[k:j]
        part["text"] = "".join(text[positions[k] : positions[j - 1] + 1])
        part["start"] = cuts[k][1] if k in cuts else row["start"]
        part["end"] = cuts[j][0] if j in cuts else row["end"]
        part["handoffs"] = [p - k for p in row["handoffs"] if k < p < j]
        parts.append(part)
    return parts, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs/local-carriers/rf-holdout"))
    p.add_argument("--reader-a", type=Path)
    p.add_argument("--reader-b", type=Path)
    p.add_argument("--edge-reader", type=Path)
    p.add_argument("--conditions", type=Path)
    args = p.parse_args()
    root = args.root
    bundle = HERE / "rf-reads.json.gz"
    inputs = (args.reader_a, args.reader_b, args.edge_reader, args.conditions)
    if any(inputs):
        if not all(inputs):
            p.error(
                "Supply the two transcripts, independent edge read and RF conditions"
            )
        data = {
            k: json.loads(path.read_bytes())
            for k, path in zip(("a", "b", "edges", "conditions"), inputs)
        }
        data["reader_sha256"] = [sha(path) for path in inputs]
        body = gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
        if bundle.exists() and bundle.read_bytes() != body:
            raise ValueError("A different set of RF reads was already frozen")
        bundle.write_bytes(body)
    data = json.loads(gzip.decompress(bundle.read_bytes()))
    first = {c["id"]: c for c in data["a"]["channels"]}
    second, edge = data["b"]["files"], data["edges"]["files"]
    mapping = json.loads((HERE / "rf-map.json").read_bytes())
    if (
        first.keys() != second.keys()
        or second.keys() != edge.keys()
        or edge.keys() != mapping.keys()
        or edge.keys() != data["conditions"]["files"].keys()
    ):
        raise ValueError("Three readers must cover every registered continuous setting")
    if mapping != json.loads((root / "map.json").read_bytes()):
        raise ValueError("Different RF originals or tuning")
    reports, cases, files, duplicates_map = [], [], [], {}
    originals = {}
    for name, window in mapping.items():
        wave = root / "blind" / window["path"]
        native = root / "audio" / window["path"]
        source = window["source"]
        original = root / "originals" / (source + ".wav")
        if source not in originals:
            originals[source] = sha(original)
        if (
            originals[source] != window["original_sha256"]
            or sha(native) != window["native_sha256"]
            or sha(wave) != window["sha256"]
            or edge[name]["sha256"] != window["sha256"]
        ):
            raise ValueError("Physical source or independent acoustic evidence changed")
        files.append(dict(path=window["path"], sha256=sha(native)))
        samples, rate = sf.read(wave, dtype="float32")
        rows, notes = reconcile(name, first[name], second[name], samples, rate)
        notes["independent_edges"] = []
        observations = list(edge[name]["characters"])
        observations.extend(
            dict(start=m["start"], end=m["end"], pitch=m["frequency_hz"])
            for m in first[name].get("observed_mark_activity", [])
            if m["role"] in ("primary", "plausible_foreground")
        )
        for uncertain in edge[name].get("uncertain", []):
            if (
                isinstance(uncertain, dict)
                and all(
                    isinstance(uncertain.get(k), (int, float))
                    for k in ("pitch", "start", "end")
                )
                and uncertain["end"] > uncertain["start"]
                and uncertain.get("reason") != "unclassified_periodic_modulation"
            ):
                observations.append(uncertain)
        window_cases = []
        for row in rows:
            parts, boundaries = bounded_parts(row, observations)
            notes["independent_edges"].extend(boundaries)
            for part in parts:
                part.update(source=source, window=name, path=window["path"], channel=0)
                part["end"] = min(window["end"], part["end"])
                for key in part["characters"]:
                    key["station_mode"] = "received carrier"
                    key["reader_conditions"] = key["conditions"]
                    key["conditions"] = reception_labels(
                        key, data["conditions"]["files"][name]
                    )
                part["tags"] = sorted(
                    set(part["tags"]).union(
                        tag for key in part["characters"] for tag in key["conditions"]
                    )
                )
                window_cases.append(part)
        window_cases, notes["confirmed_same_sender_gaps"] = continuous_passages(
            window_cases, observations, adjacent_words(first[name], second[name])
        )
        cases.extend(window_cases)
        duplicates_map[name] = dict(
            source=source,
            start_frame=round(
                48000 * window["original_start_frame"] / window["source_rate"]
            ),
            native_offset_hz=window["original_offset_hz"],
        )
        reports.append(notes)
    cases, duplicates = unique_source_marks(cases, duplicates_map, 48000)
    turns = [
        turn
        for name, w in mapping.items()
        for turn in window_turns(name, cases, second[name], edge[name], w["source"])
    ]
    out = dict(
        corpus="three-independent-rf-observing-stations",
        sources=originals,
        files=files,
        cases=cases,
        audit=reports,
        duplicate_source_marks=duplicates,
        whole_window_turns=turns,
        reviewed_windows=mapping,
        reads_sha256=sha(bundle),
    )
    target = HERE / "rf-reference.json"
    if target.exists() and json.loads(target.read_bytes()) != json.loads(
        json.dumps(out)
    ):
        raise ValueError("Previously frozen RF reference changed")
    write(target, out)
    print(
        len(cases),
        sum(len(c["text"]) for c in cases),
        sum(len(c["characters"]) for c in cases),
        sha(target),
    )


if __name__ == "__main__":
    main()
