"""Reconcile two blinded, mark-timed copies without running the acoustic model."""

import argparse
import gzip
import itertools
import json
import statistics
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d


def canonical(symbol):
    return {"=": "<BT>", "+": "<AR>", "&": "<AS>", "<KA>": "<CT>"}.get(symbol, symbol)


def center(pitch):
    return float(np.mean(pitch))


def read_b(report):
    keys = []
    for span in report["spans"]:
        for c in span["characters"]:
            if c["text"] == " ":
                if keys:
                    keys[-1]["word_after"] = True
            else:
                keys.append(
                    dict(c, symbol=canonical(c["text"]), word_after=False, pitch=span["frequency_hz"])
                )
    return keys


def matches(a, b, pitch):
    if canonical(a["character"]) != b["symbol"] or a["pattern"] != b.get("morse"):
        return False
    if abs(center(pitch) - center(b["pitch"])) > (350 if isinstance(pitch, list) else 100):
        return False
    if abs(a["end"] - b["end"]) > 0.035 or abs(a["start"] - b["start"]) > 0.035:
        return False
    edges = np.asarray([[m["start"], m["end"]] for m in a["marks"]])
    observed = np.asarray(b["marks"])
    return edges.shape == observed.shape and np.max(np.abs(edges - observed)) <= 0.045


def level(audio, a, b, hz, rate):
    signal = audio[round(a * rate) : round(b * rate)]
    demod = signal * np.exp(-2j * np.pi * hz * np.arange(len(signal)) / rate)
    return float(np.percentile(abs(gaussian_filter1d(demod, 0.009 * rate)), 80))


def adjudicate(src, reports, audio, rate, study):
    second = read_b(reports["b"])
    accepted, rejected, coverage, mixtures = [], [], [], []
    for first in reports["a"]:
        coverage.extend(first.get("uncertain", []))
        for span in first["spans"]:
            keys = []
            for a in span["letters"]:
                disputed = next(
                    (
                        reason
                        for start, end, reason in study.get("ambiguous_groups", [])
                        if start < (a["start"] + a["end"]) / 2 < end
                    ),
                    None,
                )
                if disputed:
                    rejected.append(
                        {
                            "start": a["start"],
                            "end": a["end"],
                            "symbol": a["character"],
                            "pitch": span["pitch_hz"],
                            "reason": disputed,
                        }
                    )
                    continue
                choices = [b for b in second if matches(a, b, span["pitch_hz"])]
                if not choices:
                    rejected.append(
                        {
                            "start": a["start"],
                            "end": a["end"],
                            "symbol": a["character"],
                            "pitch": span["pitch_hz"],
                            "reason": "two-reader mark or grouping disagreement",
                        }
                    )
                    continue
                b = min(choices, key=lambda c: abs(c["end"] - a["end"]))
                keys.append(
                    {
                        "symbol": b["symbol"],
                        "start": round((a["start"] + b["start"]) / 2, 4),
                        "end": round((a["end"] + b["end"]) / 2, 4),
                        "a_end": a["end"],
                        "b_end": b["end"],
                        "a_word": a["word_end"],
                        "b_word": b["word_after"],
                        "pitch": round(center(span["pitch_hz"])),
                        "mark_ms": [round(1000 * (m["end"] - m["start"]), 1) for m in a["marks"]],
                        "code": a["pattern"],
                    }
                )
            accepted.extend(keys)
    # Choose the stronger lane throughout each overlapping pair of keyed passages. The
    # field decoder receives the original mono mixture and never receives this decision.
    lanes = [(s["start"], s["end"], center(s["frequency_hz"])) for s in reports["b"]["spans"]]
    suppress = []
    for i, (a0, a1, f) in enumerate(lanes):
        for b0, b1, g in lanes[i + 1 :]:
            a, b = max(a0, b0), min(a1, b1)
            if b - a < 0.15 or abs(f - g) < 90:
                continue
            x, y = level(audio, a, b, f, rate), level(audio, a, b, g, rate)
            stronger, weaker = (f, g) if x > y else (g, f)
            db = float(20 * np.log10((max(x, y) + 1e-9) / (min(x, y) + 1e-9)))
            mixtures.append(
                {
                    "start": a,
                    "end": b,
                    "foreground_hz": stronger,
                    "rival_hz": weaker,
                    "foreground_to_rival_db": round(db, 2),
                }
            )
            suppress.append((a, b, weaker))
    # De-duplicate multiple independent passes by the same reader.
    ordered = []
    for key in sorted(accepted, key=lambda k: (k["start"], k["end"])):
        if any(
            a < (key["start"] + key["end"]) / 2 < b and abs(key["pitch"] - f) < 65 for a, b, f in suppress
        ):
            rejected.append(
                {
                    "start": key["start"],
                    "end": key["end"],
                    "symbol": key["symbol"],
                    "pitch": key["pitch"],
                    "reason": "concurrent lower-level station",
                }
            )
            continue
        if ordered and key["start"] < ordered[-1]["end"] - 0.015:
            prev = ordered[-1]
            if key["symbol"] == prev["symbol"] and abs(key["end"] - prev["end"]) < 0.035:
                continue
            a, b = max(key["start"], prev["start"]), min(key["end"], prev["end"])
            if abs(key["pitch"] - prev["pitch"]) < 100:
                raise ValueError(f"Unresolved competing segmentation in {src['id']} at {a}")
            winner, loser = sorted(
                [prev, key], key=lambda k: level(audio, a, b, k["pitch"], rate), reverse=True
            )
            rejected.append(
                {
                    "start": loser["start"],
                    "end": loser["end"],
                    "symbol": loser["symbol"],
                    "pitch": loser["pitch"],
                    "reason": "concurrent lower-level station",
                }
            )
            if winner is key:
                ordered[-1] = key
        else:
            ordered.append(key)
    # Break only at unresolved keying. Independently reviewed clear pauses can bridge senders.
    groups = []
    for key in ordered:
        if groups:
            prev = groups[-1][-1]
            a, b = prev["end"], key["start"]
            intervening = [
                r
                for r in second
                if a + 0.018 < (r["start"] + r["end"]) / 2 < b - 0.018
                and min(abs(center(r["pitch"]) - f) for f in (prev["pitch"], key["pitch"])) < 135
            ]
            intervening += [
                r
                for r in rejected
                if a + 0.018 < (r["start"] + r["end"]) / 2 < b - 0.018
                and r["reason"] != "concurrent lower-level station"
            ]
            clear_bridge = any(
                abs(a - left) < 0.04 and abs(b - right) < 0.04 for left, right in study["bridges"]
            )
            uncertain_gap = any(min(stop, b) - max(start, a) > 0.05 for start, stop in study.get("barriers", []))
            if (not uncertain_gap and b - a <= 1.8 and not intervening) or clear_bridge:
                groups[-1].append(key)
                continue
        groups.append([key])
    cases, decisions = [], []
    bounds = [(r["start"], r["end"]) for r in second]
    seconds = len(audio) / rate
    for group in groups:
        head, tail = group[0]["start"], group[-1]["end"]
        prev = max((e for _, e in bounds if e < head - 0.023), default=0)
        after = min((s for s, _ in bounds if s > tail + 0.023), default=seconds)
        start = max(0, head - 0.55, (prev + head) / 2 if prev else 0)
        stop = min(seconds, tail + 0.55, (after + tail) / 2 if after < seconds else seconds)
        text, handoffs = "", []
        for i, key in enumerate(group):
            if i:
                prev = group[i - 1]
                gap = key["start"] - prev["end"]
                confirmed_turn = any(
                    abs(prev["end"] - left) < 0.04 and abs(key["start"] - right) < 0.04
                    for left, right in study.get("turn_pairs", [])
                )
                switched = abs(key["pitch"] - prev["pitch"]) > 180 or confirmed_turn
                if switched and any(abs(key["start"] - t) < 0.05 for t in study["handoffs"]):
                    handoffs.append(i)
                if switched or gap > 1.8:
                    space = True
                elif prev["a_word"] == prev["b_word"]:
                    space = prev["a_word"]
                else:
                    # Adjudicate the gap relative to the same local sender's measured element lengths.
                    local = [
                        x for x in group[max(0, i - 5) : i + 5] if abs(x["pitch"] - key["pitch"]) < 100
                    ]
                    units = [
                        ms / (3 if m == "-" else 1) for x in local for m, ms in zip(x["code"], x["mark_ms"])
                    ]
                    unit = statistics.median(units)
                    threshold = (3 * 7) ** 0.5 * unit / 1000
                    # Farnsworth senders lengthen both kinds of spaces. Use the verified nearby
                    # letter gaps to set the letter scale independently of the target gap.
                    known = [
                        y["start"] - x["end"]
                        for x, y in itertools.pairwise(local)
                        if not x["a_word"] and not x["b_word"] and 0 < y["start"] - x["end"] < 1.8
                    ]
                    if len(known) >= 3:
                        threshold = statistics.median(known) * (7 / 3) ** 0.5
                    space = gap > threshold
                    decisions.append(
                        {
                            "after": prev["end"],
                            "gap": round(gap, 4),
                            "threshold": round(threshold, 4),
                            "word": space,
                            "reason": "disputed spacing, local timed gaps",
                        }
                    )
                text += " " if space else ""
            text += key["symbol"]
        case_id = f"{src['id']}-{round(1000 * head):06}"
        tags = []
        if src["id"] == "florida":
            tags.append("hand-keyed")
        if src["id"] == "forty":
            tags.append("multiple-stations")
        if any(
            4 <= m["foreground_to_rival_db"] <= 14 and m["start"] < tail and m["end"] > head
            for m in mixtures
        ):
            tags.append("moderate QRM")
        cases.append(
            {
                "id": case_id,
                "source": src["id"],
                "path": src["id"] + ".mp3",
                "start": round(start, 5),
                "end": round(stop, 5),
                "text": text,
                "characters": group,
                "handoffs": handoffs,
                "tags": tags,
            }
        )
    return cases, {
        "source": src["id"],
        "original_seconds": seconds,
        "accepted": len(ordered),
        "excluded": rejected,
        "mixture_measurements": mixtures,
        "disputed_spacing": decisions,
        "reader_a_uncertain": coverage,
        "reader_b_coverage": reports["b"]["coverage_notes"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reads", type=Path, required=True)
    p.add_argument("--blind", type=Path, default=Path("runs/strict-field/blind"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with gzip.open(args.reads, "rt", encoding="utf8") as f:
        reads = json.load(f)
    sources = json.loads(Path(__file__).with_name("sources.json").read_bytes())
    study = json.loads(Path(__file__).with_name("adjudication.json").read_bytes())
    cases, files, audit = [], [], []
    for src in sources:
        audio, rate = sf.read(args.blind / (src["blind_id"] + ".wav"), dtype="float32")
        rows, notes = adjudicate(src, reads[src["id"]], audio, rate, study[src["id"]])
        for row in rows:
            for label, intervals in study[src["id"]].get("conditions", {}).items():
                if any(row["start"] < end and row["end"] > start for start, end in intervals):
                    row["tags"].append(label)
        for start, end in study[src["id"]].get("unkeyed", []):
            end = min([end] + [r["start"] for r in rows if start < r["start"] <= end])
            rows.append(
                {
                    "id": f"{src['id']}-quiet-{start}",
                    "source": src["id"],
                    "path": src["id"] + ".mp3",
                    "start": start,
                    "end": end,
                    "text": "",
                    "characters": [],
                    "handoffs": [],
                    "tags": ["unkeyed"],
                }
            )
        rows.sort(key=lambda r: r["start"])
        for left, right in itertools.pairwise(rows):
            if left["end"] > right["start"]:
                boundary = round((left["characters"][-1]["end"] + right["characters"][0]["start"]) / 2, 5)
                if not left["characters"][-1]["end"] <= boundary <= right["characters"][0]["start"]:
                    raise ValueError("Foreground marks overlap at a scoring boundary")
                left["end"], right["start"] = boundary, boundary
        last = 0
        missing = []
        for row in rows:
            if row["start"] < last - 0.002:
                raise ValueError(f"Overlapping scoring windows in {src['id']} at {last}")
            if row["start"] > last:
                missing.append([last, row["start"]])
            last = row["end"]
        if last < len(audio) / rate:
            missing.append([last, len(audio) / rate])
        notes["unscored_source_intervals"] = missing
        cases.extend(rows)
        audit.append(notes)
        files.append({"path": src["id"] + ".mp3", "sha256": src["sha256"]})
    args.out.write_bytes(
        (
            json.dumps(
                {"corpus": "archive", "files": files, "cases": cases, "audit": audit}, separators=(",", ":")
            )
            + "\n"
        ).encode()
    )
    for row in cases:
        print(row["id"], row["handoffs"], row["text"])


if __name__ == "__main__":
    main()
