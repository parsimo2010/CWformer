"""Lock development crop evidence without access to predictions or production models."""

import argparse
import gzip
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from neural_decoder import verified_cw as cw
from neural_decoder.field5_data import BENCH, ROOT, read
from neural_decoder.rf_pairs import sha256
from neural_decoder.select_field5 import old_cohorts, tail_cohorts

PARTS = [
    "hdsdr",
    "historical",
    "hdsdr-extra",
    "hdsdr-sweeps",
    "historical-sweeps",
    "hdsdr-deep",
    "wide",
    "wide-sweeps",
    "hdsdr-burst",
    "historical-extra",
    "external",
    "hdsdr-faint",
    "hdsdr-timing",
]
WITHHOLD = BENCH / "withhold-timing.json"
SPLIT = "valid"


def lines(path):
    with gzip.open(path, "rb") as f:
        yield from map(json.loads, f)


class Index:
    def __init__(self):
        self.by_clock = defaultdict(list)
        self.own = {}
        self.files = {}

    def survey(self, name, excluded, split=SPLIT, only=None):
        folder = ROOT / name
        receipt = read(folder / "lock.json")
        self.files[name] = sha256(folder / "lock.json")
        for key in ("catalog", "evidence"):
            if sha256(folder / (key + ".jsonl.gz")) != receipt[key]:
                raise ValueError("Survey evidence changed")
        pending = {}
        for r in lines(folder / "catalog.jsonl.gz"):
            ch = r["channel"]
            if ch["split"] != split or only and ch["capture_sha256"] not in only:
                continue
            for c in r["clips"]:
                if c["id"] not in excluded:
                    pending[c["id"]] = (ch, c)
        for note in lines(folder / "evidence.jsonl.gz"):
            ident = note["id"]
            if ident not in pending:
                continue
            ch, c = pending.pop(ident)
            if note["pcm_sha256"] != c["pcm_sha256"] or not note["guide"]["relative"]:
                raise ValueError("Changed or unaligned evidence")
            origin = ch["render_start_capture_seconds"] + c["start_frame"] / 8000
            pitch = ch["offset_hz"] + note["guide"]["pitch"] - 700
            marks = note["guide"]["edges"]
            self.own[ident] = (origin, pitch, ch, marks)
            for j, edges in enumerate(marks):
                absolute = [(origin + s, origin + e) for s, e, _ in edges]
                for sec in range(int(absolute[0][0]), int(absolute[-1][1]) + 1):
                    self.by_clock[ch["capture_sha256"], ch["stream"], sec].append(
                        (ident, j, absolute, pitch)
                    )
        if pending:
            raise ValueError("Missing guide")

    def boundary(self, source, stream, hz, cut, side, anchor):
        matches = []
        if side == "left" and not cut <= anchor or side == "right" and not anchor <= cut:
            raise ValueError("Reference outside crop")
        for ident, j, marks, pitch in self.by_clock.get((source, stream, int(cut)), ()):
            if abs(pitch - hz) > 24 or not cw.crossing(marks, cut, side, anchor):
                continue
            matches.append(
                dict(
                    clip=ident,
                    key=j,
                    delta_hz=round(pitch - hz, 4),
                    anchor_s=round(anchor - cut, 6),
                    marks_s=[[round(a - cut, 6), round(b - cut, 6)] for a, b in marks],
                )
            )
        if len(matches) == 1:
            return matches[0]
        return None


def sides(index, source, stream, left, right, start, end, f0, f1):
    out = {}
    for key, cut, anchor, hz in (("left", left, start, f0), ("right", right, end, f1)):
        mark = index.boundary(source, stream, hz, cut, key, anchor)
        if mark:
            out[key] = mark
    return out


def windows(index, case, manifest, aliases):
    first, last = case["characters"][0], case["characters"][-1]
    if "survey" in manifest and not "reviewed_windows" in manifest:
        w = next(w for w in manifest["survey"] if w["blind_id"] == Path(case["path"]).stem)
        source = w["source"]
        offset = 0
        freq = w["frequency_offset_hz"] - 700
        channel = 0
    elif case["source"] in aliases:
        src = aliases[case["source"]]
        source = src["sha256"]
        channel = case.get("channel", 0)
        if src["identical_stereo"]:
            channel = 0
        offset = freq = 0
    else:
        w = manifest["reviewed_windows"][case["window"]]
        if w["source"] != case["source"] or w["path"] != case["path"]:
            raise ValueError("Window identity mismatch")
        source = w["source"]
        offset = w["start_frame"] / 48000
        freq = w["native_offset_hz"] - 700
        channel = 0
    return sides(
        index,
        source,
        channel,
        offset + case["start"],
        offset + case["end"],
        offset + first["start"],
        offset + last["end"],
        freq + first["pitch"],
        freq + last["pitch"],
    )


def old_guides(root, out):
    """Anchor complete references on pre-existing human review clocks only."""
    logs = (
        "clip-evidence.jsonl.gz",
        "targeted-rescan/decisions.jsonl.gz",
        "hdsdr-dec05/decisions.jsonl.gz",
        "hdsdr-dec05/review-evidence.tar.gz",
    )
    for name in logs:
        out[name] = sha256(root / name)
    data = {}
    for r in lines(root / logs[0]):
        seq = r["reader_a_marks_ms"]
        if seq:
            data[r["id"]] = (seq[0][0] / 1000, seq[-1][1] / 1000, r["reader_a_carrier"])
    for row in lines(root / logs[1]):
        for c in row["clips"]:
            marks = c["edges"]
            data[c["id"]] = (marks[0][0][0], marks[-1][-1][1], c["pitch_hz"])
    need = {r["id"] for r in lines(root / logs[2]) if r["id"].startswith("A")}
    blind = {}
    with tarfile.open(root / logs[3]) as f:
        for r in map(json.loads, f.extractfile("blind-reads.jsonl")):
            if r["id"] in need:
                blind[r["id"]] = r["letters"]
    for c in lines(root / logs[2]):
        if c["id"] not in blind:
            continue
        seq = blind[c["id"]][c["blind_first"] : c["blind_last"] + 1]
        if not seq or len(seq) != c["blind_last"] - c["blind_first"] + 1:
            continue
        t = c["first_frame"] / 8000
        data[c["clip_id"]] = (seq[0]["start"] - t, seq[-1]["end"] - t, c["measured_pitch_hz"])
    return data


def natural(index, clip, anchors, channels):
    if clip.id not in anchors:
        return None
    start, end, pitch = anchors[clip.id]
    duration = clip.frames / clip.rate
    if not 0 <= start < end <= duration + 1e-6:
        return None
    ch = channels[clip.id]
    if ch:
        base = ch["rf_hz"] - ch["capture_center_hz"] if ch.get("rf_hz") else ch["offset_hz"]
        pitch = base + pitch - ch["tone_hz"]
    origin = clip.render_start_seconds + clip.start / clip.rate
    return sides(
        index,
        clip.capture,
        0,
        origin,
        origin + duration,
        origin + start,
        origin + end,
        pitch,
        pitch,
    )


def cohort(name, items, index, blocked, anchors, channels, aliases, prior):
    path, rows, audio = items
    report = dict(
        references=cw.identity((k, v) for k, v, _, _ in cw.entries(rows)),
        manifest=sha256(path),
        edges={},
        excluded={},
        coverage=Counter(),
    )
    manifest = read(path)
    variants = {r["clip"]["id"]: r for r in manifest["cases"]} if name in ("rf", "stress") else {}
    missing = []
    for row, (k, text, tags, characters) in zip(rows, cw.entries(rows), strict=True):
        reason = cw.excluded(text, tags, keys=characters, withheld=k in blocked)
        if reason:
            report["excluded"][k] = reason
            continue
        report["coverage"]["eligible"] += 1
        if audio is not None:
            found = windows(index, row, manifest, aliases)
        elif name == "natural":
            found = natural(index, row, anchors, channels)
        elif name == "minus36":
            found = (
                None
                if k in prior["natural"]["unanchored"]
                else prior["natural"]["edges"].get(k, {})
            )
        elif name in ("rf", "stress"):
            par = variants[k]["parent"]
            if par not in channels or par in prior["natural"]["excluded"]:
                raise ValueError("Invalid parent")
            found = (
                None
                if "uneven-tempo-noise" in tags or par in prior["natural"]["unanchored"]
                else prior["natural"]["edges"].get(par, {})
            )
        elif name in ("tail20", "tail40"):
            origin, pitch, ch, marks = index.own[k]
            found = sides(
                index,
                row.capture,
                ch["stream"],
                origin,
                origin + row.frames / row.rate,
                origin + marks[0][0][0],
                origin + marks[-1][-1][1],
                pitch,
                pitch,
            )
        else:
            raise ValueError(name)
        if found is None:
            missing.append(k)
            report["coverage"]["no_anchor"] += 1
        elif found:
            report["edges"][k] = found
            report["coverage"].update(found.keys())
    report["unanchored"] = sorted(missing)
    cw.locked(rows, report)
    print(name, len(rows), len(report["excluded"]), dict(report["coverage"]), flush=True)
    return report


def build(review):
    sets = old_cohorts() | tail_cohorts(ROOT / "hdsdr")
    blocked = {r["id"] for r in read(WITHHOLD)["clips"]}
    aliases = {
        r["event"]: r
        for r in read(BENCH / "external-captures.json")
        if r["partition"][0][2] == SPLIT
    }
    valid = {r.id: r.text for r in sets["natural"][1]}
    channels = {
        c["id"]: r.get("channel")
        for r in read(sets["natural"][0])["recordings"]
        for c in r["clips"]
        if c["id"] in valid
    }
    if set(channels) != set(valid):
        raise ValueError("Unmatched original clips")
    index = Index()
    anchors = old_guides(review, index.files)
    print("reviewed", len(valid.keys() & anchors.keys()), "of", len(valid), flush=True)
    for part in PARTS:
        index.survey(part, blocked)
    result = {}
    for name, items in sets.items():
        if name in ("stress", "rf"):
            for v in read(items[0])["cases"]:
                if cw.normalize(v["clip"]["text"]) != cw.normalize(valid[v["parent"]]):
                    raise ValueError("Changed reference in derived audio")
        result[name] = cohort(name, items, index, blocked, anchors, channels, aliases, result)
    return dict(
        amendment=sha256(cw.RULE),
        scorer=sha256(Path(cw.__file__)),
        script=sha256(Path(__file__)),
        inputs=index.files,
        withhold=sha256(WITHHOLD),
        cohorts=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--out", type=Path, default=cw.EVIDENCE)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    record = build(a.review)
    if a.check:
        if read(a.out) != record:
            raise ValueError("Scoring evidence changed")
    else:
        a.out.write_bytes((json.dumps(record, indent=2, sort_keys=True) + "\n").encode())
