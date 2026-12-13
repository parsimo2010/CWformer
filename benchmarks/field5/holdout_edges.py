"""Freeze verified-CW test membership and crop evidence before receiver selection.

Only the independently timed references and accepted survey guide files are used.
Keep these results out of the development objective.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from edge_evidence import PARTS, WITHHOLD, Index, lines, sides, windows
from receiver_compare import CASES, write

from neural_decoder import verified_cw as cw
from neural_decoder.field5_data import BENCH, read
from neural_decoder.rf_pairs import sha256

OUT = BENCH / "test-edges.json"


def published(index, c, guide):
    ch = guide["channel"]
    src = guide["capture_sha256"]
    if src != c["source"] or cw.normalize(c["text"]) != cw.normalize(guide["text"]):
        raise ValueError("Historical channel or transcript differs " + c["id"])
    a, b = guide["start_s"], guide["end_s"]
    edges = guide["edges"]
    if len(edges) != len(c["characters"]) or any(
        abs(m[-1][1] - char["end"]) > 0.001
        for char, m in zip(c["characters"], edges, strict=True)
    ):
        raise ValueError("Historical acoustic clocks changed")
    pitch = ch["offset_hz"] + guide["pitch_hz"] - ch["tone_hz"]
    return sides(index, src, 0, a, b, a + edges[0][0][0], a + edges[-1][-1][1], pitch, pitch)


def quadrature(index, c, manifest, aliases):
    row = manifest["reviewed_windows"][c["window"]]
    src = aliases[c["source"]]
    if (
        row["source"] != c["source"]
        or row["original_sha256"] != src["sha256"]
        or row["path"] != c["path"]
    ):
        raise ValueError("RF recording mismatch")
    t = row["original_start_frame"] / row["source_rate"]
    first, last = c["characters"][0], c["characters"][-1]
    base = row["original_offset_hz"] - 700
    return sides(
        index,
        src["sha256"],
        0,
        t + c["start"],
        t + c["end"],
        t + first["start"],
        t + last["end"],
        base + first["pitch"],
        base + last["pitch"],
    )


def build(review):
    index = Index()
    ref = review / "dec06-20m/decisions.jsonl.gz"
    guides = {v["clip_id"]: v for v in lines(ref)}
    index.files["historical-20m"] = sha256(ref)
    sources = BENCH / "external-captures.json"
    index.files["aliases"] = sha256(sources)
    aliases = {s["event"]: s for s in read(sources) if s["partition"][0][2] == "test"}
    blocked = {c["id"] for c in read(WITHHOLD)["clips"]}
    for pack in PARTS:
        if pack in ("historical", "historical-extra", "external"):
            index.survey(pack, blocked, split="test")
    result = {}
    for name, (filename, _) in CASES.items():
        path = Path("benchmarks") / filename
        manifest = read(path)
        rows = manifest["cases"]
        if name == "published-20m" and manifest["review"] != sha256(ref):
            raise ValueError("Different historical review")
        rule = dict(
            references=cw.identity((k, v) for k, v, _, _ in cw.entries(rows)),
            manifest=sha256(path),
            edges={},
            excluded={},
            coverage=Counter(),
            unanchored=[],
        )
        for c, (k, text, tags, chars) in zip(rows, cw.entries(rows), strict=True):
            reason = cw.excluded(text, tags, keys=chars, withheld=k in blocked)
            if reason:
                rule["excluded"][k] = reason
                continue
            rule["coverage"]["eligible"] += 1
            if name == "published-20m":
                found = published(index, c, guides[k])
            elif name == "rf-holdout":
                found = quadrature(index, c, manifest, aliases)
            else:
                found = windows(index, c, manifest, aliases)
            if found:
                rule["edges"][k] = found
                rule["coverage"].update(found.keys())
        cw.locked(rows, rule)
        print(name, len(rows), len(rule["excluded"]), dict(rule["coverage"]), flush=True)
        result[name] = rule
    return dict(
        amendment=sha256(cw.RULE),
        scorer=sha256(Path(cw.__file__)),
        script=sha256(Path(__file__)),
        development_method=sha256(HERE / "edge_evidence.py"),
        inputs=index.files,
        withhold=sha256(WITHHOLD),
        cohorts=result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = build(args.review)
    if args.check:
        if read(OUT) != data:
            raise ValueError("Different test evidence")
    else:
        write(OUT, data)
