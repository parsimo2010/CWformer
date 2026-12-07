"""Compare the frozen additional acoustic read with the registered passage boundaries."""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from edge_audit import COHORTS, HERE, RUN, digest


def compare(row, read, start):
    keys = row["characters"]
    ref = [{**c, "start": c["start"]-start, "end": c["end"]-start} for c in keys]
    unused = set(range(len(ref)))
    results = []
    for c in read["characters"]:
        same = [i for i in unused if ref[i]["code"] == c["pattern"]
                and abs(ref[i]["pitch"]-c["pitch"]) <= 40
                and max(abs(ref[i][key]-c[key]) for key in ("start","end")) <= 0.035]
        if same:
            i = min(same, key=lambda j: abs(ref[j]["end"] - c["end"]))
            unused.remove(i)
            results.append(dict(status="matched", index=i, symbol=c["symbol"],
                                endpoint_difference_ms=round(1000*(ref[i]["end"]-c["end"]), 2)))
            continue
        if c["end"] <= ref[0]["start"] + 0.015:
            edge, neighbor = "leading", ref[0]
        elif c["start"] >= ref[-1]["end"] - 0.015:
            edge, neighbor = "trailing", ref[-1]
        else:
            edge = "interior"
            neighbor = min(ref, key=lambda k: abs(c["end"] - k["end"]))
        delta = abs(neighbor["pitch"] - c["pitch"])
        results.append(dict(status=edge + ("_near_carrier" if delta <= 20 else "_other_carrier"),
                            delta_hz=round(delta,2), symbol=c["symbol"], pattern=c["pattern"],
                            start=c["start"], end=c["end"]))
    return dict(observations=results, unmatched_reference=sorted(unused))


def main():
    registry = json.loads((HERE / "edge-cases.json").read_bytes())
    raw = RUN / "independent-read.json"
    bundle = HERE / "edge-independent-read.json.gz"
    if raw.is_file() and not bundle.exists():
        bundle.write_bytes(gzip.compress(raw.read_bytes(), mtime=0))
    original = gzip.decompress(bundle.read_bytes())
    if digest(original) != "f6332a5e39726306e066188305f7cfb7fc139ed7e9ad3cf4b1587f9640a41f75":
        raise ValueError("Independent read changed")
    reads = json.loads(original)["files"]
    if reads.keys() != registry.keys():
        raise ValueError("Incomplete acoustic re-read")
    sources = {}
    for name,(f,_,_) in COHORTS.items():
        b = (HERE.parent/(f + ".json")).read_bytes()
        sources[name] = digest(b), {c["id"]:c for c in json.loads(b)["cases"]}
    reports, counts = {}, defaultdict(Counter)
    for name, info in registry.items():
        cohort = info["cohort"]
        sha, cases = sources[cohort]
        if sha != info["manifest"] or reads[name]["sha256"] != info["audio_sha256"]:
            raise ValueError("Different input, original clock or reference")
        case = cases[info["case"]]
        result = compare(case, reads[name], info["start"])
        reports[name] = result
        total = counts[cohort]
        total.update(cases=1, reference_keyed=len(case["characters"]),
                     independently_read=len(reads[name]["characters"]),
                     unmatched_reference=len(result["unmatched_reference"]))
        categories = [c["status"] for c in result["observations"]]
        total.update(categories)
        total["cases_with_near_carrier_edge_key"] += int(any(
            v in ("leading_near_carrier","trailing_near_carrier") for v in categories))
    out = dict(reader=digest(original), counts=counts, cases=reports)
    (HERE / "edge-results.json").write_bytes((json.dumps(out,indent=2)+"\n").encode())
    for name, count in counts.items():
        print(name, dict(count))


if __name__ == "__main__":
    main()
