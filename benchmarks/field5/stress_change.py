"""Paired error changes on the registered perturbations of natural development cuts."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

if __package__ in ("", None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from neural_decoder.development_audit import edit_counts
from neural_decoder.field5_data import ROOT, read
from neural_decoder.select_field5 import STRESS, identity, old_cohorts
from neural_decoder.train_field import normalize


def paired(a, b):
    delta = b["edits"] - a["edits"]
    return Counter(
        clips=1,
        characters=a["characters"],
        a=a["edits"],
        b=b["edits"],
        better=int(delta < 0),
        worse=int(delta > 0),
        tie=int(delta == 0),
        saved=max(0, -delta),
        added=max(0, delta),
        **{
            k: b[k] - a[k]
            for k in (
                "letter_del",
                "letter_ins",
                "letter_sub",
                "space_ins",
                "space_del",
                "space_sub",
                "space_only_edits",
                "first",
                "last",
            )
        },
    )


def report(pairs):
    """Keep dependencies between the three perturbations of the same passage."""
    result = defaultdict(Counter)
    categories = defaultdict(Counter)
    for row, mode, e1, e2 in pairs:
        changes = paired(e1, e2)
        groups = ["all", mode]
        if row.wpm:
            groups.append(
                "<=20 WPM" if row.wpm <= 20 else "20-35 WPM" if row.wpm <= 35 else ">35 WPM"
            )
        else:
            groups.append("unknown speed")
        groups.append("real time <=3s" if row.frames <= row.rate * 3 else "real time >3s")
        groups.append("initially exact" if not e1["edits"] else "initially in error")
        for g in groups:
            result[g].update(changes)
        for tag, value in (("passage", row.id), ("source", row.capture)):
            categories[tag][value] += changes["b"] - changes["a"]
    by_group = {}
    for k, counts in categories.items():
        d = list(counts.values())
        by_group[k] = dict(
            groups=len(d),
            better=sum(v < 0 for v in d),
            worse=sum(v > 0 for v in d),
            tie=d.count(0),
            best=min(d),
            worst=max(d),
            sum=sum(d),
            largest_three=sum(sorted((v for v in d if v > 0), reverse=True)[:3]),
        )
    return dict(strata=dict(result), cluster=by_group)


def run(models):
    sets = old_cohorts()
    valid = {r.id: r for r in sets["natural"][1]}
    path, clips, _ = sets["stress"]
    data = read(path)
    if data["split"] != "valid":
        raise ValueError("Only the held-back development perturbations are eligible")
    info = {r["clip"]["id"]: r["parent"] for r in data["cases"]}
    if len(clips) != len(info) or set(info.values()) - valid.keys():
        raise ValueError("Invalid source identifiers")
    observations = []
    for clip in clips:
        original = valid[info[clip.id]]
        (mode,) = clip.tags
        if mode not in STRESS or clip.text != original.text or original.capture != clip.capture:
            raise ValueError("Mismatch with parent passage")
        observations.append((clip.id, original, mode))
    if Counter((r.id, k) for _, r, k in observations) != Counter(
        (i, k) for i in set(info.values()) for k in STRESS
    ):
        raise ValueError("Require the full set of controlled perturbations")
    mapping = {read(f)["path"]: f.parent for f in (ROOT / "development").glob("*/summary.json")}
    sets_id = identity("stress", *sets["stress"])
    outputs = {}
    for name in models:
        (d,) = [v for k, v in mapping.items() if k.endswith("/" + name)]
        a = read(d / "summary.json")
        rec = read(d / a["predictions"]["stress"])
        if rec["features"] != sets_id or rec["checkpoint"] != d.name or d.name != a["sha256"]:
            raise ValueError("Development inputs differ")
        counts = {
            i: edit_counts(normalize(r.text), rec["predictions"][i]) for i, r, _ in observations
        }
        scores = a["development"]["stress"]
        for k in ("edits", "characters", "clips"):
            if k in scores and sum(c[k] for c in counts.values()) != scores[k]:
                raise ValueError("Unreconciled stress score")
        outputs[name] = (a["sha256"], counts)
    base = models[0]
    return dict(
        parent=base,
        conditions=STRESS,
        identity=sets_id,
        sha256={n: h for n, (h, _) in outputs.items()},
        delta={
            n: report((r, k, outputs[base][1][i], outputs[n][1][i]) for i, r, k in observations)
            for n in models[1:]
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if not 2 <= len(args.models) == len(set(args.models)):
        p.error("Specify a baseline and at least one distinct candidate")
    result = run(args.models)
    args.out.write_bytes((json.dumps(result, sort_keys=True, indent=2) + "\n").encode())
    for name, r in result["delta"].items():
        print(name, r["cluster"])
