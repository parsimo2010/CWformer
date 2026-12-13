"""Paired raw-clock comparisons on the two development tails, after scoring.

The resampling unit is one minute of a single source including all stations
heard in that interval. Resampling conditions on the two development captures.
No test sets are loaded by this script.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural_decoder.development_audit import ranges
from neural_decoder.field5_data import ROOT, read
from neural_decoder.select_field5 import identity, objective, tail_cohorts
from neural_decoder.train_field import distance, normalize

SEED = 772151
REPLICATES = 4000


def paired(blocks):
    """First two columns are reference length and count. Later columns are edits."""
    if not blocks:
        raise ValueError("No occupied source blocks")
    rng = np.random.default_rng(SEED)
    totals = np.asarray([v for group in blocks for v in group], dtype=np.int64).sum(axis=0)
    if totals.size < 4 or totals[0] == 0:
        raise ValueError("Need two scores on shared text")
    samples = np.zeros((REPLICATES, len(totals)), dtype=np.int64)
    for group in blocks:
        if not group:
            continue
        if any(block[0] <= 0 for block in group):
            raise ValueError("Empty block included")
        points = np.asarray(group)
        draw = rng.integers(0, len(points), size=(REPLICATES, len(points)))
        samples += points[draw].sum(axis=1)
    changes = []
    for col in range(3, len(totals)):
        delta = (samples[:, col] - samples[:, 2]) / samples[:, 0]
        lo, hi = np.percentile(100 * delta, [2.5, 97.5])
        changes.append(
            dict(
                change_pp=100.0 * (totals[col] - totals[2]) / totals[0],
                lo=float(lo),
                hi=float(hi),
            )
        )
    return dict(
        occupied_minutes=[len(g) for g in blocks],
        characters=int(totals[0]),
        clips=int(totals[1]),
        edits=totals[2:].tolist(),
        changes=changes,
    )


def select(models):
    files = list((ROOT / "development").glob("*/summary.json"))
    by_path = {read(p)["path"]: p for p in files}
    if len(files) != len(by_path):
        raise ValueError("Ambiguous path of development checkpoint")
    summaries = []
    for model in models:
        hits = [p for k, p in by_path.items() if k.endswith("/" + model)]
        if len(hits) != 1:
            raise ValueError("Unknown or reused suffix " + model)
        path = hits[0]
        data = read(path)
        scores = objective(data["development"])
        if data["sha256"] != path.parent.name or any(data[k] != v for k, v in scores.items()):
            raise ValueError("Changed development result")
        summaries.append(data)
    return summaries


def compare(summaries):
    scores = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: np.zeros(len(summaries) + 2, np.int64)))
    )
    sets = tail_cohorts(ROOT / "hdsdr")
    for name, items in sets.items():
        predictions = []
        digest = identity(name, *items)
        for s in summaries:
            d = read(ROOT / "development" / s["sha256"] / s["predictions"][name])
            if d["checkpoint"] != s["sha256"] or d["features"] != digest:
                raise ValueError("Changed development predictions")
            predictions.append(d["predictions"])
        clips = {r.id for r in items[1]}
        if len(clips) != len(items[1]) or not all(set(p) == clips for p in predictions):
            raise ValueError("Unpaired cohort")
        for r in items[1]:
            target = normalize(r.text)
            block = int((r.render_start_seconds + r.start / r.rate) // 60)
            row = np.array(
                [len(target), 1] + [distance(target, normalize(p[r.id])) for p in predictions]
            )
            for k in set(ranges(r)):
                scores[k][name][block] += row
        total = np.sum(list(scores["all"][name].values()), axis=0)
        for i, s in enumerate(summaries):
            v = s["development"][name]
            if (total[0], total[1], total[i + 2]) != (v["characters"], v["clips"], v["edits"]):
                raise ValueError("Scoring differs from registered result")
    return {
        k: paired([[groups[name][t] for t in sorted(groups[name])] for name in sets])
        for k, groups in scores.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    src = select(args.models)
    data = dict(
        seed=SEED,
        replicates=REPLICATES,
        models=[
            {
                k: r[k]
                for k in (
                    "path",
                    "sha256",
                    "objective",
                    "arm",
                    "step",
                    "parent",
                    "seed",
                    "survey",
                )
            }
            for r in src
        ],
        results=compare(src),
    )
    print(data["results"]["all"])
    args.out.write_bytes((json.dumps(data, indent=2, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main()
