"""Measure mark and pitch changes in paired original and stretched field recordings."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from acoustics import HERE, MEASUREMENTS, QUANTILES, descriptive, stress_counts
from survey_acoustics import inputs

from neural_decoder.field5_data import ROOT, SurveyAudio
from neural_decoder.field_data import catalog
from neural_decoder.survey_tempo import RATE, vary


def check(args):
    sys.path.insert(0, str(args.morsedecode.resolve()))
    from benchmarks.cw.measure import measure

    clips, _ = catalog(ROOT / "dec06/corpus.json")
    plan = SurveyAudio(
        args.surveys,
        args.seed,
        (c.sha for c in clips if c.split in ("train", "valid")),
        withhold=args.withhold,
    )
    plan.use_bank(args.bank)
    plan.bank.verify()
    rng = np.random.default_rng(args.seed)
    selected = set(rng.choice(len(plan.rows), args.count, replace=False))
    old, new, pairs = [], [], []
    usage = Counter()
    for _, c, edge, m, bank, index in inputs(plan, defaultdict(Counter)):
        if index not in selected:
            continue
        selected.remove(index)
        marks = np.array([(l, r) for key in edge["edges"] for l, r, k in key])
        x = bank.read(index, c)
        y, (boundaries, hz) = vary(x, c, (marks, edge["pitch"]), rng, usage, 1.0)
        if not np.all(np.isfinite(y)) or x.shape != y.shape or len(marks) != len(boundaries):
            raise ValueError("Changed mark count, length or amplitude range")
        if np.any(np.diff(boundaries.ravel()) < 0):
            raise ValueError("Overlapping keys")
        it = iter(boundaries)
        times = [[[*next(it), code] for l, r, code in key] for key in edge["edges"]]
        guide = dict(relative=True, pitch=hz, edges=times)
        calibrated = measure(
            np.round(y * 32768).clip(-32768, 32767).astype("<i2"), RATE, c.text, guide
        )
        if calibrated["alignment"] != "reviewed-marks":
            raise ValueError("No measured marks")
        a = {k: m.get(k) for k in MEASUREMENTS}
        b = {k: calibrated.get(k) for k in MEASUREMENTS}
        old.append(a)
        new.append(b)
        left, right = a["tone_hz"], b["tone_hz"]
        pairs.append(
            dict(
                mean_absolute_edge_change_ms=float(np.mean(abs(marks - boundaries)) * 1000),
                absolute_tone_change_hz=abs(left - right) if left and right else None,
            )
        )
    if selected or not len(new) == args.count:
        raise ValueError("Incomplete audit")
    return dict(
        seed=args.seed,
        inputs=plan.reports,
        identity=plan.identity,
        usage=usage,
        count=len(new),
        quantiles=QUANTILES,
        paired=descriptive(pairs),
        original=descriptive(old),
        varied=descriptive(new),
        baseline_stress=stress_counts(old),
        altered_stress=stress_counts(new),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surveys", nargs="+", type=Path)
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--withhold", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "tempo-check.json")
    p.add_argument("--morsedecode", type=Path, default=Path.home() / "MorseDecode")
    p.add_argument("--count", type=int, default=2500)
    p.add_argument("--seed", type=int, default=785383)
    a = p.parse_args()
    info = check(a)
    a.out.write_bytes((json.dumps(info, indent=2, sort_keys=True) + "\n").encode())
    print(info["usage"], info["paired"])
