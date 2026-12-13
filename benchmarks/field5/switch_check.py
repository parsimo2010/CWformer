"""Exercise complete, blind-reviewed, train-only handoffs before training."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neural_decoder.field5_data import ROOT, SurveyAudio
from neural_decoder.field_data import catalog, encode_reference
from neural_decoder.survey_switches import Switches


def check(args):
    clips, _ = catalog(ROOT / "dec06/corpus.json")
    survey = SurveyAudio(
        args.surveys,
        args.seed,
        (c.sha for c in clips if c.split in {"train", "valid"}),
        withhold=args.withhold,
    )
    survey.use_bank(args.bank)
    survey.bank.verify()
    data = Switches(survey)
    used = Counter()
    duration = []
    power = []
    for i in range(args.count):
        x, label, text = data.example(np.random.default_rng([args.seed, i, 8753]), used)
        if not np.isfinite(x).all() or not 0 < float(np.max(abs(x))) <= 0.971:
            raise ValueError("Invalid handoff waveform")
        if encode_reference(text, extended=True) != label:
            raise ValueError("Changed transmitted text")
        duration.append(len(x) / 8000)
        power.append(float(10 * np.log10(np.mean(x * x))))

    def stats(seq):
        return dict(
            zip(
                ("min", "q10", "median", "q90", "max"),
                np.quantile(seq, [0, 0.10, 0.50, 0.90, 1]).tolist(),
            )
        )

    return dict(
        seed=args.seed,
        source=survey.identity,
        bank=survey.bank.hash,
        inputs=survey.reports,
        eligible=data.eligible,
        sources=len(data.groups),
        exposures=used,
        duration_seconds=stats(duration),
        mean_power_dbfs=stats(power),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surveys", type=Path, nargs="+")
    p.add_argument("--bank", type=Path, required=True)
    p.add_argument("--withhold", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=1024)
    p.add_argument("--seed", type=int, default=785382)
    a = p.parse_args()
    result = check(a)
    a.out.write_bytes((json.dumps(result, indent=2, sort_keys=True) + "\n").encode())
    print(result["exposures"])
