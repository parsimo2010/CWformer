"""Measure the complete eligible training partition of independently reviewed extensions."""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from acoustics import HERE, MEASUREMENTS, QUANTILES, descriptive, levels, stress_counts

from neural_decoder.field5_data import ROOT, SurveyAudio, ledger
from neural_decoder.field_data import catalog, read_clip


def analyze(job):
    group, clip, edge, row, bank, index = job
    signal = bank.read(index, clip) if bank else read_clip(group, clip)
    edges = [(1000 * a, 1000 * b) for key in edge["edges"] for a, b, _ in key]
    current = {k: row.get(k) for k in MEASUREMENTS}
    current.update(levels(signal, edge["pitch"], edges))
    return current


def inputs(plan, by_source):
    eligible = {c.id: (c, i) for i, (_, c, _) in enumerate(plan.rows)}
    directories = list(dict.fromkeys(folder for folder, _, _ in plan.rows))
    for folder in directories:
        guides = ledger(folder / "evidence.jsonl.gz")
        for r in ledger(folder / "catalog.jsonl.gz"):
            for c in r["clips"]:
                guide = next(guides)
                if guide["id"] != c["id"] or guide["pcm_sha256"] != c["pcm_sha256"]:
                    raise ValueError("Misaligned evidence")
                if c["id"] not in eligible:
                    continue
                clip, index = eligible.pop(c["id"])
                tally = by_source[clip.capture]
                tally["clips"] += 1
                tally["frames"] += clip.frames
                tally["keys"] += len(guide["guide"]["edges"])
                tally["characters"] += len(c["text"])
                tally[c["measurements"]["alignment"]] += 1
                tally.update(clip.tags)
                yield folder, clip, guide["guide"], c["measurements"], plan.bank, index
        if next(guides, None) is not None:
            raise ValueError("Unused measurement data")
    if eligible:
        raise ValueError("Missing eligible training audio")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folders", type=Path, nargs="+")
    ap.add_argument("--withhold", type=Path)
    ap.add_argument("--out", type=Path, default=HERE / "survey-training-audio.json")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--catalog", type=Path, default=ROOT / "dec06/corpus.json")
    ap.add_argument(
        "--bank", type=Path, help="Read previously checked training PCM in batch order"
    )
    args = ap.parse_args()
    clips, _ = catalog(args.catalog)
    s = SurveyAudio(
        args.folders,
        586132,
        (c.sha for c in clips if c.split in {"train", "valid"}),
        withhold=args.withhold,
    )
    s.plan(0)
    if args.bank:
        s.use_bank(args.bank)
        s.bank.verify()
    print("training", len(s.rows), "batches", len(s.batches), s.dropped, flush=True)
    by_source = defaultdict(Counter)
    data = []
    jobs = iter(inputs(s, by_source))
    with ThreadPoolExecutor(args.workers) as pool:
        from itertools import islice

        while batch := list(islice(jobs, 512)):
            data.extend(pool.map(analyze, batch))
            if len(data) % 5120 == 0:
                print(len(data), len(s.rows), flush=True)
    if len(data) != len(s.rows):
        raise ValueError("Missing training data")
    totals = sum(by_source.values(), Counter())
    report = dict(
        split="train",
        sources=len(by_source),
        identity=s.identity,
        reviews={Path(k).name: v for k, v in s.reports.items()},
        samples=totals["frames"],
        rate=8000,
        clips=totals["clips"],
        batches=len(s.batches),
        totals=totals,
        by_source=by_source,
        removed=s.dropped,
        stress=stress_counts(data),
        quantiles=QUANTILES,
        measures=descriptive(data),
    )
    args.out.write_bytes((json.dumps(report, indent=2, sort_keys=True) + "\n").encode())
    print(report["stress"])


if __name__ == "__main__":
    main()
