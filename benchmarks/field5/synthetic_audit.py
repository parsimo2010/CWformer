"""Apply the same field measurements to the new synthetic examples, with known edges."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from acoustics import HERE, MEASUREMENTS, QUANTILES, descriptive, levels, stress_counts

from neural_decoder.field5_audio import SR, keyed_waveform
from neural_decoder.field_data import catalog, encode_reference, resample
from neural_decoder.rf_pairs import sha256
from neural_decoder.sender_timing import SenderTimings


def audit(args):
    sys.path.insert(0, str(args.morsedecode.resolve()))
    from benchmarks.cw.measure import measure, patterns

    clips, meta = catalog(args.catalog)
    marks = json.loads(args.marks.read_bytes())
    if marks["catalog"] != meta["sha256"]:
        raise ValueError("Guide changed")
    timings = SenderTimings([c for c in clips if c.split == "train"], marks["rows"])
    generator = keyed_waveform
    if args.surveys:
        from neural_decoder.field5_data import SurveyAudio
        from neural_decoder.survey_rhythm import SurveyRhythms
        from neural_decoder.survey_synthetic import recorded_sender

        plan = SurveyAudio(
            args.surveys,
            586132,
            (c.sha for c in clips if c.split in {"train", "valid"}),
            withhold=getattr(args, "withhold", None),
        )
        timings = SurveyRhythms(plan)
        generator = recorded_sender
        if getattr(args, "pauses", False):
            from neural_decoder.survey_spacing import spaced_sender

            generator = spaced_sender
        if getattr(args, "bursts", False):
            from neural_decoder.survey_bursts import burst_sender

            generator = burst_sender
        print(timings.counts, flush=True)
    bank = []
    noise = {}
    for path in sorted(Path("recordings").glob("noise_*.wav")):
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
        bank.append(resample(audio[:, 0], rate, SR))
        noise[path.name] = sha256(path)
    if not bank:
        raise ValueError("Missing training noise")
    rows = []
    counts = Counter()
    settings = []
    tokens = 0
    for seed in range(args.seed, args.seed + args.count):
        audio, label, m = generator(seed, noise_bank=bank, timings=timings)
        ticks = [[(a / SR, b / SR, mark) for a, b, mark in key["marks"]] for key in m["keys"]]
        if ["".join(v[2] for v in g) for g in ticks] != patterns(label)[0]:
            raise ValueError("Keyed pattern differs from training text")
        symbols = [tok for tok in encode_reference(label, extended=True) if tok != 1]
        if len(symbols) != len(ticks):
            raise ValueError("Not one token per character")
        tokens += len(symbols)
        guide = dict(edges=ticks, relative=True, pitch=m["pitch"])
        samples = np.round(audio * 32768).astype("<i2")
        row = measure(samples, SR, label, guide)
        if row["alignment"] != "reviewed-marks":
            raise ValueError("Unexpected mark alignment")
        edges = [(1000 * a, 1000 * b) for key in ticks for a, b, _ in key]
        calibrated = levels(samples.astype("f") / 32768, row.get("tone_hz"), edges)
        rows.append({k: row.get(k) for k in MEASUREMENTS} | calibrated)
        settings.append({k: m[k] for k in ["wpm", "snr_db", "width_hz", "peak_dbfs"]})
        counts["mode_" + m["mode"]] += 1
        if m["mode"] == "burst":
            counts["changes"] += m["pace_changes"]
            counts["hesitations"] += m["hesitations"]
            counts["shorter_than_2s"] += int(len(audio) < 2 * SR)
        if m.get("varied_words"):
            counts["pause_trials"] += 1
            counts["word_pauses"] += sum(k["word_before"] for k in m["keys"])
        counts.update({k: int(m[k]) for k in ("fading", "donor", "hand")})
        counts["qrm"] += m["qrm"] is not None
        if args.surveys:
            counts["delayed_path"] += int(m["selective"])
            counts["stronger_neighbour"] += int(bool(m["qrm"] and m["qrm"]["down_db"] < 0))
        counts["recorded_noise"] += m["noise_index"] >= 0
        counts["impulse_noise"] += m["impulse_count"] > 0
        counts["set_at_or_below_0dB"] += m["snr_db"] <= 0
        counts["set_at_or_below_5dB"] += m["snr_db"] <= 5
        if len(rows) % 500 == 0:
            print(len(rows), flush=True)
    result = dict(
        catalog_sha256=meta["sha256"],
        marks_sha256=sha256(args.marks),
        noise_sha256=noise,
        seed=args.seed,
        count=args.count,
        keyed_symbols=tokens,
        counts=counts,
        settings=descriptive(settings),
        quantiles=QUANTILES,
        stress=stress_counts(rows),
        measures=descriptive(rows),
    )
    if args.surveys:
        result.update(survey=timings.identity, donors=timings.counts, locks=plan.reports)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, default=Path("runs/field5/dec06/corpus.json"))
    p.add_argument("--marks", type=Path, default=Path("runs/v3-marks.json"))
    p.add_argument("--morsedecode", type=Path, default=Path.home() / "MorseDecode")
    p.add_argument("--seed", type=int, default=823102)
    p.add_argument("--count", type=int, default=2500)
    p.add_argument("--out", type=Path, default=HERE / "synthesis.json")
    p.add_argument("--surveys", nargs="+", type=Path)
    p.add_argument("--withhold", type=Path)
    style = p.add_mutually_exclusive_group()
    style.add_argument("--bursts", action="store_true")
    style.add_argument("--pauses", action="store_true")
    args = p.parse_args()
    if args.pauses and not args.surveys:
        p.error("Word variation requires surveyed donor clocks")
    if args.bursts and not args.surveys:
        p.error("Short passages require observed training rhythms")
    if args.surveys and args.out.resolve() == HERE / "synthesis.json":
        p.error("Choose a separate output for the new training analysis")
    report = audit(args)
    args.out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(report["counts"], report["stress"])


if __name__ == "__main__":
    main()
