"""Measure training audio only, including level, spectral support, marks, fades and timing."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.field_data import catalog, read_clip
from neural_decoder.rf_pairs import sha256

QUANTILES = [1, 5, 25, 50, 75, 95, 99]
MEASUREMENTS = [
    "snr_250hz_db",
    "tone_hz",
    "character_wpm",
    "element_jitter_pct",
    "dit_ms",
    "dah_dit_ratio",
    "letter_spacing_ratio",
    "word_spacing_ratio",
    "letter_jitter_pct",
    "word_jitter_pct",
    "mark_level_span_db",
    "farnsworth_ratio",
]


def db(value):
    return float(10 * np.log10(np.maximum(1e-15, value)))


def descriptive(values):
    rows = list(values)
    return {
        key: {"n": len(data), "quantiles": np.round(np.percentile(data, QUANTILES), 3).tolist()}
        for key in sorted(set().union(*(row.keys() for row in rows)))
        if (data := [r[key] for r in rows if r.get(key) is not None])
    }


def levels(audio, pitch, edges):
    """Compute robust narrowband carrier and background statistics in key-down / key-up interiors."""
    if len(audio) < 240:
        return {}
    audio = audio.astype("f")
    f, p = signal.welch(audio, fs=8000, nperseg=min(1024, len(audio)), nfft=1024)
    total = np.cumsum(p)
    if total[-1] <= 1e-10:
        return {}
    low, high = f[np.searchsorted(total, np.array([0.05, 0.95]) * total[-1])]
    rms = db(np.mean(audio**2))
    result = {
        "rms_dbfs": rms,
        "peak_dbfs": db(np.max(audio**2)),
        "crest_db": db(np.max(audio**2)) - rms,
        "bandwidth_90_hz": high - low,
        "duration_seconds": len(audio) / 8000,
    }
    if pitch is None or len(edges) < 4 or pitch < 150 or pitch >= 3800:
        return result
    # The demodulated complex amplitude includes a factor 2 for the real waveform.
    mixed = 2 * audio * np.exp(-2j * np.pi * pitch * np.arange(len(audio)) / 8000).astype("F")
    slow = signal.resample_poly(mixed, 1, 8)
    base = signal.sosfiltfilt(signal.butter(3, 115, fs=1000, output="sos"), slow)
    trims = np.rint(np.asarray(edges)).astype(int)
    on = []
    off = []
    slopes = []
    for i, (a, b) in enumerate(trims):
        if a < 0 or b > len(base) or b <= a + 9:
            continue
        cut = (b - a) // 4
        x = base[a + cut : b - cut]
        on.append(np.mean(abs(x) ** 2) / 2)
        if len(x) >= 12:
            slopes.append(1000 / (2 * np.pi * 4) * np.angle(np.vdot(x[:-4], x[4:])))
        if i:
            last = trims[i - 1, 1]
            if a > last + 12:
                cut = (a - last) // 4
                off.append(np.mean(abs(base[last + cut : a - cut]) ** 2) / 2)
    if len(on) >= 4 and len(off) >= 3:
        down, up = np.median(on), np.median(off)
        result.update(key_dbfs=db(down), gap_dbfs=db(up), down_to_up_db=db(down) - db(up))
        if len(slopes) >= 4:
            result["intra_mark_detune_mad_hz"] = np.median(
                abs(np.asarray(slopes) - np.median(slopes))
            )
        if len(on) >= 8:
            lo, hi = np.percentile(on, [10, 90])
            result["down_spread_db"] = db(hi) - db(lo)
            diff = np.abs(np.diff(10 * np.log10(np.maximum(on, 1e-15))))
            result["successive_marks_median_db"] = np.median(diff)
            result["successive_marks_p90_db"] = np.percentile(diff, 90)
    return result


def field(path, marks):
    clips, meta = catalog(path)
    clips = [c for c in clips if c.split == "train"]
    m = json.loads(marks.read_bytes())
    if m["catalog"] != meta["sha256"]:
        raise ValueError("Measurement cache differs from training catalog")
    data = json.loads(path.read_bytes())
    annotations = {c["id"]: c["measurements"] for r in data["recordings"] for c in r["clips"]}
    support = Counter()
    rows = []
    for c in clips:
        row = annotations[c.id]
        support[row["alignment"]] += 1
        guide = m["rows"].get(c.id, {})
        if c.rate != 8000 or guide.get("sha", c.sha) != c.sha:
            raise ValueError("Guide or PCM clock mismatch")
        x = read_clip(path.parent, c)
        stats = levels(x, row.get("tone_hz"), guide.get("edges_ms", []))
        rows.append({k: row.get(k) for k in MEASUREMENTS} | stats)
    return {
        "catalog_sha256": sha256(path),
        "marks_sha256": sha256(marks),
        "split": "train",
        "clips": len(clips),
        "samples": sum(c.frames for c in clips),
        "rate": 8000,
        "sources": len({c.capture for c in clips}),
        "alignment": support,
        "stress": stress_counts(rows),
        "quantiles": QUANTILES,
        "measures": descriptive(rows),
    }


def stress_counts(rows):
    def count(key, test):
        values = [r[key] for r in rows if r.get(key) is not None]
        return {"clips": sum(bool(test(x)) for x in values), "measured": len(values)}

    return {
        "snr_le_5": count("snr_250hz_db", lambda x: x <= 5),
        "snr_le_0": count("snr_250hz_db", lambda x: x <= 0),
        "jitter_gt_10": count("element_jitter_pct", lambda x: x > 10),
        "wpm_le_10": count("character_wpm", lambda x: x <= 10),
        "wpm_gt_40": count("character_wpm", lambda x: x > 40),
        "wpm_gt_50": count("character_wpm", lambda x: x > 50),
        "mark_span_gt_10": count("mark_level_span_db", lambda x: x > 10),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, default=Path("runs/field5/dec06/corpus.json"))
    parser.add_argument("--marks", type=Path, default=Path("runs/v3-marks.json"))
    parser.add_argument("--out", type=Path, default=HERE / "prior-training-audio.json")
    args = parser.parse_args()
    report = field(args.catalog, args.marks)
    args.out.write_bytes((json.dumps(report, indent=2) + "\n").encode())
    print(report["stress"])


if __name__ == "__main__":
    main()
