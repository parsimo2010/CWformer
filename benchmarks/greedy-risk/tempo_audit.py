"""Measure duration, carrier pitch and receiver-noise spectra after training-time WSOLA."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert, welch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neural_decoder.field_data import catalog, read_clip, resample
from neural_decoder.hybrid_audio import change_tempo, keying_tempo
from neural_decoder.rf_pairs import sha256


def spectrum(x):
    return welch(x, fs=8000, nperseg=min(len(x), 2048), nfft=8192)


def peak(x, hz):
    f, p = spectrum(x)
    band = np.flatnonzero(abs(f - hz) <= 40)
    j = band[p[band].argmax()]
    before, center, after = np.log(np.maximum(p[j - 1 : j + 2], 1e-24))
    curvature = before - 2 * center + after
    offset = (
        np.clip((before - after) / (2 * curvature), -0.5, 0.5) if curvature < 0 else 0
    )
    return float(f[j] + offset * (f[1] - f[0]))


def noise_bands(x):
    f, p = spectrum(x)
    return np.array(
        [
            p[(f >= lo) & (f < hi)].sum()
            for lo, hi in (
                (160, 315),
                (315, 630),
                (630, 1250),
                (1250, 2500),
                (2500, 3800),
            )
        ]
    )


def clean_keying(wpm, hz):
    unit = 1.2 / wpm
    parts = [np.zeros(1600, dtype=np.float32)]
    for code in (".--.", ".-", ".-.", "..", "..."):
        for i, element in enumerate(code):
            t = np.arange(round(8000 * unit * (3 if element == "-" else 1))) / 8000
            ramp = np.clip(np.minimum(t, t[-1] - t) / 0.003, 0, 1)
            parts.append((ramp * np.sin(2 * np.pi * hz * t)).astype(np.float32))
            parts.append(
                np.zeros(
                    round(8000 * unit * (3 if i == len(code) - 1 else 1)), np.float32
                )
            )
    parts.append(np.zeros(1600, np.float32))
    return np.concatenate(parts)


def key_ends(x):
    down = gaussian_filter1d(abs(hilbert(x)), 6) > 0.5
    return np.flatnonzero(down[:-1] & ~down[1:]) + 1


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--preserve-keying", action="store_true")
    args = p.parse_args()
    transform = keying_tempo if args.preserve_keying else change_tempo
    cat = Path("data/morsedecode-cw/corpus.json")
    clips, meta = catalog(cat)
    annotations = json.loads(Path("runs/v3-marks.json").read_bytes())
    if annotations["catalog"] != meta["sha256"]:
        raise ValueError("Training mark provenance differs")
    groups = defaultdict(list)
    for c in clips:
        if (
            c.split == "train"
            and c.id in annotations["rows"]
            and c.snr is not None
            and c.snr >= 8
            and c.frames / c.rate >= 2
        ):
            groups[c.capture].append(c)
    rates = (0.45, 0.76, 1.32, 1.9)
    rows, quiet = [], []
    for source, material in sorted(groups.items()):
        for c in sorted(material, key=lambda c: c.sha)[:3]:
            x = resample(read_clip(cat.parent, c), c.rate, 8000)
            hz = annotations["rows"][c.id]["pitch"]
            base = peak(x, hz)
            for rate in rates:
                y = transform(x, rate, 8000)
                rows.append(
                    dict(
                        source=source,
                        clip=c.id,
                        pcm_sha256=c.sha,
                        speed=rate,
                        frequency_before=base,
                        frequency_after=peak(y, hz),
                        duration_error_samples=len(y) - round(len(x) / rate),
                    )
                )
    for path in sorted(Path("recordings").glob("noise_*.wav")):
        with sf.SoundFile(path) as f:
            start = max(0, (len(f) - 10 * f.samplerate) // 2)
            f.seek(start)
            x = resample(
                f.read(10 * f.samplerate, dtype="float32", always_2d=True)[:, 0],
                f.samplerate,
                8000,
            )
        original = noise_bands(x)
        for rate in rates:
            y = transform(x, rate, 8000)
            levels = 10 * np.log10(noise_bands(y) / original)
            quiet.append(
                dict(
                    file=path.name,
                    sha256=sha256(path),
                    start_frame=start,
                    speed=rate,
                    band_change_db=levels.tolist(),
                    rms_change_db=float(10 * np.log10(np.mean(y * y) / np.mean(x * x))),
                )
            )
    keying = []
    for wpm in (9, 15, 25, 35, 45, 52):
        for hz in (350, 700, 1350):
            x = clean_keying(wpm, hz)
            ends = key_ends(x)
            for rate in rates:
                if not 8 <= wpm * rate <= 55:
                    continue
                observed = key_ends(transform(x, rate, 8000))
                keying.append(
                    dict(
                        wpm=wpm,
                        pitch_hz=hz,
                        speed=rate,
                        before=len(ends),
                        after=len(observed),
                        end_displacement_ms=(abs(observed - ends / rate) / 8).tolist()
                        if len(ends) == len(observed)
                        else [],
                    )
                )
    change = [abs(r["frequency_after"] - r["frequency_before"]) for r in rows]
    summary = dict(
        captures=len(groups),
        clean_trials=len(keying),
        clean_trials_with_changed_mark_count=sum(
            r["before"] != r["after"] for r in keying
        ),
        clean_absolute_end_displacement_ms_p50_p95_max=np.percentile(
            [d for r in keying for d in r["end_displacement_ms"]], [50, 95, 100]
        ).tolist(),
        clips=len(rows) // len(rates),
        transformations=len(rows),
        max_duration_error_samples=max(abs(r["duration_error_samples"]) for r in rows),
        carrier_difference_hz_p50_p95_max=np.percentile(change, [50, 95, 100]).tolist(),
        absolute_noise_band_change_db_p50_p95_max=np.percentile(
            [abs(v) for n in quiet for v in n["band_change_db"]], [50, 95, 100]
        ).tolist(),
        noise_rms_change_db_range=[
            f(r["rms_change_db"] for r in quiet) for f in (min, max)
        ],
    )
    args.out.write_bytes(
        (
            json.dumps(
                dict(summary=summary, carriers=rows, noise=quiet, clean_keying=keying),
                indent=2,
            )
            + "\n"
        ).encode()
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
