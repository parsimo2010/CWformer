"""Survey both finished local captures before looking at output from any network."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft, ndimage, signal

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--captures", type=Path, default=Path.home() / "Documents/HDSDR")
parser.add_argument("--out", type=Path, required=True)
args = parser.parse_args()
root = args.out
(root / "blind").mkdir(parents=True, exist_ok=True)
mapping = []
files = {
    "HDSDR_20261205_231012Z_14056kHz_RF_pcm16_001.raw": "6e8cce450d693b1cfa1e878abdc8e62111656f0d066a9a942e5211dc7469cb9b",
    "HDSDR_20261205_231402Z_14056kHz_RF.wav": "be3e96d04df3781729a092702955ca8fa8b32f3277b5fd1d8dd68e02b3a7a16c",
}
for name, expected in files.items():
    path = args.captures / name
    source = hashlib.sha256(path.read_bytes()).hexdigest()
    if source != expected:
        raise ValueError(f"Original changed: {path}")
    raw, fs = (
        (np.fromfile(path, dtype="<i2").astype("f").reshape(-1, 2) / 32768, 48000)
        if path.suffix == ".raw"
        else sf.read(path, dtype="float32")
    )
    z = raw[:, 0] + 1j * raw[:, 1]
    frames = np.lib.stride_tricks.sliding_window_view(z, 8192)[::4096]
    db = 10 * np.log10(
        1e-18 + np.abs(fft.fftshift(fft.fft(frames * np.hanning(8192).astype("f")), axes=-1)) ** 2
    )
    f = fft.fftshift(fft.fftfreq(8192, 1 / fs))
    peak = np.percentile(db, 93, axis=0)
    relative = peak - ndimage.median_filter(peak, size=111)
    ix, _ = signal.find_peaks(relative, height=5, prominence=3, distance=11)
    possible = []
    for i in ix:
        hz = f[i]
        if abs(hz) < 100 or abs(hz) > 23200:
            continue
        mixed = z * np.exp(-2j * np.pi * hz * np.arange(len(z)) / fs).astype("F")
        base = signal.resample_poly(mixed, 1, 96)
        env = abs(signal.sosfiltfilt(signal.butter(3, 27, fs=500, output="sos"), base))
        row = []
        for j in range(0, len(env) - 1000, 1000):
            frame = env[j : j + 1000]
            lo, hi = np.percentile(frame, [16, 82])
            if hi < lo * 2.5:
                continue
            mask = frame > (lo + 0.35 * (hi - lo))
            edge = np.flatnonzero(np.r_[True, np.diff(mask), True])
            widths = np.diff(edge)[1:-1] / 500
            if len(widths) < 4:
                continue
            on = widths[mask[edge[1:-2]]]
            if len(on) < 2:
                continue
            u = np.geomspace(0.021, 0.16, 65)
            ratios = on[:, None] / u
            misfit = np.abs(np.log2(np.maximum(1e-4, ratios)[:, :, None] / np.array([1, 3]))).min(-1)
            fit = np.exp(-((misfit / 0.36) ** 2)).mean(0).max()
            row.append(len(on) * fit**3 * min(2, np.log10(hi / lo)))
        possible.append((sum(row), int(round(hz)), round(float(relative[i]), 2)))
    ranked = sorted(possible, reverse=True)
    for score, hz, db in ranked[:12]:
        id = hashlib.sha256((source + str(hz)).encode()).hexdigest()[:12]
        mixed = z * np.exp(-2j * np.pi * hz * np.arange(len(z)) / fs).astype("F")
        at8 = signal.resample_poly(mixed, 1, 6)
        filtered = signal.sosfilt(signal.butter(4, 225, fs=8000, output="sos"), at8)
        audio = (filtered * np.exp(2j * np.pi * 700 * np.arange(len(at8)) / 8000)).real
        sf.write(root / "blind" / (id + ".wav"), np.clip(10 * audio, -1, 1), 8000, subtype="PCM_16")
        mapping.append(
            {
                "blind_id": id,
                "source": source,
                "filename": path.name,
                "rate": fs,
                "frequency_offset_hz": hz,
                "rank_score": round(score, 2),
                "db": db,
            }
        )
    print(path.name, ranked[:12], flush=True)
(root / "survey.json").write_text(json.dumps(mapping, indent=2))
