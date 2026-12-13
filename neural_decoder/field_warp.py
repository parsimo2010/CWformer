"""Train on noisy whole-channel speed changes without altering the token or frame grid."""

import numpy as np
from scipy.signal import butter, sosfilt

from neural_decoder.field_reception import RATE, Reception
from neural_decoder.hybrid_audio import change_tempo


def schedule(length, rng, slow=False):
    """Return (input,output) boundaries, reserving exactly the observed sample count."""
    if length < 3840:
        raise ValueError("Need at least 480 ms of training reception")
    seconds = rng.uniform(0.26, 0.92) if not slow else rng.uniform(0.5, 1.5)
    n = min(length // 1600, max(2, round(length / RATE / seconds)))
    src = np.rint(np.linspace(0, length, n + 1)).astype("int64")
    widths = np.diff(src)
    raw = rng.uniform(-1.0, 1.0, n)
    raw -= np.average(raw, weights=widths)
    raw /= max(np.max(np.abs(raw)), 1e-8)
    excursion = rng.uniform(0.13, 0.37) if not slow else rng.uniform(0.10, 0.24)
    out = np.rint(np.cumsum(widths * (1 + excursion * raw))).astype("int64")
    if out[-1] != length:
        raise ValueError("Unbalanced clock change")
    return src, np.concatenate(([0], out))


def remap(audio, src, dest):
    if (
        src[0]
        or dest[0]
        or src[-1] != len(audio)
        or dest[-1] != len(audio)
        or len(src) != len(dest)
        or min(np.diff(src)) < 1500
        or min(np.diff(dest)) < 960
    ):
        raise ValueError("Unsafe timing map")
    y = np.empty(len(audio), dtype=np.float32)
    for a, b, c, d in zip(src[:-1], src[1:], dest[:-1], dest[1:], strict=True):
        y[c:d] = change_tempo(audio[a:b], (b - a) / (d - c), RATE)
    return y


def mask(audio, hz, ratio, bandwidth, rng):
    """Measure SNR relative to the unaltered full channel, including all key-up intervals."""
    if not 80 <= bandwidth <= 440 or not 360 <= hz <= 1200 or not -5 <= ratio <= 20:
        raise ValueError("Invalid noise distribution")
    cutoff = [hz - 0.5 * bandwidth, hz + 0.5 * bandwidth]
    sos = butter(3, cutoff, fs=RATE, btype="bandpass", output="sos")
    noise = sosfilt(sos, rng.normal(size=len(audio) + 480))[480:]
    scale = np.sqrt(np.mean(audio.astype("d") ** 2) / np.mean(noise**2)) * 10 ** (-ratio / 20)
    return (audio + noise * scale).astype("f")


class Warped(Reception):
    def render(self, c, rng, usage):
        _, hz = self.guide[c.id]
        audio = self.samples(c)
        faint = c.snr is None or c.snr <= 5
        db = float(rng.uniform(5, 15) if faint else rng.uniform(-3, 10))
        center = hz + rng.uniform(-35, 35)
        bandwidth = rng.uniform(140, 390)
        warp = (c.wpm or 0) <= 55 and rng.random() < 0.74
        before = rng.random() < 0.58
        if before:
            audio = mask(audio, np.clip(center, 365, 1200), db, bandwidth, rng)
        if warp:
            plan = schedule(len(audio), rng, (c.wpm or 0) <= 14)
            audio = remap(audio, *plan)
            usage["warp_blocks"] += len(plan[0]) - 1
            usage["warp_tempo"] += 1
        if not before:
            audio = mask(audio, np.clip(center, 365, 1200), db, bandwidth, rng)
        usage["warp_examples"] += 1
        usage["warp_below_0"] += int(db < 0)
        usage["warp_noise_first"] += int(before)
        if not np.all(np.isfinite(audio)) or len(audio) != c.frames:
            raise ValueError("Warped training PCM is invalid")
        return audio
