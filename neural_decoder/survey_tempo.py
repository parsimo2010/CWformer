"""Nonuniform sender tempo on supervised, training-only receiver channels."""

import numpy as np
from scipy import fft, signal

RATE = 8000


def timing_map(length, rng, strong):
    """Map source to output sample coordinates. Keep both ends and sample count fixed.

    Relative speeds vary across key runs. A second term varies slowly and
    changes correlated mark and gap durations. A monotone linear map with
    positive slopes preserves all observed events, including intracharacter gaps.
    """
    if length < 64:
        raise ValueError("Insufficient audio")
    count = max(3, round(length / (RATE * rng.uniform(0.13, 0.56))))
    source = np.linspace(0.0, length - 1, count + 1)
    slopes = rng.normal(size=count)
    slips = rng.normal(size=count)
    for i in range(1, count):
        slopes[i] = 0.76 * slopes[i - 1] + 0.65 * slopes[i]
    noise = slopes + 0.67 * slips
    noise -= noise.mean()
    amplitude = rng.uniform(0.28, 0.43) if strong else rng.uniform(0.09, 0.27)
    rates = 1 + amplitude * noise / max(1.0, np.max(np.abs(noise)))
    destination = np.concatenate(([0.0], np.cumsum(np.diff(source) * rates)))
    destination[-1] = float(length - 1)
    return source, destination


def stretch_envelope(audio, marks, hz, source, destination):
    """Interpolate the complex baseband, then restore the measured pitch.

    Preserve the local oscillator phase of a steady carrier. Moving all
    spectral components as if rewinding a recording would move pitch with speed.
    """
    n = len(audio)
    if (
        not 300 < hz < 1250
        or len(source) != len(destination)
        or min(len(source), len(destination)) < 2
        or any(
            t[0] != 0 or t[-1] != n - 1 or not np.all(np.diff(t) > 0)
            for t in (source, destination)
        )
    ):
        raise ValueError("Invalid carrier or sample mapping")
    if (
        marks.ndim != 2
        or marks.shape[1] != 2
        or not len(marks)
        or marks.min() < 0
        or marks.max() > n / RATE + 1e-4
        or not np.all(np.diff(marks.ravel()) >= 0)
    ):
        raise ValueError("Malformed keying guide")
    if np.array_equal(source, destination):
        return audio.copy(), marks.copy()
    grid = np.arange(n)
    z = signal.hilbert(np.pad(audio, 160), N=fft.next_fast_len(n + 320))[160 : 160 + n]
    angle = hz * (2 * np.pi / RATE)
    phasor = np.exp(1j * angle * grid).astype("F")
    baseband = z * phasor.conj()
    pos = np.interp(grid, destination, source)
    y = (np.interp(pos, grid, baseband) * phasor).real.astype("f")
    moved = np.interp(marks * RATE, source, destination) / RATE
    return (y / max(1.0, float(np.max(np.abs(y))) / 0.995)).astype("f"), moved


def vary(audio, c, guide, rng, usage, chance):
    if c.split != "train" or c.rate != RATE or c.frames != len(audio):
        raise ValueError("Unexpected tempo donor")
    if len(audio) < round(0.7 * RATE) or c.wpm is None or c.wpm > 56 or rng.random() >= chance:
        return audio, guide
    marks, hz = guide
    strong = rng.random() < 0.32 and c.wpm <= 37
    mapping = timing_map(len(audio), rng, strong)
    y, moved = stretch_envelope(audio, marks, hz, *mapping)
    usage["tempo_modified"] += 1
    usage["tempo_strong"] += int(strong)
    usage["tempo_weak"] += int(c.snr is not None and c.snr <= 5.0)
    usage["tempo_slow"] += int(c.wpm <= 10)
    usage["tempo_fast"] += int(c.wpm > 40)
    return y, (moved, hz)
