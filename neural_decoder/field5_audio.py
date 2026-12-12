"""Measured sender rhythms and deliberately difficult HF reception for field training."""

import math
from collections import defaultdict

import numpy as np
from scipy import signal

from neural_decoder.sender_timing import CODES
from qso_corpus import QSOCorpusGenerator

SR = 8000
LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
PUNCT = tuple("?,/.=") + ("SK", "KN", "AR", "BT", "AS")
RARE = tuple(k for k in CODES if k not in LETTERS + PUNCT and k not in ("&", "+", "("))
MODES = ("reference", "weak", "hand", "fade", "traffic", "combined")


def literal(token):
    return "<" + token + ">" if len(token) > 1 else token


def message(rng):
    """Mix random groups with conversational text. Keep AR and A R distinguishable."""
    if rng.random() < 0.60:
        qso = QSOCorpusGenerator(seed=int(rng.integers(2**31)))
        words = (qso.generate(58, 128) + " " + qso.generate(30, 80)).split()
        for word in words:
            if word in CODES and len(word) > 1:
                yield word, True
            else:
                for i, token in enumerate(c for c in word if c in CODES):
                    yield token, i == 0
    while True:
        length = rng.integers(1, 9)
        for i in range(length):
            p = rng.random()
            pool = LETTERS if p < 0.948 else PUNCT if p < 0.993 else RARE
            yield str(pool[rng.integers(len(pool))]), i == 0


def schedule(rng, n, wpm, style, hand):
    """Return complete symbols in an exact integer sample clock. No forced final symbol."""
    base = SR * 1.2 / wpm
    offset = {k: int(rng.integers(len(v))) for k, v in style.items() if v}
    at = defaultdict(int)
    dot_bias = rng.uniform(-0.14, 0.12) if hand else 0
    dash_bias = rng.uniform(-0.21, 0.20) if hand else 0
    jitter = rng.uniform(0.115, 0.29) if hand else rng.uniform(0.002, 0.034)
    bug = hand and rng.random() < 0.38
    stretch = rng.uniform(1.20, 1.85) if rng.random() < (0.19 if hand else 0.06) else 1
    element_speed = 0.0
    gap_factor = rng.uniform(0.84, 1.17) if hand else 1
    nominal = {".": 1.0, "-": 3.0, "element": 1.0, "letter": 3.0, "word": 7.0}

    def duration(kind):
        how_long = nominal[kind]
        if kind in offset:
            seq = style[kind]
            how_long = seq[(offset[kind] + at[kind]) % len(seq)]
            at[kind] += 1
        # Retain observed weighting, including connected dashes and long gaps, while
        # excluding donor alignment errors and maintaining an identifiable target.
        if kind == ".":
            lo, hi, scale = 0.52, 1.55, 1 + dot_bias
        elif kind == "-":
            lo, hi, scale = 1.91, 4.95, 1 + dash_bias
        elif kind == "element":
            lo, hi, scale = 0.46, 1.74, 1 - dot_bias
        elif kind == "letter":
            lo, hi, scale = 1.94, 4.85, stretch * gap_factor
        else:
            lo, hi, scale = 4.91, 16, stretch * gap_factor
        sigma = 0.022 if bug and kind in (".", "element") else jitter
        units = max(lo, min(hi, how_long * scale * math.exp(rng.normal(0, sigma))))
        return max(1, round(base * (1 + element_speed) * units))

    keys = []
    time = round(SR * rng.uniform(0.175, 0.42))
    reserve = round(SR * rng.uniform(0.32, 0.5))
    for symbol, space in message(rng):
        swing = rng.normal(0, 0.076 if hand else 0.008)
        element_speed = max(-0.23, min(0.31, 0.84 * element_speed + swing))
        if keys:
            time += duration("word" if space else "letter")
        marks = []
        for i, mark in enumerate(CODES[symbol]):
            if i:
                time += duration("element")
            end = time + duration(mark)
            marks.append((time, end, mark))
            time = end
        if time > n - reserve:
            break
        keys.append(dict(symbol=literal(symbol), word_before=bool(space and keys), marks=marks))
    return keys


def envelope(keys, n, rise):
    gate = np.zeros(n, "f")
    for key in keys:
        for a, b, _ in key["marks"]:
            gate[a:b] = 1
    # A finite cosine edge, aligned to the 50% crossings at the recorded endpoints.
    window = np.hanning(2 * rise + 1).astype("f")
    return np.convolve(gate, window / window.sum(), "same")


def curve(rng, n, seconds, scale):
    # Correlated fading or oscillator motion. Keep a fixed variance for short samples.
    step = max(2, round(seconds * SR))
    k = np.arange(-step, n + step, step)
    return np.interp(np.arange(n), k, rng.normal(0, scale, len(k)))


def clean(keys, rng, n, pitch, fading=False):
    gate = envelope(keys, n, round(SR * rng.uniform(0.0018, 0.0068)))
    slow = curve(
        rng,
        n,
        rng.uniform(0.18, 0.96),
        rng.uniform(3.5, 7.2) if fading else rng.uniform(0.4, 2.7),
    )
    rapid = curve(rng, n, rng.uniform(0.041, 0.107), rng.uniform(0.12, 1.05))
    gain = 10 ** (np.clip(slow + rapid, -19, 9) / 20)
    motion = curve(rng, n, rng.uniform(0.12, 0.8), 2.8 if fading else rng.uniform(0.04, 0.78))
    if fading and rng.random() < 0.55:
        motion += np.linspace(-1, 1, n) * rng.uniform(-9, 9)
    angle = rng.uniform(0, 2 * np.pi) + np.cumsum((pitch + motion) * (2 * np.pi / SR))
    audio = gate * gain * np.cos(angle)
    return audio, float(np.mean(audio[gate > 0.85] ** 2))


def band(audio, pitch, width):
    low = max(60, pitch - width * 0.5)
    high = min(3500, pitch + width * 0.5)
    sos = signal.butter(3, [low, high], btype="bandpass", fs=SR, output="sos")
    return signal.sosfilt(sos, audio)


def background(rng, n, pitch, noise_bank, width):
    raw = rng.normal(size=n)
    source = -1
    if len(noise_bank) and rng.random() < 0.64:
        source = int(rng.integers(len(noise_bank)))
        x = noise_bank[source]
        if len(x) < n:
            raise ValueError("Training receiver noise too short")
        first = rng.integers(len(x) - n + 1)
        excerpt = x[first : first + n]
        raw *= rng.uniform(0.16, 0.70)
        raw += excerpt / max(1e-7, excerpt.std())
    pulses = int(rng.poisson(1.9)) if rng.random() < 0.3 else 0
    if pulses:
        index = rng.integers(n, size=pulses)
        raw[index] += rng.normal(size=pulses) * rng.uniform(8, 45)
    noise = band(raw, pitch, width)
    noise *= 10 ** (curve(rng, n, rng.uniform(0.23, 0.97), rng.uniform(0, 2.5)) / 20)
    return noise, source, pulses


def keyed_waveform(seed, duration=6.69, noise_bank=(), *, timings=None, mode=None, wpm=None):
    """Render exact mark truth and calibrate target-to-noise power before adding QRM."""
    rng = np.random.default_rng(seed)
    n = round(duration * SR)
    if n < 4 * SR:
        raise ValueError("Allow at least four seconds for a slow sender")
    mode = mode or str(rng.choice(MODES, p=[0.18, 0.22, 0.20, 0.12, 0.16, 0.12]))
    if mode not in MODES:
        raise ValueError("Unknown reception condition")
    if wpm is None:
        u = rng.random()
        if u < 0.18:
            wpm = rng.uniform(5.0, 13.0)
        elif u < 0.37:
            wpm = rng.uniform(41, 65)
        else:
            wpm = rng.uniform(13, 41)
    if not 4 <= wpm <= 80:
        raise ValueError("Speed out of range")
    hand = mode in ("hand", "combined") or rng.random() < 0.19
    fading = mode == "fade" or rng.random() < 0.17
    style = timings.draw(rng) if timings is not None and rng.random() < 0.85 else {}
    for _ in range(40):
        keys = schedule(rng, n, wpm, style, hand)
        if keys:
            break
    else:
        raise ValueError("No complete symbols fit")
    text = "".join((" " if k["word_before"] else "") + k["symbol"] for k in keys)
    pitch = rng.uniform(432, 956) if rng.random() < 0.82 else rng.uniform(650, 750)
    audio, key_power = clean(keys, rng, n, pitch, fading)
    width = rng.uniform(185, 460) if rng.random() < 0.70 else rng.uniform(460, 1050)
    noise, source, pulses = background(rng, n, pitch, noise_bank, width)
    measured = float(np.mean(band(noise, pitch, 250) ** 2))
    if mode == "weak":
        snr = rng.uniform(-6 if wpm < 39 else -3, 5.5)
    elif mode == "combined":
        snr = rng.uniform(-2, 9)
    elif mode == "reference":
        snr = rng.uniform(13, 33)
    else:
        snr = rng.uniform(5, 23)
    audio += noise * np.sqrt(key_power * 10 ** (-snr / 10) / max(measured, 1e-14))
    qrm = None
    if mode == "traffic" or (mode == "combined" and rng.random() < 0.55):
        shift = rng.uniform(40, 192) * rng.choice([-1, 1])
        other_wpm = rng.uniform(9, 54)
        other = schedule(rng, n, other_wpm, {}, rng.random() < 0.28)
        if other:
            rival, power = clean(other, rng, n, pitch + shift)
            start = min(round(rng.uniform(0.22, 1.70) * SR), n - 1)
            delta = rng.uniform(2.5, 15)
            audio[start:] += rival[:-start] * math.sqrt(key_power / power) * 10 ** (-delta / 20)
            qrm = dict(relative_hz=float(shift), down_db=delta, wpm=other_wpm, start=start)
    peak = rng.uniform(-6.5, -0.7) if rng.random() < 0.70 else rng.uniform(-39, -7)
    gain = 10 ** (peak / 20) / max(np.max(abs(audio)), 1e-7)
    info = dict(
        mode=mode,
        keys=keys,
        wpm=wpm,
        hand=hand,
        donor=bool(style),
        fading=fading,
        pitch=pitch,
        snr_db=snr,
        peak_dbfs=peak,
        width_hz=width,
        qrm=qrm,
        noise_index=source,
        impulse_count=pulses,
    )
    return (audio * gain).astype("f"), text, info


def rescale_features(x, db):
    """Change gain on the actual pre-log power scale, retaining the exact floor on quiet."""
    power = np.expm1(x.astype("f") - np.float32(np.log(1e-6)))
    return np.log1p(np.maximum(power, 0) * np.float32(10 ** (db / 10))) + np.float32(np.log(1e-6))
