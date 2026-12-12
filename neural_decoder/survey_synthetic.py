"""Training-only sender profiles and harder variants of observed HF reception."""

import math

import numpy as np
from scipy import signal

from neural_decoder.field5_audio import SR, background, band, clean, curve, schedule
from neural_decoder.survey_rhythm import faster_or_slower


def varied_carrier(keys, rng, n, pitch, *, fading, selective):
    """Add a delayed path with its own Doppler to an already shaped, drifting carrier."""
    y, power = clean(keys, rng, n, pitch, fading)
    if selective:
        # Short flight time differences leave the individual mark edges identifiable.
        lag = int(rng.integers(2, 28))
        rate = rng.uniform(-2.9, 2.9)
        angle = rng.uniform(-np.pi, np.pi) + 2 * np.pi * rate * np.arange(n) / SR
        reflected = (signal.hilbert(y) * np.exp(1j * angle)).real
        y[lag:] += reflected[:-lag] * rng.uniform(0.28, 0.87)
    if fading:
        y *= 10.0 ** (
            np.clip(curve(rng, n, rng.uniform(0.11, 0.60), rng.uniform(1.6, 4.3)), -10, 6) / 20
        )
    # Calibrate directly on clean mark interiors before any interference.
    rms = []
    for k in keys:
        for a, b, _ in k["marks"]:
            trim = (b - a) // 4
            rms.append(np.mean(y[a + trim : b - trim] ** 2))
    return y, max(float(np.median(rms)), 1e-9)


def recorded_sender(seed, duration=6.69, noise_bank=(), *, timings):
    rng = np.random.default_rng(seed)
    n = round(duration * SR)
    if n < 4 * SR:
        raise ValueError("Duration too short to contain a slow sender")
    observed, style = timings.example(rng)
    wpm = faster_or_slower(rng, observed)
    mode = str(
        rng.choice(
            ["ordinary", "hand", "weak", "fading", "nearby", "combined"],
            p=[0.21, 0.15, 0.23, 0.12, 0.14, 0.15],
        )
    )
    hand = mode == "hand" or rng.random() < (0.62 if mode == "combined" else 0.17)
    fading = mode == "fading" or rng.random() < (0.49 if mode == "combined" else 0.26)
    selective = rng.random() < (0.55 if fading else 0.15)
    for _ in range(64):
        keys = schedule(rng, n, wpm, style, hand)
        if keys:
            break
    else:
        raise ValueError("No complete Morse symbol fits")
    text = "".join((" " if k["word_before"] else "") + k["symbol"] for k in keys)
    pitch = rng.uniform(455, 934) if rng.random() < 0.78 else rng.uniform(665, 735)
    y, power = varied_carrier(keys, rng, n, pitch, fading=fading, selective=selective)
    r = rng.random()
    width = (
        rng.uniform(355, 555)
        if r < 0.58
        else (rng.uniform(164, 295) if r < 0.83 else rng.uniform(545, 920))
    )
    noise, source, pulses = background(rng, n, pitch, noise_bank, width)
    # Occupied bandwidth is measured after demodulation. Use the same
    # 250 Hz reference for both narrow and broad receivers.
    noise_power = np.mean(band(noise, pitch, 250) ** 2)
    if mode == "weak":
        snr = rng.uniform(-7.8 if wpm < 31 else -3.7, 5.5)
    elif mode == "combined":
        snr = rng.uniform(-1.8, 8.8)
    else:
        snr = float(np.clip(rng.normal(12.4, 6.5), 1.3, 31))
    y += noise * math.sqrt(power * 10 ** (-snr / 10) / max(noise_power, 1e-14))
    qrm = None
    if mode == "nearby" or (mode == "combined" and rng.random() < 0.70):
        offset = float(rng.uniform(38, 211) * rng.choice([-1, 1]))
        rival_speed = rng.uniform(9, 54)
        other = schedule(rng, n, rival_speed, {}, rng.random() < 0.18)
        if other:
            rival, ref = clean(other, rng, n, pitch + offset)
            # Give the desired station the first marks. A later intruder can
            # occasionally exceed it, as in overlapping off-air recordings.
            start = int(
                rng.integers(
                    max(1, keys[0]["marks"][-1][1]),
                    max(keys[0]["marks"][-1][1] + 1, round(0.44 * n)),
                )
            )
            delta = float(
                rng.uniform(-3.0, 4.0) if rng.random() < 0.22 else rng.uniform(4.0, 15.0)
            )
            y[start:] += rival[:-start] * math.sqrt(power / ref) * 10 ** (-delta / 20)
            qrm = dict(relative_hz=offset, down_db=delta, wpm=rival_speed, start=start)
    peak = float(
        np.clip(rng.normal(-3.6, 2.65), -14.5, -0.51)
        if rng.random() < 0.8
        else rng.uniform(-42, -10)
    )
    y *= 10 ** (peak / 20) / max(np.max(abs(y)), 1e-7)
    return (
        y.astype("f"),
        text,
        dict(
            mode=mode,
            keys=keys,
            wpm=wpm,
            original_wpm=observed,
            hand=hand,
            donor=True,
            fading=fading,
            selective=selective,
            pitch=pitch,
            snr_db=snr,
            peak_dbfs=peak,
            width_hz=width,
            qrm=qrm,
            noise_index=source,
            impulse_count=pulses,
        ),
    )
