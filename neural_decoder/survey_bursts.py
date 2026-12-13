"""Short keyed passages with independently varying sending speed and spacing."""

import math

import numpy as np

from neural_decoder.field5_audio import SR, background, band, clean, schedule
from neural_decoder.survey_synthetic import varied_carrier


def cadence(rng, keys, n, wpm, hand):
    """Retime complete keys, respecting letter and word boundaries on a local dit clock."""
    at = int(rng.integers(round(0.035 * SR), round(0.30 * SR)))
    reserve = int(rng.integers(round(0.115 * SR), round(0.345 * SR)))
    unit = SR * 1.2 / wpm
    result = []
    speed = 1.0
    step = rng.integers(1, max(2, len(keys))) if rng.random() < 0.41 else -1
    pace = float(rng.uniform(0.73, 1.37)) if step > 0 else 1.0
    changes = pauses = 0
    prev = None
    for index, key in enumerate(keys):
        src = key["marks"]
        if index == step:
            speed = pace
        speed = float(
            np.clip(speed * np.exp(rng.normal(0, 0.046 if hand else 0.013)), 0.70, 1.42)
        )
        # Keep high-speed dots long enough for a nonzero interior after edge shaping.
        speed = max(speed, wpm / 89)
        if prev is not None:
            gap = (src[0][0] - prev) / unit
            word = key["word_before"]
            stretch = math.exp(rng.normal(0, 0.235 if word else (0.095 if hand else 0.030)))
            pause = word and rng.random() < 0.215
            if pause:
                stretch *= rng.uniform(1.4, 2.95)
            gap = (
                np.clip(gap * stretch, 4.86, 25.0) if word else np.clip(gap * stretch, 1.95, 4.75)
            )
            at += round(unit * speed * gap)
        else:
            pause = False
        marks = []
        for j, (a, b, symbol) in enumerate(src):
            if j:
                at += max(1, round((a - src[j - 1][1]) * speed))
            end = at + max(1, round((b - a) * speed))
            marks.append((at, end, symbol))
            at = end
        if at > n - reserve:
            break
        changes += int(index == step)
        pauses += int(pause)
        result.append(dict(key, marks=marks))
        prev = src[-1][1]
    return result, changes, pauses


def burst_sender(seed, noise_bank=(), *, timings):
    rng = np.random.default_rng(seed)
    observed, style = timings.example(rng)
    p = rng.random()
    if p < 0.10:
        wpm = float(rng.uniform(4.3, 11))
    elif p < 0.25:
        wpm = float(rng.uniform(42, 83))
    else:
        wpm = float(np.clip(observed * np.exp(rng.normal(0, 0.118)), 5.0, 71.0))
    hand = bool(rng.random() < 0.42)
    fading = bool(rng.random() < 0.46)
    selective = bool(rng.random() < (0.51 if fading else 0.17))
    # Interpolate the training duration quantiles within the fixed padding budget.
    seconds = np.interp(
        rng.random(),
        [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1],
        [0.67, 0.82, 1.50, 2.39, 3.98, 6.60, 6.69],
    )
    n = round(SR * max(seconds, min(6.69, 0.44 + 9.5 / wpm)))
    for tries in range(64):
        keys = schedule(rng, round(11 * SR), wpm, style, hand)
        keys, changes, pauses = cadence(rng, keys, n, wpm, hand)
        if keys:
            break
        if tries % 5 == 4:
            n = min(n + round(0.35 * SR), round(6.69 * SR))
    else:
        raise ValueError("Could not fit a complete symbol")
    text = "".join((" " if k["word_before"] else "") + k["symbol"] for k in keys)
    pitch = float(rng.uniform(455, 943) if rng.random() < 0.43 else 700 + rng.normal(0, 13))
    y, power = varied_carrier(keys, rng, n, pitch, fading=fading, selective=selective)
    width = float(np.clip(rng.normal(391, 142), 140, 815))
    noise, source, pulses = background(rng, n, pitch, noise_bank, width)
    weak = bool(rng.random() < 0.32)
    snr = float(
        rng.uniform(-6.8 if wpm < 31 else -3.2, 5)
        if weak
        else np.clip(rng.normal(12.2, 7), 1.0, 33.0)
    )
    y += noise * math.sqrt(
        power * 10 ** (-snr / 10) / max(np.mean(band(noise, pitch, 250) ** 2), 1e-14)
    )
    qrm = None
    # A rival may already be keying at the start. Keep the target identifiable
    # by level in that case. Allow stronger arrivals after a full target key.
    if rng.random() < 0.42:
        offset = float(rng.uniform(46, 202) * rng.choice([-1, 1]))
        rival_speed = float(rng.uniform(9, 57))
        rival_keys = schedule(rng, n + round(2 * SR), rival_speed, {}, rng.random() < 0.24)
        if rival_keys:
            other, ref = clean(rival_keys, rng, n + round(2 * SR), pitch + offset)
            late = rng.random() < 0.63 and len(keys) > 1
            start = keys[0]["marks"][-1][1] if late else 0
            trim = int(rng.integers(0, round(1.7 * SR)))
            rel = float(
                rng.uniform(-2, 5) if late and rng.random() < 0.31 else rng.uniform(4.7, 15)
            )
            y[start:] += (
                other[trim : trim + n - start]
                * math.sqrt(power / max(ref, 1e-10))
                * 10 ** (-rel / 20)
            )
            qrm = dict(relative_hz=offset, down_db=rel, wpm=rival_speed, start=start)
    peak = float(
        rng.uniform(-39, -10)
        if rng.random() < 0.17
        else np.clip(rng.normal(-3.2, 2.5), -14, -0.51)
    )
    y *= 10 ** (peak / 20) / max(np.max(abs(y)), 1e-8)
    if not np.isfinite(y).all():
        raise ValueError("Invalid burst waveform")
    return (
        y.astype("f"),
        text,
        dict(
            mode="burst",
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
            pace_changes=changes,
            hesitations=pauses,
        ),
    )
