"""Calibrated weak-CW synthesis with independently keyed adjacent interference."""

import numpy as np
from scipy.signal import butter, sosfilt

from morse_generator import _render_clean_signal, text_to_elements
from neural_decoder.alphabet import EXTENDED_CODES
from qso_corpus import QSOCorpusGenerator

RATE = 8000


def waveform(seed, duration, noise_bank=(), *, regime=None, extended=False, alignment=False, timings=None):
    """Return audio, literal generator text, and component levels before peak scaling.

    SNR uses average transmitter key-down power over the independently filtered
    noise power in a nominal 250 Hz Butterworth measurement band at its carrier.
    """
    rng = np.random.default_rng(seed)
    regime = regime or rng.choice(["weak", "irregular", "qrm", "combined", "clean"])
    f = rng.uniform(435, 935)
    wpm = rng.uniform(9, 52)
    jitter = rng.uniform(0.14, 0.27) if regime in ("irregular", "combined") else 0.035
    key = rng.choice(["straight", "cootie", "bug"]) if jitter > 0.1 else "paddle"
    budget = max(1, min(28, int((duration - 0.6) * wpm / 14)))
    qso = QSOCorpusGenerator(seed=int(rng.integers(2**31)))
    style = timings.draw(rng) if timings is not None and rng.random() < .75 else None
    for attempt in range(25):
        text = (
            qso.generate(min_len=min(4, budget), max_len=max(4, budget))
            if budget >= 4 and rng.random() < 0.5
            else "".join(
                rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), rng.integers(1, budget + 1))
            )
        )
        if extended and rng.random() < 0.42:
            literal = rng.choice(list(EXTENDED_CODES))
            text = text[: max(0, budget - 3)].rstrip() + " " + literal
            text = text.strip()
        elements = text_to_elements(
            text,
            1.2 / wpm,
            jitter,
            rng,
            rng.uniform(2.55, 3.5),
            rng.uniform(0.85, 1.25),
            rng.uniform(0.8, 1.4),
            key,
            rng.uniform(0, 0.12),
            codebook=EXTENDED_CODES if extended else None,
        )
        if style is not None:
            from neural_decoder.sender_timing import empirical_elements
            elements = empirical_elements(text, 1.2 / wpm, style, rng)
        if sum(d for _, d in elements) < duration - 0.55:
            break
        budget = max(1, budget - 1)
    else:
        raise ValueError("Duration too short for a complete target")
    target = _render_clean_signal(
        elements, RATE, f, rng.uniform(0.1, 7), rng, rng.uniform(2, 7), rng.uniform(0, 9)
    )
    duty = sum(d for on, d in elements if on) / sum(d for _, d in elements)
    key_power = np.mean(target**2) / duty
    target = np.pad(target, (round(0.18 * RATE), round(0.32 * RATE)))
    count = len(target)
    noise = rng.normal(size=count)
    if noise_bank and rng.random() < 0.55:
        recorded = noise_bank[rng.integers(len(noise_bank))]
        pos = rng.integers(len(recorded) - count + 1)
        recorded = recorded[pos : pos + count]
        noise = 0.2 * noise + recorded / max(recorded.std(), 1e-6)
    width = rng.uniform(300, 730)
    noise = sosfilt(
        butter(3, [max(50, f - width / 2), f + width / 2], btype="bandpass", fs=RATE, output="sos"), noise
    )
    measured = sosfilt(butter(3, [f - 125, f + 125], btype="bandpass", fs=RATE, output="sos"), noise)
    snr = rng.uniform(-2, 8) if regime in ("weak", "combined") else rng.uniform(13, 26)
    audio = target + noise * np.sqrt(key_power * 10 ** (-snr / 10) / max(np.mean(measured**2), 1e-12))
    if regime in ("qrm", "combined"):
        rival = "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"), 32))
        other = text_to_elements(rival, 1.2 / rng.uniform(16, 41), 0.06, rng)
        shift = rng.uniform(45, 160) * rng.choice([-1, 1])
        qrm = _render_clean_signal(other, RATE, f + shift, 4, rng)
        start = min(count - 1, round(RATE * rng.uniform(0.35, 0.8)))
        n = min(count - start, len(qrm))
        audio[start : start + n] += qrm[:n] * np.sqrt(2 * key_power) * 10 ** (-rng.uniform(4, 12) / 20)
    gain = rng.uniform(0.06, 0.75) / max(np.max(np.abs(audio)), 1e-9)
    meta = dict(regime=regime, snr_db=snr, wpm=wpm, carrier_hz=f)
    if alignment:
        ends = np.cumsum([round(d * RATE) for _, d in elements])
        times = np.arange(0, count + 1, 80) - round(0.18 * RATE)
        mark_index = np.searchsorted(ends, times, side="right")
        valid = (times >= 0) & (mark_index < len(elements))
        states = np.asarray([on for on, _ in elements])
        meta["alignment"] = (valid & states[np.minimum(mark_index, len(states) - 1)], f)
    return (audio * gain).astype(np.float32), text, meta
