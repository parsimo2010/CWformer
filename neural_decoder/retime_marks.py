"""Retiming measured on-air marks without resampling the receiver noise or carrier."""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def retime_marks(x, rate, annotation, speed, rng):
    pitch = annotation["pitch"]
    edges = np.clip(np.round(np.array(annotation["edges_ms"]) * rate / 1000).astype(int), 0, len(x))
    # Demodulate around the reviewed station so phase and QSB survive the warp.
    phase = 2 * np.pi * pitch / rate
    base = 2 * gaussian_filter1d(x * np.exp(-1j * phase * np.arange(len(x))), max(1, 0.003 * rate))
    envelope, gaps = [], []
    cursor = 0
    for a, b in edges:
        if b <= a:
            continue
        gap = a - cursor
        gap_length = round(max(0, gap) * rng.uniform(0.74, 1.30) / speed)
        envelope.append(np.zeros(gap_length, dtype=np.complex64))
        # Keep unkeyed receiver samples at their native rate, with guards against ringing.
        guard = round(0.009 * rate)
        if gap > 2 * guard + 0.012 * rate:
            gaps.append(x[cursor + guard : a - guard])
        length = max(2, round((b - a) * rng.uniform(0.78, 1.24) / speed))
        mark = np.interp(np.linspace(0, b - a - 1, length), np.arange(b - a), base[a:b])
        edge = min(length // 2, round(0.003 * rate))
        if edge:
            taper = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
            mark[:edge] *= taper
            mark[-edge:] *= taper[::-1]
        envelope.append(mark)
        cursor = b
    tail = max(0, len(x) - cursor)
    envelope.append(np.zeros(round(tail / speed), dtype=np.complex64))
    if tail > 0.04 * rate:
        gaps.append(x[cursor + round(0.012 * rate) :])
    if not gaps:
        # WSOLA retains the original noise spectrum for clips without a usable key-up interval.
        from neural_decoder.hybrid_audio import change_tempo

        return change_tempo(x, speed, rate)
    env = np.concatenate(envelope)
    result = (env * np.exp(1j * phase * np.arange(len(env)))).real.astype(np.float32)
    floor = np.empty_like(result)
    written = 0
    while written < len(result):
        block = gaps[rng.integers(len(gaps))]
        fade = min(round(0.004 * rate), written, len(block) // 3)
        if fade:
            ramp = np.linspace(0, np.pi / 2, fade)
            floor[written - fade : written] *= np.cos(ramp)
            floor[written - fade : written] += np.sin(ramp) * block[:fade]
        n = min(len(block) - fade, len(result) - written)
        floor[written : written + n] = block[fade : fade + n]
        written += n
    return result + floor
