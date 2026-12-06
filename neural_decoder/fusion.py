"""Fuse independently decoded passages using local CTC likelihood ratios."""

from __future__ import annotations

from difflib import SequenceMatcher
import re

import numpy as np
from scipy.signal import find_peaks
import torch
from torch.nn import functional as F

from neural_decoder.field_data import decode_token, encode_reference, resample
from neural_decoder.train_field import distance, normalize


def token_score(frames, symbols):
    """Marginalize over the CTC alignments of one literal token sequence."""
    if len(symbols) + sum(a == b for a, b in zip(symbols, symbols[1:])) > len(frames):
        return -float("inf")
    try:
        ids = [
            encode_reference(symbol, extended=frames.shape[-1] > 53)[1] if symbol != " " else 1
            for symbol in symbols
        ]
    except ValueError:
        return -float("inf")
    if not ids:
        return float(frames[:, 0].sum())
    return -float(F.ctc_loss(frames[:, None], torch.tensor(ids), [len(frames)], [len(ids)], reduction="sum"))


def alternatives(log_probs, classic):
    """Each span carries competing literal strings and acoustic evidence per edit."""
    path = log_probs.argmax(-1)
    starts = np.flatnonzero(np.r_[True, path[1:] != path[:-1]])
    ends = np.r_[starts[1:], len(path)]
    spans = [(a, b, normalize(decode_token(path[a])) or " ") for a, b in zip(starts, ends) if path[a]]
    # Keep the boundary spaces in the context used to score first/last characters.
    neural = [s for a, b, s in spans]
    other = re.findall(
        r"<[^>]+>|.", " ".join(classic.upper().split()).replace("=", "<BT>").replace("+", "<AR>")
    )
    if neural and neural[0] == " ":
        other.insert(0, " ")
    if len(neural) > 1 and neural[-1] == " ":
        other.append(" ")
    frames = torch.as_tensor(log_probs, dtype=torch.float32)
    supported = {normalize(decode_token(i)) for i in range(1, frames.shape[-1])} | {" "}
    output = []
    for tag, a, b, c, d in SequenceMatcher(None, neural, other, autojunk=False).get_opcodes():
        n, m = neural[a:b], other[c:d]
        advantage = 0.0
        if tag != "equal":
            # Include one full shared symbol on either side as an anchor. An
            # insertion can occupy the blank interval between two anchors.
            left = max(a - 1, 0)
            right = min(b + 1, len(neural))
            lo = spans[left][0] if a and spans else 0
            hi = spans[right - 1][1] if b < len(spans) else len(frames)
            local = frames[lo:hi]
            prefix, suffix = neural[left:a], neural[b:right]
            score_n = token_score(local, prefix + n + suffix)
            score_m = token_score(local, prefix + m + suffix)
            # Accept a literal outside the neural alphabet from the decoder that supports it.
            if any(s not in supported for s in m):
                advantage = -float("inf")
            else:
                advantage = (score_n - score_m) / max(1, distance(n, m))
        output.append(("".join(n), "".join(m), advantage))
    return output


def fuse(spans, threshold):
    return "".join(n if advantage > threshold else m for n, m, advantage in spans).strip()


def carrier_quality(audio, rate):
    """Spectral dominance of one keyed carrier over noise and other modulated peaks."""
    x = resample(audio, rate, 8000)
    if len(x) < 512:
        x = np.pad(x, (0, 512 - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, 512)[::80]
    power = np.abs(np.fft.rfft(frames * np.hanning(512))) ** 2
    high, low = np.percentile(power, [85, 20], axis=0)
    dynamic = np.maximum(high - low, 0)
    center = np.argmax(dynamic[26:65]) + 26  # MorseDecode's 400--1000 Hz acquisition range.
    band = np.arange(center - 8, center + 9)
    floor = np.median(high[band[np.abs(band - center) >= 3]]) * 16
    peaks = find_peaks(dynamic[26:65])[0] + 26
    rivals = peaks[np.abs(peaks - center) >= 3]
    competitor = dynamic[rivals].max() if len(rivals) else 0
    db = 10 * np.log10((dynamic[center] + 1e-12) / (floor + competitor + 1e-12))
    return float(np.clip((db + 3) / 18, 0, 1))


def fusion_threshold(value, audio, rate, adaptive):
    return value * (0.45 + 0.95 * carrier_quality(audio, rate)) if adaptive else value
