"""Add real, independently keyed stations to training audio while keeping the target fixed."""

import math
from collections import defaultdict

import numpy as np

from neural_decoder.field5_data import translate
from neural_decoder.field_data import read_clip
from neural_decoder.survey_switches import mark_power

RATE = 8000


def overlap(x, z, target, rival, rng):
    """Set power relative to real key interiors and preserve the first target pulse.

    Both guides refer to this exact sample clock. Fades at the two edges of
    the inserted signal simulate the competing receiver coming into range.
    Return the unscaled target and None if there is too little room.
    """
    a, f = target
    b, g = rival
    if not 365 < f < 1150 or not 360 < g < 1150:
        raise ValueError("Unusable pitch in a competing station")
    if len(a) == 0 or len(b) == 0:
        raise ValueError("Empty keyed interval")
    # Signal position and ratio are independent of the transmitted characters.
    room = min(len(x), round(a[-1, 1] * RATE))
    first = max(round(a[0, 1] * RATE), round(rng.uniform(0.1, 0.38) * room))
    usable = min(room - first, len(z))
    if usable < 0.43 * RATE:
        return x, None
    lead = int(rng.integers(len(z) - usable + 1))
    # Ensure that at least 30 ms of a rival key, or a complete shorter
    # element, is inside the added interval.
    on = np.maximum(lead, b[:, 0] * RATE)
    off = np.minimum(lead + usable, b[:, 1] * RATE)
    if not np.any(off - on >= np.minimum(0.030 * RATE, (b[:, 1] - b[:, 0]) * RATE * 0.9)):
        return x, None
    separation = float(rng.uniform(36, 92) if rng.random() < 0.5 else rng.uniform(92, 225))
    separation *= -1 if rng.random() < 0.5 else 1
    if not 290 < f + separation < 1250:
        separation = -separation
    gap = float(rng.uniform(2.0, 13.0))
    offset = f + separation - g
    y = translate(z[lead : lead + usable], offset).copy()
    scale = math.sqrt(mark_power(x, a) / mark_power(z, b)) * 10 ** (-gap / 20)
    edge = round(rng.uniform(0.004, 0.045) * RATE)
    taper = np.sin(np.linspace(0, np.pi / 2, edge)) ** 2
    y[:edge] *= taper
    y[-edge:] *= taper[::-1]
    wave = x.copy()
    wave[first : first + usable] += y * scale
    wave /= max(1.0, float(np.max(abs(wave))) / 0.985)
    return wave, dict(start=first, frames=usable, offset=lead, separation=separation, down_db=gap)


class Competitors:
    def __init__(self, survey, guide):
        self.survey = survey
        self.guide = guide
        eligible = defaultdict(list)
        for i, (_, clip, labels) in enumerate(survey.rows):
            if clip.split != "train" or clip.rate != RATE or clip.id not in guide:
                raise ValueError("Competitor requires a checked training passage")
            if (
                clip.snr is not None
                and clip.snr >= 10.0
                and clip.frames >= RATE
                and sum(k != 1 for k in labels) >= 3
            ):
                eligible[clip.capture].append(i)
        self.groups = dict(eligible)
        self.captures = tuple(self.groups)
        if len(self.groups) < 2:
            raise ValueError("Need independent training sources for competition")

    def add(self, audio, clip, target, rng, usage, probability):
        if clip.split != "train" or clip.rate != RATE or len(audio) != clip.frames:
            raise ValueError("Invalid training target")
        if clip.snr is None or clip.snr < 3 or len(audio) < 0.85 * RATE:
            return audio, None
        if rng.random() >= probability:
            return audio, None
        choices = [src for src in self.captures if src != clip.capture]
        pool = self.groups[choices[int(rng.integers(len(choices)))]]
        index = pool[int(rng.integers(len(pool)))]
        folder, other, _ = self.survey.rows[index]
        if other.capture == clip.capture or other.sha == clip.sha or other.split != "train":
            raise ValueError("Aliased or reserved competitor")
        bank = self.survey.bank
        signal = bank.read(index, other) if bank else read_clip(folder, other)
        wave, info = overlap(audio, signal, target, self.guide[other.id], rng)
        if info:
            info["source"] = other.capture
            usage["competition"] += 1
            usage["competition_frames"] += info["frames"]
            usage["competition_within_65hz"] += int(abs(info["separation"]) <= 65)
            usage["competition_within_5db"] += int(info["down_db"] <= 5)
            usage["competition_weak"] += int(clip.snr <= 5)
            usage["competition_source:" + other.capture] += 1
        else:
            usage["competition_skipped"] += 1
        return wave, info
