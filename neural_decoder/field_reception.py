"""Alternate receptions for verified, original training clips.

A timing guide locates target key energy for calibration only. Keep every
transcript, boundary token, and real clock length. All backgrounds and
competing stations must be drawn from eligible training sources.
"""

from collections import defaultdict

import numpy as np

from neural_decoder.field_data import read_clip
from neural_decoder.survey_competitor import overlap
from neural_decoder.survey_objectives import interfere
from neural_decoder.survey_tempo import stretch_envelope, timing_map

RATE = 8000


def guide_for(clip, row):
    if clip.split != "train" or clip.rate != RATE or row["sha"] != clip.sha:
        raise ValueError("Field guide does not match training PCM")
    hz = float(row["pitch"])
    marks = np.asarray(row["edges_ms"], dtype=np.float64) / 1000
    if (
        not 365 < hz < 1150
        or marks.ndim != 2
        or marks.shape[1] != 2
        or len(marks) < 2
        or not np.all(np.isfinite(marks))
        or np.min(np.diff(marks.ravel())) < 0
        or np.min(marks[:, 1] - marks[:, 0]) < 0.006
        or marks[0, 0] < 0
        or marks[-1, 1] > clip.frames / RATE
    ):
        return None
    return marks, hz


class Reception:
    def __init__(self, root, clips, annotations, donors, noise):
        self.root = root
        self.donors = donors
        self.noise = noise
        self.clips = {c.id: c for c in clips if c.split == "train"}
        groups = defaultdict(list)
        self.guide = {}
        for name, row in annotations.items():
            if name not in self.clips:
                raise ValueError("Ineligible timing guide")
            clip = self.clips[name]
            guide = guide_for(clip, row)
            if guide is None or clip.frames < RATE * 0.48:
                continue
            self.guide[name] = guide
            if (
                clip.snr is not None
                and clip.snr >= 11
                and clip.frames >= RATE
                and len(guide[0]) >= 4
            ):
                groups[clip.capture].append(clip)
        if len(groups) < 2:
            raise ValueError("Need two independent reception sources")
        self.rivals = dict(groups)
        self.sources = tuple(groups)

    def samples(self, c):
        if c.split != "train" or c.id not in self.guide or c.sha != self.clips[c.id].sha:
            raise ValueError("Expected train-only PCM")
        x = self.donors.read(c) if self.donors is not None else read_clip(self.root, c)
        if len(x) != c.frames or not np.all(np.isfinite(x)):
            raise ValueError("Changed receiver samples")
        return x

    def render(self, c, rng, usage):
        marks, hz = self.guide[c.id]
        y = self.samples(c)
        mode = rng.choice(("noise", "tempo", "competition", "both"), p=(0.18, 0.35, 0.35, 0.12))
        if mode in ("tempo", "both") and c.wpm is not None and c.wpm < 57:
            strong = rng.random() < 0.44 and c.wpm <= 37
            y, marks = stretch_envelope(y, marks, hz, *timing_map(len(y), rng, strong))
            usage["field_tempo"] += 1
            usage["field_strong_tempo"] += int(strong)
        rival = None
        if mode in ("competition", "both") and c.snr is not None and c.snr >= 1:
            sources = [src for src in self.sources if src != c.capture]
            pool = self.rivals[sources[int(rng.integers(len(sources)))]]
            other = pool[int(rng.integers(len(pool)))]
            if other.sha == c.sha or c.capture == other.capture:
                raise ValueError("Repeated source")
            y, rival = overlap(y, self.samples(other), (marks, hz), self.guide[other.id], rng)
            if rival is not None:
                usage["field_competition"] += 1
                usage["field_close"] += int(abs(rival["separation"]) < 80)
                usage["field_interferer:" + other.capture] += 1
        if rival is None or rng.random() < 0.28:
            weak = c.snr is None or c.snr <= 5
            db = float(rng.uniform(4, 13) if weak else rng.uniform(-2, 9))
            y = interfere(y, marks, hz, db, rng, self.noise)
            usage["field_add_noise"] += 1
            usage["field_noise_below_0"] += int(db <= 0)
        if len(y) != c.frames or not np.all(np.isfinite(y)):
            raise ValueError("Invalid alternate reception")
        return y

    def apply(self, rows, ids, rng, usage, rate, front):
        result = []
        for row, name in zip(rows, ids, strict=True):
            if name not in self.guide or rng.random() >= rate:
                result.append(row)
                continue
            clip = self.clips[name]
            if row[2] != clip.text:
                raise ValueError("Original text differs")
            pcm = self.render(clip, rng, usage)
            replacement = front(pcm, RATE)
            if replacement.shape != row[0].shape:
                raise ValueError("Changed frame grid")
            usage["field_reception"] += 1
            usage["field_target:" + clip.capture] += 1
            result.append((replacement, row[1], row[2]))
        return result
