"""Estimate sender timing profiles exclusively from new training keys.

Keep all within-transmission mark and gap correlations. Each example borrows
one sender's clock, without borrowing any of that sender's text.
"""

from collections import Counter, defaultdict

import numpy as np

from neural_decoder.field5_data import ledger
from neural_decoder.field_data import encode_reference
from neural_decoder.rf_pairs import sha256


def rhythm(clip, evidence):
    if clip.split != "train" or evidence["id"] != clip.id or evidence["pcm_sha256"] != clip.sha:
        raise ValueError("Ineligible timing donor")
    if not clip.wpm or not 4 <= clip.wpm <= 85:
        return {}
    edge = evidence["guide"]
    if not edge["relative"]:
        raise ValueError("Expected clip-relative timing")
    if len(edge["edges"]) < 3:
        return {}
    unit = 1.2 / clip.wpm
    style = defaultdict(list)
    last = -1.0
    it = iter(edge["edges"])
    space = False
    for code in encode_reference(clip.text, extended=True)[1:-1]:
        if code == 1:
            space = True
            continue
        marks = next(it, None)
        if not marks:
            raise ValueError("Missing donor mark")
        for j, (a, b, key) in enumerate(marks):
            if key not in (".", "-") or not (last < a < b <= clip.frames / 8000 + 1e-4):
                raise ValueError("Invalid mark extent")
            if last >= 0:
                kind = "element" if j else ("word" if space else "letter")
                style[kind].append((a - last) / unit)
            style[key].append((b - a) / unit)
            last = b
        space = False
    if next(it, None) is not None:
        raise ValueError("Extra donor mark")
    if not all(style.get(k) for k in (".", "-", "element", "letter")):
        return {}
    return dict(style)


class SurveyRhythms:
    """Capture and difficulty stratification without a preference for long DX sessions."""

    def __init__(self, survey):
        donors = {c.id: c for _, c, _ in survey.rows}
        if len(donors) != len(survey.rows):
            raise ValueError("Duplicate survey donor")
        self.identity = survey.identity
        by_source = defaultdict(list)
        self.tails = []
        self.counts = Counter()
        from neural_decoder.field5_data import read

        for directory in dict.fromkeys(d for d, _, _ in survey.rows):
            if sha256(directory / "lock.json") != survey.reports[str(directory)]:
                raise ValueError("Survey lock changed")
            p = directory / "evidence.jsonl.gz"
            if read(directory / "lock.json")["evidence"] != sha256(p):
                raise ValueError("Changed timing guide")
            for r in ledger(p):
                clip = donors.pop(r["id"], None)
                if not clip:
                    continue
                style = rhythm(clip, r)
                if not style:
                    self.counts["short_or_incomplete"] += 1
                    continue
                row = (clip.wpm, style)
                by_source[clip.capture].append(row)
                self.counts["used"] += 1
                self.counts["word"] += "word" in style
                self.counts["below_11"] += clip.wpm < 11
                self.counts["over_40"] += clip.wpm > 40
                self.counts["jitter_above_8"] += (clip.jitter or 0) > 8
                if (clip.jitter or 0) > 8 or clip.wpm < 11 or clip.wpm > 40:
                    self.tails.append(row)
        if donors or not by_source:
            raise ValueError("Training rhythm ledger is incomplete")
        self.sources = list(by_source.values())
        self.counts["sources"] = len(self.sources)
        self.counts["extreme"] = len(self.tails)

    def example(self, rng):
        if self.tails and rng.random() < 0.25:
            return self.tails[rng.integers(len(self.tails))]
        group = self.sources[rng.integers(len(self.sources))]
        return group[rng.integers(len(group))]

    def draw(self, rng):
        return self.example(rng)[1]


def faster_or_slower(rng, measured):
    """Preserve the central distribution and extend both extremes."""
    u = rng.random()
    if u < 0.10:
        return float(rng.uniform(4.8, 11.5))
    if u < 0.23:
        return float(rng.uniform(42, 72))
    return float(np.clip(measured * np.exp(rng.normal(0, 0.14)), 4.8, 72.0))
