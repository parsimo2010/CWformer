"""Replay long independent train-only background spans inside reviewed batches."""

from dataclasses import replace

import numpy as np

from neural_decoder.character_risk import cold_example
from neural_decoder.continuous_training import RATE, audio
from neural_decoder.field5_data import translate


class Backgrounds:
    """Weight by duration, to expose more of the long empty channels."""

    def __init__(self, reviewed):
        self.loaded = reviewed.loaded
        self.spans = []
        for r in reviewed.quiet:
            if r.tokens or r.ends or r.start < 0 or r.start >= r.stop:
                raise ValueError("Expected an earlier verified empty training interval")
            if r.stop - r.start >= 4 * RATE:
                self.spans.append(r)
        if not self.spans:
            raise ValueError("No long receiver negatives")
        n = np.asarray([r.stop - r.start for r in self.spans], dtype=np.float64)
        self.weights = n / n.sum()

    def draw(self, rng, usage, front):
        row = self.spans[int(rng.choice(len(self.spans), p=self.weights))]
        x = self.loaded.get(row.path)
        if x is None:
            x = audio(row.path)
        stop = min(len(x), row.stop)
        if row.stop > stop + 1:
            raise ValueError("Quiet span outside its training signal")
        size = min(int(rng.integers(4 * RATE, 8 * RATE + 1)), stop - row.start)
        start = int(rng.integers(row.start, stop - size + 1))
        pcm = x[start : start + size].copy()
        if rng.random() < 0.45:
            pcm = translate(pcm, float(rng.uniform(-55, 55)))
            usage["background_shifted"] += 1
        usage["background_samples"] += size
        usage["background_replay"] += 1
        usage["background:" + row.source] += 1
        return cold_example(replace(row, start=0, stop=size), front, pcm)
