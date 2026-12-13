"""Vary only the sender's word clock in full-duration training synthesis."""

import numpy as np

from neural_decoder.survey_synthetic import recorded_sender


def vary(style, rng):
    """Use the actual donor sequence in order with independent pauses superposed.

    The normal scheduler cycles a single observed word gap through the entire
    passage on many short donors. Build a longer cycle while retaining the
    within-sender mean spacing and its relationship to the letter clock.
    """
    source = style.get("word") or [7.0]
    values = np.asarray(source, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all() or values.min() <= 0:
        raise ValueError("Invalid donor word spacing")
    count = len(values) * max(1, (24 + len(values) - 1) // len(values))
    sigma = float(rng.choice([0.045, 0.17, 0.32], p=[0.30, 0.40, 0.30]))
    ratios = np.exp(rng.normal(0, sigma, count))
    hesitation = rng.random(count) < 0.125
    ratios[hesitation] *= rng.uniform(1.38, 2.55, hesitation.sum())
    # A common clock cannot represent a letter and a word at the same pause.
    # Keep the existing guard above 4.85 dits. The scheduler then applies
    # the donor's scale, operator jitter and its own bounds as usual.
    word = np.clip(np.resize(values, count) * ratios, 4.91, 16.0)
    return dict(style, word=word.tolist())


class WordVariation:
    def __init__(self, seed, timings):
        self.timings = timings
        self.rng = np.random.default_rng([seed, 57344])

    def example(self, rng):
        wpm, style = self.timings.example(rng)
        return wpm, vary(style, self.rng)


def spaced_sender(seed, noise_bank=(), *, timings):
    y, text, info = recorded_sender(
        seed, noise_bank=noise_bank, timings=WordVariation(seed, timings)
    )
    info["varied_words"] = True
    return y, text, info
