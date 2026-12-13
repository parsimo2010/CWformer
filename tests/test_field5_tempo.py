from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.survey_tempo import RATE, stretch_envelope, timing_map, vary


def test_conservation_and_extremes():
    rng = np.random.default_rng(12)
    for i in range(256):
        n = int(rng.integers(6000, 200000))
        a, b = timing_map(n, rng, i % 2)
        assert a[0] == b[0] == 0 and a[-1] == b[-1] == n - 1
        slopes = np.diff(b) / np.diff(a)
        assert slopes.min() >= 0.57 and slopes.max() <= 1.43
        assert np.std(slopes) > 0.0001


def clip():
    n = 32000
    t = np.arange(n) / RATE
    marks = np.array(
        [[0.25, 0.31], [0.37, 0.55], [0.76, 0.82], [1.36, 1.42], [2.24, 2.38], [3.43, 3.60]]
    )
    mask = np.zeros(n)
    for a, b in marks:
        mask[(a <= t) & (t < b)] = 0.5
    sig = (mask * np.cos(t * (2 * np.pi * 707))).astype("f")
    return sig, (marks, 707.0)


def test_no_pitch_shift_or_lost_key():
    audio, (marks, hz) = clip()
    a, b = timing_map(len(audio), np.random.default_rng(28), True)
    y, targets = stretch_envelope(audio, marks, hz, a, b)
    assert y.shape == audio.shape and y.dtype == audio.dtype
    assert targets.shape == marks.shape
    assert np.max(abs(targets - marks)) > 0.05
    for j, (left, right) in enumerate(targets):
        z = y[round((left + 0.006) * RATE) : round((right - 0.006) * RATE)]
        assert np.mean(z * z) > 0.115
        assert abs(np.argmax(np.abs(np.fft.rfft(z, RATE))) - hz) <= 1
        if j:
            quiet = y[round((targets[j - 1, 1] + 0.01) * RATE) : round((left - 0.01) * RATE)]
            assert np.mean(quiet * quiet) < 0.0001
    x, original = stretch_envelope(audio, marks, hz, a, a)
    np.testing.assert_array_equal(x, audio)
    np.testing.assert_array_equal(original, marks)
    with pytest.raises(ValueError):
        stretch_envelope(audio, marks, hz, a, b[::-1])


def test_tempo_guard_and_independent_counts():
    signal, guide = clip()
    c = SimpleNamespace(rate=RATE, frames=len(signal), snr=-2, wpm=9, split="train")
    counts = Counter()
    rng = np.random.default_rng(24)
    y, (marks, hz) = vary(signal, c, guide, rng, counts, 1.0)
    assert not np.array_equal(y, signal)
    assert not np.allclose(marks, guide[0]) and hz == guide[1]
    assert counts["tempo_weak"] == counts["tempo_slow"] == counts["tempo_modified"] == 1
    for wpm in (79, None):
        c.wpm = wpm
        z, _ = vary(signal, c, guide, rng, counts, 1.0)
        np.testing.assert_array_equal(z, signal)
    c.split = "guard"
    with pytest.raises(ValueError):
        vary(signal, c, guide, rng, counts, 1.0)
