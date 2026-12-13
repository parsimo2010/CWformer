"""Preserve donor marks and independent RNG, including single-word profiles."""

import numpy as np
import pytest

from neural_decoder.field_data import encode_reference
from neural_decoder.survey_spacing import WordVariation, spaced_sender, vary


class Donor:
    def example(self, rng):
        return 31.5, {".": [0.9], "-": [3.1], "element": [0.9], "letter": [2.95], "word": [7.4]}


def test_only_pause_clock_changes():
    a, b = np.random.default_rng(9271), np.random.default_rng(9271)
    donor = Donor()
    x, y = donor.example(a), WordVariation(71, donor).example(b)
    assert x[0] == y[0]
    assert x[1]["word"] == [7.4]
    for k in (".", "-", "element", "letter"):
        assert x[1][k] == y[1][k]
    assert len(y[1]["word"]) == 24
    assert np.std(y[1]["word"]) > 0.1
    assert 4.91 <= min(y[1]["word"]) < max(y[1]["word"]) <= 16
    assert a.random() == b.random()


def test_missing_donor_words():
    rng = np.random.default_rng(532)
    assert len(vary({}, rng)["word"]) == 24
    for v in [0, float("nan"), -1]:
        with pytest.raises(ValueError):
            vary({"word": [v]}, rng)


def test_pause_audio_clock():
    donor = Donor()
    count = 0
    for seed in range(17):
        a, text, data = spaced_sender(seed, timings=donor)
        assert len(a) == 53520 and np.isfinite(a).all()
        assert data["varied_words"] and data["donor"]
        assert len(encode_reference(text, extended=True)) >= len(data["keys"])
        assert text == "".join(
            (" " if k["word_before"] else "") + k["symbol"] for k in data["keys"]
        )
        count += sum(k["word_before"] for k in data["keys"])
        last = -1
        for k in data["keys"]:
            for start, stop, mark in k["marks"]:
                assert last < start < stop < len(a)
                assert mark in ".-"
                last = stop
    assert count > 0
    b, t, info = spaced_sender(16, timings=donor)
    assert np.array_equal(a, b) and t == text and data["keys"] == info["keys"]
