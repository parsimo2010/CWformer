from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.survey_competitor import Competitors, overlap


def station(hz, strength=0.12):
    t = np.arange(20000) / 8000
    marks = np.array([(j + 0.07, j + 0.25) for j in np.arange(0, 2.25, 0.28)])
    wave = np.zeros_like(t, dtype="f")
    for start, stop in marks:
        active = (t >= start) & (t < stop)
        wave[active] = strength * np.sin(2 * np.pi * hz * t[active])
    return wave, (marks, hz)


def test_separation_and_late_start():
    x, t = station(880)
    y, u = station(510)
    for i in range(40):
        z, m = overlap(x, y, t, u, np.random.default_rng(i))
        assert z.dtype == np.float32 and z.shape == x.shape
        assert np.max(np.abs(z)) <= 0.98501
        assert m["start"] >= round(t[0][0, 1] * 8000)
        assert np.array_equal(x[: m["start"]], z[: m["start"]])
        offset = m["separation"]
        assert 36 <= abs(offset) <= 225 and 290 < 880 + offset < 1250
        spec = np.abs(np.fft.rfft(z - x))
        assert abs(spec.argmax() * 8000 / len(x) - (880 + offset)) < 1
        amplitude = np.quantile(abs(z - x), 0.97)
        assert abs(20 * np.log10(0.12 / amplitude) - m["down_db"]) < 0.4
    assert np.array_equal(x, station(880)[0])
    assert np.array_equal(y, station(510)[0])
    with pytest.raises(ValueError):
        overlap(x, y, (t[0], 145), u, np.random.default_rng(1))


def selection():
    x, g = station(700)
    rows = []
    guide = {}
    for i in range(5):
        c = SimpleNamespace(
            id=str(i),
            split="train",
            frames=len(x),
            sha=str(i),
            rate=8000,
            capture=str(i % 2),
            snr=5 if not i else 14,
        )
        rows.append((None, c, (1, 3, 4, 5, 1)))
        guide[c.id] = g
    return x, guide, SimpleNamespace(rows=rows, bank=SimpleNamespace(read=lambda i, c: x))


def test_exclusion_and_reproducibility():
    x, guide, survey = selection()
    mixer = Competitors(survey, guide)
    usage = Counter()
    c = survey.rows[0][1]
    originals = {}
    for i in range(48):
        y, info = mixer.add(x, c, guide[c.id], np.random.default_rng(i), usage, 1)
        assert info and info["source"] != c.capture and np.isfinite(y).all()
        originals[i] = y
    assert usage["competition_weak"] == 48 and usage["competition_source:1"] == 48
    assert 0 < usage["competition_within_65hz"] < 48
    for i in reversed(range(48)):
        z, info = mixer.add(x, c, guide[c.id], np.random.default_rng(i), Counter(), 1)
        assert np.array_equal(originals[i], z)
    for strength in [None, -3, 2.99]:
        c.snr = strength
        audio, info = mixer.add(x, c, guide[c.id], np.random.default_rng(0), usage, 1)
        assert info is None and audio is x
    c.split = "valid"
    with pytest.raises(ValueError):
        Competitors(survey, guide)
    with pytest.raises(ValueError):
        mixer.add(x, c, guide[c.id], np.random.default_rng(0), usage, 1)
