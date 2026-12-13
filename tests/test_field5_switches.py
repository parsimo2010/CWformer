from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.field_data import encode_reference
from neural_decoder.survey_switches import Switches, join, mark_power


def segment(hz, db=0):
    t = np.arange(20000) / 8000
    guide = np.array(
        [
            [0.1, 0.16],
            [0.34, 0.4],
            [0.58, 0.64],
            [0.7, 0.76],
            [0.82, 1.0],
            [1.06, 1.12],
            [1.18, 1.36],
        ],
        dtype="f",
    )
    mask = np.zeros(len(t))
    for a, b in guide:
        mask[(a < t) & (t < b)] = 1
    audio = np.sin(2 * np.pi * hz * t) * 0.29 * mask * 10 ** (db / 20)
    return audio.astype("f"), (guide, hz)


def test_join_margin_timing_and_tones():
    a, fa = segment(690.0)
    b, fb = segment(710.0, -8.0)
    x, info = join(a, b, fa, fb, (520, 888), 2576, np.random.default_rng(23), [])
    assert len(x) == len(a) + len(b) + 2576
    assert info["seam"] == len(a) + 2576
    assert abs(info["left_stop"] - 1.36 * 8000) <= 1
    assert abs(info["right_start"] - info["seam"] - 800) <= 1
    for start, pitch in ((0, 520), (info["seam"], 888)):
        sig = x[start : start + len(a)]
        assert abs(np.argmax(abs(np.fft.rfft(sig))) * 8000 / len(a) - pitch) < 1.0
        assert np.mean(sig[820:1240] ** 2) > np.mean(sig[1520:2200] ** 2)
    ratio = 10 * np.log10(mark_power(x[info["seam"] :], fb[0]) / mark_power(x, fa[0]))
    assert abs(ratio - info["gain"]) < 1.2
    assert np.max(abs(x)) <= 0.97001
    with pytest.raises(ValueError):
        join(a, b, fa, fb, (500, 700), -1, np.random.default_rng(0), [])
    with pytest.raises(ValueError):
        mark_power(np.zeros_like(a), fa[0])


class MemoryBank:
    def read(self, i, c):
        return segment(680.0 + i * 10)[0]


def fixture():
    rows = []
    timing = {}
    for i in range(3):
        c = SimpleNamespace(
            id=str(i),
            capture=str(i),
            sha=str(i),
            split="train",
            wpm=(13, 21, 36)[i],
            frames=20000,
            rate=8000,
            text="EE<AR>",
        )
        rows.append((None, c, encode_reference(c.text, extended=True)))
        timing[c.id] = segment(680.0 + i * 10)[1]
    return SimpleNamespace(rows=rows, bank=MemoryBank()), timing


def test_distinct_sources_prosign_integrity_and_reproducibility():
    survey, timing = fixture()
    model = Switches(survey, [], timing)
    usage = Counter()
    for seed in range(32):
        x, label, text = model.example(np.random.default_rng(seed), usage)
        other, _, _ = model.example(np.random.default_rng(seed), Counter())
        np.testing.assert_array_equal(x, other)
        assert label == encode_reference("EE<AR> EE<AR>", extended=True)
        assert label.count(1) == 3
        assert text == "EE<AR> EE<AR>"
    assert usage["sender_changes"] == 32 and usage["switch_keys"] == 192
    assert usage["adjacent_during_switch"] and usage["abrupt_pitch"]
    assert usage["similar_pitch"] and usage["weaker_incoming"]


def test_no_guard_no_repeat_no_relabel():
    survey, timing = fixture()
    survey.rows[0][1].split = "guard"
    with pytest.raises(ValueError):
        Switches(survey, [], timing)
    survey, timing = fixture()
    for _, item, _ in survey.rows:
        item.capture = "one"
    with pytest.raises(ValueError):
        Switches(survey, [], timing)
    survey, timing = fixture()
    for _, item, _ in survey.rows:
        item.text = "EEE"
    with pytest.raises(ValueError):
        Switches(survey, [], timing).example(np.random.default_rng(1), Counter())
