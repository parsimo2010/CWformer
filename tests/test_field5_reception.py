from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.field_reception import Reception, guide_for


def inventory():
    clips = []
    pcm = {}
    labels = {}
    for i, hz in enumerate((730, 520, 790)):
        name = "r" + str(i)
        marks = [(a, a + 145) for a in range(30, 1950, 250)]
        x = np.arange(16000) / 8000
        raw = np.zeros_like(x)
        for a, b in marks:
            inside = (1000 * x >= a) & (1000 * x < b)
            raw[inside] = 0.08 * np.sin(2 * np.pi * hz * x[inside])
        pcm[name] = raw.astype("f")
        clips.append(
            SimpleNamespace(
                id=name,
                sha=name,
                split="train",
                capture=str(i),
                snr=19,
                rate=8000,
                frames=len(x),
                text="TTTTTTTT",
                wpm=25,
            )
        )
        labels[name] = dict(sha=name, pitch=hz, edges_ms=marks)
    return clips, pcm, labels


def test_only_training_guides():
    clips, pcm, labels = inventory()
    row = labels["r0"]
    assert guide_for(clips[0], dict(row, pitch=1201)) is None
    assert guide_for(clips[0], dict(row, edges_ms=[(10, 120), (90, 210)])) is None
    assert guide_for(clips[0], dict(row, edges_ms=[(10, 70), (90, 2100)])) is None
    with pytest.raises(ValueError):
        guide_for(clips[0], dict(row, sha="wrong"))
    clips[0].split = "valid"
    with pytest.raises(ValueError):
        Reception(None, clips, labels, None, None)


def test_receptions_keep_labels_and_sample_clock(monkeypatch):
    clips, pcm, labels = inventory()
    donors = SimpleNamespace(read=lambda c: pcm[c.id])
    monkeypatch.setattr(
        "neural_decoder.survey_objectives.background",
        lambda rng, n, *args: (rng.normal(size=n).astype("f"), None, None),
    )
    r = Reception(None, clips, labels, donors, None)

    def front(y, rate):
        assert rate == 8000 and np.isfinite(y).all()
        return y.reshape(-1, 80)

    ids = ["r0", None]
    row = (front(pcm["r0"], 8000), [1] + [7] * 8 + [1], clips[0].text)
    rows = [row, row]
    usage = Counter()
    for seed in range(24):

        def draw(u):
            return r.apply(rows, ids, np.random.default_rng(seed), u, 1.0, front)

        out = draw(usage)
        assert np.array_equal(out[0][0], draw(Counter())[0][0])
        assert out[1] is row
        assert out[0][1:] == row[1:]
        assert out[0][0].shape == row[0].shape and not np.array_equal(out[0][0], row[0])
    assert usage["field_reception"] == 24 and usage["field_tempo"] > 0
    assert usage["field_add_noise"] > 0 and usage["field_competition"] > 0
    assert usage["field_interferer:0"] == 0
    assert np.array_equal(pcm["r0"], inventory()[1]["r0"])
    with pytest.raises(ValueError):
        r.apply(rows[:1], ids, np.random.default_rng(4), Counter(), 0.0, front)
    with pytest.raises(ValueError):
        r.apply([(row[0], row[1], "U")], ids[:1], np.random.default_rng(4), Counter(), 1.0, front)
    clips[0].split = "test"
    with pytest.raises(ValueError):
        r.samples(clips[0])
