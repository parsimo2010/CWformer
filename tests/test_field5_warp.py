from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.field_warp import Warped, mask, remap, schedule


@pytest.mark.parametrize("length", [3840, 5555, 16382, 30264, 129651])
def test_warp_schedule(length):
    rng = np.random.default_rng(108)
    x = np.sin(2 * np.pi * np.arange(length) * 700 / 8000).astype("f")
    for slow in (True, False):
        a, b = schedule(length, rng, slow)
        assert a[0] == b[0] == 0
        assert a[-1] == b[-1] == length
        assert np.min(np.diff(a)) >= 1500
        assert np.all(np.diff(b) > 0)
        assert not np.array_equal(a, b)
        y = remap(x, a, b)
        assert y.shape == x.shape
        assert np.isfinite(y).all()
        assert abs(np.argmax(abs(np.fft.rfft(y))) * 8000 / length - 700) < 5
        assert np.mean(y**2) > 0.38
        with pytest.raises(ValueError):
            remap(x[:-1], a, b)


def test_mask():
    x = np.random.default_rng(168).normal(size=49685).astype("f")
    for db in (-2, 4, 9):
        y = mask(x, 760, db, 250, np.random.default_rng(420))
        assert 10 * np.log10(np.mean(x**2) / np.mean((y - x) ** 2)) == pytest.approx(db, abs=1e-4)
        assert np.array_equal(y, mask(x, 760, db, 250, np.random.default_rng(420)))
    with pytest.raises(ValueError):
        mask(x, 760, -10, 155, np.random.default_rng(420))


def test_training_only():
    rows = [
        SimpleNamespace(
            split="train",
            id=str(i),
            sha=str(i),
            capture=str(i),
            rate=8000,
            frames=8000,
            snr=14,
            wpm=21,
            text="H",
        )
        for i in range(2)
    ]
    guides = {
        c.id: dict(pitch=700, edges_ms=[[30, 85], [148, 200], [260, 310], [365, 419]], sha=c.sha)
        for c in rows
    }
    donors = SimpleNamespace(
        read=lambda c: np.sin(2 * np.pi * 700 * np.arange(8000) / 8000).astype("f")
    )
    w = Warped(None, rows, guides, donors, None)
    u = Counter()
    original = [(np.zeros((90, 3)), [1], "H")]
    rng = np.random.default_rng(111)
    for i in range(16):
        y = w.apply(original, ["0"], rng, u, 1.0, lambda y, rate: y[:270].reshape(90, -1))
        assert y[0][0].shape == (90, 3)
        assert y[0][1:] == original[0][1:]
    assert u["warp_examples"] == 16
    assert 0 < u["warp_tempo"] < 16
    rows[0].split = "test"
    with pytest.raises(ValueError):
        w.render(rows[0], rng, u)
