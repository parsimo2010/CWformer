from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.continuous_training import RATE, Interval
from neural_decoder.receiver_background import Backgrounds


def test_background_does_not_cross_edges_or_change_pcm():
    wave = np.ones(20 * RATE, dtype="f")
    wave[RATE : 19 * RATE] = 0
    row = Interval("train", "original", RATE, 19 * RATE, (), ())
    short = replace(row, stop=row.start + 3 * RATE)
    train = SimpleNamespace(quiet=[row, short], loaded={"train": wave})
    pool = Backgrounds(train)
    assert pool.spans == [row]
    usage = Counter()
    rng = np.random.default_rng(123)
    for _ in range(10):

        def front(x, rate, *, field):
            assert rate == RATE and field
            assert 4 * RATE <= len(x) <= 8 * RATE
            assert np.max(np.abs(x)) == 0
            x[:] = 2
            return np.zeros((len(x) // 80, 1))

        x, tokens, bounds, ends = pool.draw(rng, usage, front)
        assert not ends and not tokens and bounds == (0, (len(x) + 1) // 2)
    assert 0 < usage["background_shifted"] < usage["background_replay"] == 10
    assert usage["background:original"] == 10
    assert not wave[RATE : 19 * RATE].any()
    train.quiet = [replace(row, tokens=(1,))]
    with pytest.raises(ValueError, match="empty"):
        Backgrounds(train)


def test_background_includes_long_windows_by_duration():
    row = Interval("train", "session", 0, 4 * RATE, (), ())
    other = replace(row, stop=8 * RATE)
    train = SimpleNamespace(quiet=[row, other], loaded={"train": np.zeros(RATE)})
    pool = Backgrounds(train)
    np.testing.assert_allclose(pool.weights, [1 / 3, 2 / 3])
    with pytest.raises(ValueError, match="outside"):
        pool.draw(np.random.default_rng(7), Counter(), None)
