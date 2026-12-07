import itertools
import math

import numpy as np
import torch

from neural_decoder.character_risk import display, gap_variants, string_risk
from neural_decoder.continuous_training import partial_ctc
from neural_decoder.train_field import distance
from neural_decoder.hybrid_audio import keying_tempo


def collapse(path):
    return tuple(k for k, _ in itertools.groupby(path) if k)


def test_slowing_fast_keying_preserves_every_mark_and_its_end_time():
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import hilbert

    rate = 8000
    t = np.arange(rate) / rate
    intervals = [(0.12, 0.15), (0.18, 0.27), (0.30, 0.33), (0.42, 0.45)]
    envelope = sum(
        np.clip(np.minimum(t - a, b - t) / 0.003, 0, 1) for a, b in intervals
    )
    x = (envelope * np.sin(2 * np.pi * 700 * t)).astype(np.float32)
    speed = 0.45
    y = keying_tempo(x, speed, rate)

    def ends(wave):
        mask = gaussian_filter1d(abs(hilbert(wave)), 6) > 0.5
        return np.flatnonzero(mask[:-1] & ~mask[1:]) + 1

    assert len(y) == round(len(x) / speed)
    assert len(ends(y)) == len(intervals)
    np.testing.assert_allclose(ends(y), ends(x) / speed, atol=rate * 0.002)


def test_optional_interior_gap_and_edge_variants_equal_exhaustive_ctc_paths():
    generator = torch.Generator().manual_seed(6)
    scores = torch.randn(6, 1, 4, generator=generator, requires_grad=True)
    probs = scores.softmax(-1)[:, 0].detach().numpy()
    targets = gap_variants((2, 1, 2, 3), [1, 2])
    assert set(targets) == {(2, 2, 3), (2, 1, 2, 3), (2, 2, 1, 3), (2, 1, 2, 1, 3)}
    allowed = {
        lead + t + tail for t in targets for lead in ((), (1,)) for tail in ((), (1,))
    }
    mass = sum(
        math.prod(float(p[i]) for p, i in zip(probs, path))
        for path in itertools.product(range(4), repeat=6)
        if collapse(path) in allowed
    )
    loss = partial_ctc(
        scores.log_softmax(-1), [(None, (2, 1, 2, 3), (0, 6), [])], [targets]
    )
    assert abs(loss.item() + math.log(mass) / 4) < 2e-6
    loss.backward()
    assert torch.isfinite(scores.grad).all()


def test_expected_character_edits_match_enumerated_path_mass_with_posteriors():
    scores = torch.tensor([[[0.1, -0.3, 0.4]], [[0.2, 0.4, -0.3]]], requires_grad=True)
    logp = scores.log_softmax(-1)
    probs = logp.exp()[:, 0].detach().numpy()
    q = (logp.detach() / 1.3).softmax(-1)[:, 0].numpy()
    draws = np.random.default_rng(81).random((2, 6, 1), dtype=np.float32)
    sampled = (draws > q.cumsum(-1)[:, None, :]).sum(-1)
    candidates = {(2,), collapse(q.argmax(-1)), *(collapse(path) for path in sampled.T)}
    mass = {c: 0.0 for c in candidates}
    for path in itertools.product(range(3), repeat=2):
        y = collapse(path)
        if y in mass:
            mass[y] += math.prod(float(p[k]) for p, k in zip(probs, path))
    z = sum(math.sqrt(p) for p in mass.values())
    expected = (
        sum(math.sqrt(p) * distance(display((2,)), display(y)) for y, p in mass.items())
        / z
    )
    loss = string_risk(logp, [2], [[2]], np.random.default_rng(81))
    assert abs(loss.item() - expected) < 2e-6
    loss.backward()
    assert torch.isfinite(scores.grad).all()
    assert scores.grad.abs().sum() > 0
