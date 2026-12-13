"""Loss localization, clocks, prefetch and gradient isolation for paired training."""

from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neural_decoder.survey_consistency import (
    consistency,
    pack_reference,
    predict_reference,
    reference,
)
from neural_decoder.survey_tempo import vary
from neural_decoder.train_field5 import training_stream


def test_same_clock():
    rng = np.random.default_rng(19)
    clean = np.cos(np.arange(8000) * 2 * np.pi * 700 / 8000).astype("f")
    c = SimpleNamespace(split="train", frames=8000, rate=8000, wpm=20, snr=12.0)
    marks = np.array([[0.1, 0.2], [0.3, 0.5], [0.65, 0.75]])
    guide = marks, 700

    def front(x, rate):
        return x[::80, None].copy()

    a = reference(clean, c, guide, rng, 1.0, front)
    full, aligned = vary(clean, c, guide, rng, Counter(), 1.0)
    assert not np.array_equal(aligned[0], marks)
    np.testing.assert_array_equal(a, front(full, 8000))
    x = pack_reference([a], [(a, [2], "K")], 128)
    np.testing.assert_array_equal(x.numpy()[0, :100], a)
    with pytest.raises(ValueError):
        pack_reference([a], [(a[:-1], [2], "K")], 128)
    c.split = "valid"
    with pytest.raises(ValueError):
        reference(clean, c, guide, rng, 1.0, front)


def test_padding_and_detach():
    torch.manual_seed(46)
    logits = torch.randn(18, 2, 8, requires_grad=True)
    other = torch.randn(18, 2, 8, requires_grad=True)
    p, t = logits.log_softmax(-1), other.log_softmax(-1)
    assert consistency(p, p, [14, 18], [3, 3]).abs().item() < 1e-6
    loss = consistency(p, t, [14, 18], [3, 3])
    single = [
        consistency(p[:n, i : i + 1], t[:n, i : i + 1], [n], [3]) for i, n in enumerate([14, 18])
    ]
    torch.testing.assert_close(loss, sum(single) / 2)
    loss.backward()
    assert loss.item() > 0 and other.grad is None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:14, 0].abs().sum() > 0
    assert logits.grad[14:, 0].abs().sum() == 0


def test_delay():
    def sequence(i):
        logits = torch.zeros(24, 1, 2)
        logits[:, :, 0] = 8
        logits[i, 0, 1] = 16
        return logits.log_softmax(-1)

    t = sequence(9)
    assert 0 < consistency(sequence(10), t, [24], [1]) < consistency(sequence(15), t, [24], [1])


def test_dropout_restored_on_failure_and_success():
    class Network(torch.nn.Module):
        def forward_features(self, clean, limits):
            assert not torch.is_grad_enabled() and not self.training
            if not limits:
                raise ValueError
            return clean * 2, limits

    net = Network()
    clean = torch.ones(4, 1, 2, requires_grad=True)
    assert not predict_reference(net, clean, [4]).requires_grad and net.training
    with pytest.raises(ValueError):
        predict_reference(net, clean, [])
    assert net.training


def test_paired_prefetch():
    class Sampler:
        def next(self, s):
            self.reference_features = s * 5
            self.carrier_targets = SimpleNamespace(batch=[s])
            return "survey", s

    cfg = SimpleNamespace(
        prefetch=True, steps=15, save_every=4, carrier_weight=0.06, consistency_weight=0.08
    )
    for s, block, values in training_stream(Sampler(), 0, cfg):
        assert block == ("survey", s)
        assert values == ((s,), 5 * s)
