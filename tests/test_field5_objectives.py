from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neural_decoder.survey_objectives import (
    CarrierTargets,
    alternatives,
    contrast,
    interfere,
)


def test_ctc_competition_preserves_keyed_targets_and_edge_padding():
    y = [1, 9, 5, 1, 8, 1, 11, 1]
    variants = list(alternatives(y, 5, np.random.default_rng(1)))
    assert len(set(variants)) == 3
    assert all(v[0] == v[-1] == 1 and [k for k in v if k != 1] == [9, 5, 8, 11] for v in variants)
    assert all(abs(len(v) - len(y)) == 1 for v in variants)
    assert not list(alternatives([1, 9, 1], 5, np.random.default_rng(1)))


def test_space_loss_uses_alignment_and_real_lengths():
    y = [1, 2, 1, 3, 1]
    correct = [1, 0, 2, 0, 0, 1, 0, 3, 0, 1, 0]
    wrong = [1, 0, 2, 0, 0, 0, 0, 3, 0, 1, 0]

    def evaluate(tokens):
        logits = torch.nn.functional.one_hot(torch.tensor(tokens), num_classes=5).float() * 6
        logits = logits[:, None].requires_grad_()
        val = contrast(logits.log_softmax(-1), [len(correct)], [y], np.random.default_rng(5))
        val.backward()
        assert torch.isfinite(logits.grad).all()
        assert torch.count_nonzero(logits.grad[len(correct) :]) == 0
        return val.item()

    assert evaluate(correct + [1, 1]) < evaluate(wrong)
    assert evaluate(correct + [2, 3]) == pytest.approx(evaluate(correct))


def test_additional_noise_preserves_key_duration_and_signal_support():
    t = np.arange(24000) / 8000
    edges = np.array([[0.14, 0.22], [0.31, 0.55], [1.25, 1.33]])
    gate = sum((t >= a) & (t < b) for a, b in edges)
    x = (np.sin(2 * np.pi * 700 * t) * gate * 0.15).astype("f")
    y = interfere(x, edges, 700, 8, np.random.default_rng(201), [])
    assert len(y) == len(x) and np.max(abs(y)) <= 1
    assert y[gate == 0].std() > 0 and y[gate > 0].std() > y[gate == 0].std()
    assert np.argmax(np.correlate(y[:5000], x[:5000], mode="full")) == 4999


def test_carrier_target_follows_augmentation_and_excludes_padding():
    test = CarrierTargets.__new__(CarrierTargets)
    test.batch = []
    test.guide = {"a": (np.array([[0.01, 0.06], [0.09, 0.19]]), 701)}
    c = SimpleNamespace(id="a", snr=-3)
    x = np.ones(1600)
    assert test.perturb(x, c, 100, np.random.default_rng(1), {}, 1) is x
    assert test.batch[-1][1] == 801
    key = torch.randn(1, 100, requires_grad=True)
    pitch = torch.randn(1, 100, 112, requires_grad=True)
    value = test.loss(key, pitch)
    value.backward()
    assert key.grad[0, 19] < 0 and key.grad[0, 23] > 0
    assert torch.count_nonzero(key.grad[:, 45:]) == 0
    assert torch.count_nonzero(pitch.grad[:, 45:]) == 0
    assert abs(pitch.grad[0, 19].argmin().item() - (801 / 15.625 - 10)) <= 1
