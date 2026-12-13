"""Compare training-only path weighting with exhaustive short-sequence sums."""

from itertools import groupby, product

import pytest
import torch
from torch.nn import functional as F

from neural_decoder.path_concentration import path_cost


def enumerate_paths(lp, targets, exponent):
    valid = [
        lp[range(len(words)), list(words)].sum()
        for words in product(range(lp.size(-1)), repeat=len(lp))
        if tuple(k for k, _ in groupby(words) if k) in targets
    ]
    return -torch.logsumexp(torch.stack(valid) * exponent, 0) / exponent


@pytest.mark.parametrize("scale", [1.0, 1.4, 2.0, 3.5])
def test_ordinary_ctc_matches_all_paths_and_gradient(scale):
    x = torch.randn(5, 2, 3, generator=torch.Generator().manual_seed(41), requires_grad=True)
    lp = x.log_softmax(-1)
    target = torch.tensor([2, 1, 2, 2])
    loss = path_cost(lp, scale, target=target, lengths=[4, 3], counts=[2, 2])
    truth = (
        enumerate_paths(lp[:4, 0], {(2, 1)}, scale) + enumerate_paths(lp[:3, 1], {(2, 2)}, scale)
    ) / 4
    ordinary = F.ctc_loss(lp, target, [4, 3], [2, 2], reduction="sum") / 4
    assert loss >= ordinary - 1e-6
    torch.testing.assert_close(loss, truth)
    actual = torch.autograd.grad(loss, x, retain_graph=True)[0]
    torch.testing.assert_close(actual, torch.autograd.grad(truth, x)[0])
    assert not actual[4:].any() and not actual[3:, 1].any()


def test_partial_cost_and_quiet_are_local():
    x = torch.randn(6, 2, 3, generator=torch.Generator().manual_seed(995), requires_grad=True)
    lp = x.log_softmax(-1)
    batches = [(None, (2,), (1, 5), []), (None, (), (0, 3), [])]
    got = path_cost(lp, 2, examples=batches)
    truth = enumerate_paths(lp[1:5, 0], {(2,), (1, 2), (2, 1), (1, 2, 1)}, 2) - lp[:3, 1, 0].sum()
    torch.testing.assert_close(got, truth)
    grad = torch.autograd.grad(got, x, retain_graph=True)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(truth, x)[0])
    assert not grad[:1, 0].any() and not grad[5:, 0].any() and not grad[3:, 1].any()
    with pytest.raises(ValueError):
        path_cost(lp, 0.9, examples=batches)


def test_exponent_two_penalizes_diffuse_alignments():
    # At fixed transcript probability a preferred single path is favored.
    p = torch.tensor([[[0.50, 0.50]], [[0.50, 0.50]]])
    q = torch.tensor([[[0.25, 0.75]], [[1.0, 0.0]]])
    args = dict(target=torch.tensor([1]), lengths=[2], counts=[1])
    torch.testing.assert_close(path_cost(p.log(), 1.0, **args), path_cost(q.log(), 1.0, **args))
    assert path_cost(p.log(), 2.0, **args) > path_cost(q.log(), 2.0, **args)
