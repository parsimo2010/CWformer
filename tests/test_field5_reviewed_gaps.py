import itertools

import numpy as np
import pytest
import torch

from neural_decoder.reviewed_gaps import contrast


def check_loss(logits, *items):
    return contrast(
        logits.log_softmax(-1),
        [(None, y, span, []) for y, span in items],
        np.random.default_rng(6),
    )


def test_matches_raw_ctc_path_enumeration():
    x = torch.randn(5, 1, 4, generator=torch.Generator().manual_seed(76))
    p = x.softmax(-1)[:, 0]
    odds = {(2, 3): 0, (2, 1, 3): 0}
    for path in itertools.product(range(4), repeat=len(x)):
        keys = tuple(k for k, _ in itertools.groupby(path) if k)
        if keys[:1] == (1,):
            keys = keys[1:]
        if keys[-1:] == (1,):
            keys = keys[:-1]
        if keys in odds:
            odds[keys] += p[range(len(x)), list(path)].prod()
    for ref, other in itertools.permutations(odds):
        expected = torch.log1p((odds[other] / odds[ref]).sqrt())
        torch.testing.assert_close(check_loss(x, (ref, (0, 5))), expected)


def test_gradients_respect_review_bounds_and_silent_intervals():
    x = torch.randn(17, 3, 6, requires_grad=True)
    items = [((2, 1, 4, 2, 2), (3, 16)), ((), (2, 11)), ((3, 4, 5), (5, 14))]
    loss = check_loss(x, *items)
    loss.backward()
    assert torch.isfinite(x.grad).all()
    for i, (tokens, (a, b)) in enumerate(items):
        assert not x.grad[:a, i].any() and not x.grad[b:, i].any()
        assert bool(x.grad[a:b, i].any()) == bool(tokens)


def test_repeated_symbol_requires_extra_ctc_frame():
    with pytest.raises(ValueError):
        check_loss(torch.randn(3, 1, 4), ((2, 2), (0, 2)))


def test_no_comparable_boundary():
    x = torch.randn(2, 3, 4)
    assert check_loss(x, ((), (0, 2)), ((3,), (0, 2)), ((2, 3), (0, 2))) == 0
