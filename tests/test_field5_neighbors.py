import numpy as np
import pytest
import torch

from neural_decoder.field_data import decode_token, encode_reference
from neural_decoder.morse_neighbors import alphabet, candidates, contrast, edits, local


def labels(s):
    return tuple(encode_reference(s, extended=True))


def test_one_edit_alphabet():
    codes, emit = alphabet()
    for index, code in codes.items():
        canonical = emit[code]
        assert codes[canonical] == code
        for _, choices in local(index):
            for variant in choices:
                assert variant != (index,)
                assert all(x in codes for x in variant)
    assert len(emit) >= 59
    for name, key in (("<BT>", "="), ("<AR>", "+"), ("<AS>", "&")):
        assert labels(name) == labels(key)
    test = set(edits(labels("A")))
    assert ("weight", labels("I")) in test
    assert ("weight", labels("M")) in test
    assert ("missing", labels("E")) in test
    assert ("extra", labels("U")) in test
    assert ("split", labels("ET")) in test
    assert ("join", labels("A")) in set(edits(labels("ET")))
    assert ("join", labels("A")) not in set(edits(labels("E T")))


def test_cap_lengths_seeded_and_repeated_tokens():
    y = labels("EE <SOS> A <HH>")
    x = candidates(y, 20, np.random.default_rng(44))
    assert x == candidates(y, 20, np.random.default_rng(44))
    assert len(set(x)) == len(x) == 5
    assert y not in x
    assert all(t[0] == 1 and t[-1] == 1 and t.count(1) == y.count(1) for t in x)
    assert not candidates(labels("EE"), 2, np.random.default_rng(5))
    assert labels("EE") not in candidates(labels("I"), 4, np.random.default_rng(5))
    assert not any(v == labels("A") for _, v in edits(labels("A E")))
    for _, target in edits(labels("EEE")):
        assert all(decode_token(i) for i in target)


def test_loss_matches_positive_and_competitor():
    y = labels("ET")

    def evaluate(s, strength):
        raw = torch.zeros((13, 1, 65))
        raw[:, :, 0] = 3
        for t, token in enumerate(labels(s)):
            raw[2 * t + 1, 0, token] = strength
        raw.requires_grad_()
        loss = contrast(raw.log_softmax(-1), [11], [y], np.random.default_rng(24), 20)
        loss.backward()
        assert torch.isfinite(raw.grad).all()
        assert not torch.any(raw.grad[11:])
        return float(loss.detach())

    assert evaluate("ET", 17) < evaluate("ET", 11) < evaluate("A", 11) < evaluate("A", 17)


@pytest.mark.parametrize("tokens", [[], [1, 1]])
def test_quiet_clips(tokens):
    x = torch.randn((8, 2, 65), requires_grad=True)
    loss = contrast(x.log_softmax(-1), [6, 8], [tokens, tokens], np.random.default_rng(0))
    loss.backward()
    assert loss.item() == 0
    assert not torch.any(x.grad)


def test_mixed_lengths_padding_and_order():
    x = torch.randn((15, 4, 65), generator=torch.Generator().manual_seed(111), requires_grad=True)
    lengths = [12, 13, 10, 15]
    targets = [labels("E"), labels("I"), [], labels("AK")]
    loss = contrast(x.log_softmax(-1), lengths, targets, np.random.default_rng(3))
    loss.backward()
    assert float(loss.detach()) > 0.0
    assert torch.isfinite(x.grad).all()
    assert not torch.any(x.grad[:, 2])
    for i, n in enumerate(lengths):
        assert not torch.any(x.grad[n:, i])
