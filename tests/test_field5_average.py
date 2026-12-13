"""One acoustic model with a running parameter average during an inventory pass."""

import pytest
import torch

from neural_decoder.train_field5 import average_for


def scalar():
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.detach().fill_(1.0)
    return model


def test_average_uses_parent_and_all_updates_and_resumes():
    model = scalar()
    avg = average_for(model, 0.99990)
    for i in range(8):
        model.weight.detach().fill_(i + 2)
        avg.update()
    prior = {"args": {"ema_decay": 0.99990}, "ema": [p.clone() for p in avg.shadow]}
    resumed = scalar()
    continuation = average_for(resumed, 0.99990, prior)
    for i in range(8, 60):
        for m, a in ((model, avg), (resumed, continuation)):
            m.weight.detach().fill_(i + 2)
            a.update()
    with avg.apply(), continuation.apply():
        assert torch.equal(model.weight, resumed.weight)
        want = 0.99990**60 + sum((i + 2) * 0.00010 * 0.99990 ** (59 - i) for i in range(60))
        assert model.weight.item() == pytest.approx(want, abs=2e-6)
    assert model.weight.item() == resumed.weight.item() == 61
    assert prior["ema"][0].item() < avg.shadow[0].item()
    with pytest.raises(ValueError, match="changed"):
        average_for(model, 0.991, prior)


@pytest.mark.parametrize("decay", [0, -1, float("nan"), float("inf"), 1, 1.1])
def test_invalid_rate(decay):
    with pytest.raises(ValueError, match="decay"):
        average_for(scalar(), decay)


def test_legacy_resume():
    m = scalar()
    assert (
        average_for(m, 0.991, {"args": {}, "ema": [torch.zeros_like(m.weight)]}).shadow[0].item()
        == 0
    )
    with pytest.raises(ValueError, match="changed"):
        average_for(m, 0.99990, {"args": {}})
