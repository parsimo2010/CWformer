"""Rate controls affect only training. Every learnable weight has exactly one owner."""

import pytest
import torch
from torch import nn

from neural_decoder.field5_rates import learning_groups, set_rate
from neural_decoder.train_field import make_model


def test_lower_groups_cover_existing_acoustic_receiver():
    model = make_model("receiver-quiet")
    low, high = learning_groups(model, 0.20)
    bottom, top = [set(map(id, group["params"])) for group in (low, high)]
    assert bottom.isdisjoint(top)
    assert bottom | top == set(map(id, model.parameters()))
    for layer in (model.receiver_band, model.carrier, model.subsampling, model.encoder.layers[5]):
        assert set(map(id, layer.parameters())) <= bottom
    for layer in (model.encoder.layers[6], model.encoder.layers[-1], model.ctc_head):
        assert set(map(id, layer.parameters())) <= top
    assert list(map(id, learning_groups(model, 1.0))) == list(map(id, model.parameters()))
    with pytest.raises(ValueError):
        learning_groups(model, -0.01)


def test_lower_groups_resume_rate_decay_and_zero():
    model = nn.Module()
    model.encoder = nn.Module()
    model.encoder.layers = nn.ModuleList(nn.Linear(1, 2) for _ in range(12))
    model.ctc_head = nn.Linear(2, 2)
    low, high = learning_groups(model, 0.0)
    first, last = low["params"][0], high["params"][-1]
    snapshot = [p.detach().clone() for p in (first, last)]
    opt = torch.optim.AdamW([low, high], lr=3e-4)
    set_rate(opt, 1e-3)
    (first.sum() + last.sum()).backward()
    opt.step()
    assert torch.equal(first, snapshot[0])
    assert not torch.equal(last, snapshot[1])
    new = torch.optim.AdamW(learning_groups(model, 0.0))
    new.load_state_dict(opt.state_dict())
    set_rate(new, 0.00004)
    assert [g["lr"] for g in new.param_groups] == [0, 0.00004]
