"""Exact level control history and compatible deployment."""

import math

import torch

from neural_decoder.level_control import LevelControlledReceiver
from neural_decoder.train_field import make_model


def test_power_level_order_and_silence():
    layer = LevelControlledReceiver()
    x = torch.zeros(2, 144, 792)
    # A full-scale 200-power tone and the same tone after 36 dB attenuation
    # both lie within the controller's 42 dB gain budget.
    x[:, 5:20, :] = 200.0
    x = x.add(1e-6).log()
    loud, quiet = x, x.clone()
    quiet[:, 5:20, :] = 200.0 * 10 ** (-36 / 10) + 1e-6
    quiet[:, 5:20, :] = quiet[:, 5:20, :].log()
    a, old = layer.control(loud)
    b, _ = layer.control(quiet)
    assert old.shape == (2, 63)
    assert torch.allclose(a[:, 5:20], b[:, 5:20], atol=1.0e-4)
    assert a[:, 20:].eq(torch.tensor(math.log(1e-6))).all()
    faint = torch.full_like(x, math.log(5e-4 + 1e-6))
    limited, _ = layer.control(faint)
    expected = math.log(5.0e-4 * 10**4.2 + 1e-6)
    torch.testing.assert_close(limited, torch.full_like(limited, expected))


def test_no_future_gain_or_chunk_boundary_effect():
    torch.manual_seed(391)
    layer = LevelControlledReceiver()
    x = torch.randn(2, 355, 792) - 4
    x[:, 209:] += 10
    y, state = layer(x)
    history = None
    outputs = []
    for chunk in x.split([1, 37, 130, 41, 63, 83], dim=1):
        z, history = layer(chunk, history)
        outputs.append(z)
    torch.testing.assert_close(torch.cat(outputs, 1), y, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(history, state)
    alternate = x.clone()
    alternate[:, 140:] += 15
    torch.testing.assert_close(layer(alternate)[0][:, :140], y[:, :140])


def test_level_control_preserves_parent_weights():
    parent = make_model("receiver")
    child = make_model("receiver-level", parent.state_dict())
    assert child.config.causal_level and not child.config.future_context_frames
    assert child.config.mel == parent.config.mel
    for a, b in zip(parent.parameters(), child.parameters(), strict=True):
        assert torch.equal(a, b)


def test_lower_control_uses_registered_power_and_preserves_loud_frames():
    model = make_model("receiver-quiet")
    assert model.config.causal_level and model.config.level_reference == 2.75
    assert model.receiver_band.reference == 2.75
    y = torch.full((1, 110, 792), 7.5)
    y[:, 60:] = 2.0
    expected = model.receiver_band.control(y)[0]
    assert torch.equal(expected, y)
    z = model.receiver_band.control(y[:, 60:])[0]
    torch.testing.assert_close(z, torch.full_like(z, 2.75))
