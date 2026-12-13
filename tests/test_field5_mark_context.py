import numpy as np
import pytest
import torch

from neural_decoder.listen_field import OnlineCW
from neural_decoder.mark_context import MarkContext, parameters
from neural_decoder.train_field import make_model


@pytest.mark.parametrize("context", [0, 16])
def test_no_padding_or_future_leakage(context):
    torch.manual_seed(379)
    module = MarkContext(context)
    with torch.no_grad():
        module.readout[-1].weight.normal_(std=0.02)
    x = torch.randn(2, 67, 264, requires_grad=True)
    y = module(x, torch.tensor([31, 67]))
    torch.testing.assert_close(y[0, :31], module(x[:1, :31])[0])
    y[:, :18, :40].sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[0, 31:]) == 0
    assert torch.count_nonzero(x.grad[1, 18 + context :]) == 0
    assert x.grad[1, 17 + context].abs().sum() > 0
    state = None
    chunks = []
    for segment in x.detach().split([3, 2, 12, 1, 7, 42], dim=1):
        a, state = module.stream(segment, state)
        assert state[0].size(1) <= 32 and state[1].size(1) <= context
        chunks.append(a)
    assert sum(t.shape[1] for t in chunks) == x.size(1) - context
    rest, state = module.stream(x[:, :0], state, finish=True)
    assert state is None and rest.size(1) == context
    torch.testing.assert_close(torch.cat([*chunks, rest], 1), module(x))


@pytest.mark.parametrize("profile,rc", [("receiver-history", 0), ("receiver-aperture", 16)])
@torch.inference_mode()
def test_exact_transfer_and_final_drain(profile, rc):
    torch.set_num_threads(2)
    torch.manual_seed(411)
    orig = make_model("receiver-quiet").eval()
    model = make_model(profile, orig.state_dict()).eval()
    assert model.config.mel == orig.config.mel and model.receiver_band.reference == 2.75
    x = torch.randn(1, 103, 792) - 4
    torch.testing.assert_close(
        model.forward_features(x)[0], orig.forward_features(x)[0], rtol=0, atol=0
    )
    groups = parameters(model, 20)
    assert len({id(p) for g in groups for p in g["params"]}) == len(list(model.parameters()))
    assert set(groups[1]["params"]) == set(model.mark_context.parameters())
    model.mark_context.readout[-1].weight.normal_(std=0.08)
    for size in [5, 11, 16, 17, 66, 103]:
        expected = model.forward_features(x[:, :size])[0]
        state = model.init_streaming_state()
        chunks = []
        for part in x[:, :size].split(7, 1):
            y, state = model.forward_streaming(part, state)
            chunks.append(y)
        assert sum(len(y) for y in chunks) == max(0, (size - rc + 1) // 2)
        last = model.finish_future_context(state)
        if last is not None:
            chunks.append(last)
        assert model.finish_future_context(state) is None
        assert state["pos_offset"] == len(expected)
        torch.testing.assert_close(torch.cat(chunks), expected, atol=5e-5, rtol=3e-5)


@torch.inference_mode()
def test_buffer_receives_real_audio_once_with_online_receiver():
    torch.set_num_threads(2)
    torch.manual_seed(948)
    net = make_model("receiver-aperture").eval()
    net.mark_context.readout[-1].weight.normal_(std=0.18)
    x = np.random.default_rng(721).normal(size=13712).astype("f") * 0.05
    spans = []
    stream = OnlineCW(net, 120, 1, observe=spans.append)
    for start in range(0, len(x), 149):
        stream.feed(x[start : start + 149])
    stream.flush(tail_sec=0.0)
    assert stream.flush() == ""
    expected = net(torch.from_numpy(x)[None])[0].squeeze(1)
    torch.testing.assert_close(
        torch.from_numpy(np.concatenate(spans)), expected, atol=5e-5, rtol=4e-5
    )
