import torch

from neural_decoder.conformer import ConformerConfig
from neural_decoder.cwformer import CWFormer, CWFormerConfig
from neural_decoder.future_context import FutureContext


def test_future_attention_respects_eof_and_padded_batch_gradients():
    torch.manual_seed(1)
    layer = FutureContext(24, 8)
    with torch.no_grad():
        layer.output.weight.normal_(std=0.05)
    x = torch.randn(2, 17, 24, requires_grad=True)
    result = layer(x, torch.tensor([3, 17]))
    torch.testing.assert_close(result[0, :3], layer(x[:1, :3])[0])
    result[0, :3].sum().backward()
    assert torch.isfinite(x.grad).all()
    assert torch.count_nonzero(x.grad[0, 3:]) == 0


@torch.inference_mode()
def test_bounded_head_streaming_matches_offline_with_final_drain():
    torch.manual_seed(7)
    cfg = CWFormerConfig(
        conformer=ConformerConfig(
            d_model=32, d_ff=64, n_heads=4, n_layers=1, conv_kernel=7, max_cache_len=24
        ),
        subsample_channels=16,
        future_context_frames=8,
    )
    model = CWFormer(cfg).eval()
    model.future_context.output.weight.normal_(std=0.08)
    mel = torch.randn(1, 103, cfg.mel.n_mels)
    expected, _ = model.forward_features(mel)
    state = model.init_streaming_state()
    parts = []
    for chunk in mel.split([1, 9, 4, 27, 1, 5, 56], dim=1):
        out, state = model.forward_streaming(chunk, state)
        parts.append(out)
        assert state["pending_encoder"].shape[1] <= 8
    assert parts[0].shape[0] == 0
    assert sum(len(p) for p in parts) == len(expected) - 8
    parts.append(model.finish_future_context(state))
    assert model.finish_future_context(state) is None
    torch.testing.assert_close(torch.cat(parts), expected, atol=2e-5, rtol=2e-5)
