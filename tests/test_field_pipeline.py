import json

import numpy as np
import pytest
import torch

import vocab
from neural_decoder.conformer import ConformerConfig, ConvolutionModule
from neural_decoder.cwformer import CWFormer, CWFormerConfig
from neural_decoder.field_data import (Features, StreamingResampler, TEST_CAPTURE, catalog,
                                       encode_reference, mel_config, resample)
from neural_decoder.listen_field import GreedyCTC, PrefixCTC
from neural_decoder.field_teacher import Teacher
from neural_decoder.rope import RotaryEmbedding
from neural_decoder.train_field import frame_bucket, pack, replay


torch.set_num_threads(1)


def test_literal_prosigns_and_spaces():
    assert encode_reference("AR <AR> = &  EE-") == [
        1, vocab.char_to_idx["A"], vocab.char_to_idx["R"], 1, vocab.char_to_idx["+"], 1,
        vocab.char_to_idx["="], 1, vocab.char_to_idx["&"], 1, vocab.char_to_idx["E"],
        vocab.char_to_idx["E"], 52, 1]
    with pytest.raises(ValueError):
        encode_reference("A@B")


def test_capture_and_pcm_isolation(tmp_path):
    def r(name, time, capture, sha, repeat):
        return dict(id=name, file=name, usage="development", recorded_utc=time, sha256=name, sample_rate=8000,
                    channel=dict(capture_file=capture, capture_sha256=sha),
                    clips=[dict(id=name, start_frame=0, end_frame=8000, pcm_sha256=repeat, text="EE")])
    p = tmp_path / "catalog.json"
    p.write_text(json.dumps({"recordings": [
        r("valid-a", "2026-12-05T23:59:01", "x", "x", "1"),
        r("valid-b", "2026-12-06T00:00:01", "x", "x", "2"),
        r("test", "2026-12-06T17:55:00", TEST_CAPTURE, "y", "3"),
        r("copy", "2026-11-29T00:00:00", "z", "z", "3"),
        r("train", "2026-11-29T00:00:00", "z", "z", "4"),
    ]}))
    clips, stats = catalog(p)
    assert {c.id: c.split for c in clips} == {"valid-a": "valid", "valid-b": "valid", "test": "test", "train": "train"}
    assert stats["dropped_cross_split_duplicates"] == ["copy"]


@pytest.mark.parametrize("profile", ["warm", "compact"])
def test_batch_stream_parity_for_tiny_and_uneven_chunks(profile):
    torch.manual_seed(11)
    cfg = mel_config(profile)
    model = CWFormer(CWFormerConfig(mel=cfg, subsample_channels=8, num_classes=53,
                    conformer=ConformerConfig(d_model=16, n_heads=2, n_layers=2, d_ff=24,
                                               conv_kernel=7, max_cache_len=5))).eval()
    wave = np.random.default_rng(11).normal(0, .15, cfg.hop_length * 74 + 11).astype(np.float32)
    x = torch.from_numpy(wave)[None, :]
    signal = np.pad(wave, (0, cfg.n_fft // 2))
    with torch.inference_mode():
        native, _ = model.mel_frontend(x)
        cpu = Features(cfg)(wave, cfg.sample_rate, field=False)
        np.testing.assert_allclose(cpu, native[0].numpy(), atol=2e-4, rtol=1e-4)
        full, _ = model(x)
        state = model.init_streaming_state()
        stft, ys, pos = None, [], 0
        sizes = (11, 79, 173, 1, 87, 48, 725, 30)
        while pos < len(signal):
            size = sizes[len(ys) % len(sizes)]
            f, stft = model.mel_frontend.compute_streaming(torch.from_numpy(signal[pos:pos+size])[None], stft)
            logp, state = model.forward_streaming(f, state)
            ys.append(logp)
            pos += size
        torch.testing.assert_close(full, torch.cat(ys), atol=2e-4, rtol=1e-4)
        assert all(k.shape[2] <= 5 for k, _ in state["kv_caches"])


@pytest.mark.parametrize("decoder", [GreedyCTC, lambda: PrefixCTC(5, 12)])
def test_ctc_preserves_repeats_across_chunks(decoder):
    ids = [0, 5, 5, 0, 5, 1, 1, 2, 0]
    p = np.full((len(ids), 8), -20.0)
    p[np.arange(len(ids)), ids] = 0.0
    d = decoder()
    out = d.feed(p[:2]) + d.feed(p[2:4]) + d.feed(p[4:]) + d.flush()
    assert out == [5, 5, 1, 2]


def test_ctc_unalignable_target_is_not_silently_dropped():
    with pytest.raises(ValueError, match="cannot fit"):
        pack([(np.zeros((3, 5)), [5, 5], "EE")])


def test_fixed_pad_and_long_rope():
    ft, lengths, _, _ = pack([(np.zeros((153, 5)), [5], "E")], pad_to=frame_bucket(153, 4000))
    assert ft.shape == (1, 160, 5) and lengths == [77]
    rope = RotaryEmbedding(8, max_len=4)
    reference = RotaryEmbedding(8, max_len=128)
    x = torch.rand(1, 1, 7, 8)
    actual, _ = rope(x, x, offset=63)
    expected, _ = reference(x, x, offset=63)
    torch.testing.assert_close(actual, expected)
    rope(x, x, offset=2_000_000)
    assert rope.cos.shape[0] == 4


@pytest.mark.parametrize("rates", [(48000, 16000), (44100, 8000), (8000, 16000), (8000, 8000)])
def test_streaming_resample_matches_whole_input(rates):
    source, target = rates
    wave = np.random.default_rng(13).normal(0, .2, 3077).astype(np.float32)
    f = StreamingResampler(source, target)
    out = [f.feed(x) for x in np.array_split(wave, 193)]
    out.append(f.feed(np.empty(0, np.float32), final=True))
    np.testing.assert_allclose(np.concatenate(out), resample(wave, source, target), atol=4e-7, rtol=4e-6)


def test_convolution_layout_has_same_values_and_gradients():
    layer = ConvolutionModule(16, conv_kernel=7, dropout=0).eval()
    x = torch.randn(2, 21, 16, requires_grad=True)
    state = torch.randn(2, 16, 6)
    expected, expected_state = layer(x, state)
    grad, = torch.autograd.grad(expected.square().sum(), (x,))
    layer.depthwise_nhwc = True
    actual, actual_state = layer(x, state)
    grad2, = torch.autograd.grad(actual.square().sum(), (x,))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual_state, expected_state)
    torch.testing.assert_close(grad, grad2)


@pytest.mark.parametrize("profile", ["warm", "compact"])
def test_replay_is_deterministic(profile):
    a, ta, txt = replay(716, profile, hard=True)
    b, tb, txtb = replay(716, profile, hard=True)
    assert ta == tb and txt == txtb
    np.testing.assert_array_equal(a, b)


def test_replay_short_budget_never_truncates():
    for seed in range(12):
        features, target, text = replay(seed, "warm", hard=True, max_duration=4.6)
        assert len(features) <= 461
        assert bool(target) == bool(text)
        pack([(features, target, text)])


def test_teacher_grid_has_no_padding_or_skipped_labels(tmp_path):
    (tmp_path / "teacher.json").write_text(json.dumps({"catalog": "hash", "grid_ms": 20,
        "spans": {"a": [0, 2, 1.0], "wrong": [0, 2, 0.0]}}))
    np.save(tmp_path / "teacher.npy", np.array([[1., 0, 0], [0, 1., 0]], dtype=np.float16))
    t = Teacher(tmp_path, "hash")
    probs, weight = t.batch(["a", None, "wrong"], [4, 4, 3], 6, 3)
    assert weight[:4, 0].tolist() == pytest.approx([.2,.2,5.2,5.2])
    assert weight[:, 1:].sum() == weight[4:, 0].sum() == 0
    assert probs[:4, 0].argmax(-1).tolist() == [0, 0, 1, 1]
