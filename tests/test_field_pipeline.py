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


@pytest.mark.parametrize("profile", ["warm", "compact", "dual", "fine", "loop", "keytrack", "keycode", "context", "pcen"])
def test_batch_stream_parity_for_tiny_and_uneven_chunks(profile):
    torch.manual_seed(11)
    cfg = mel_config(profile)
    model = CWFormer(CWFormerConfig(mel=cfg, subsample_channels=8, num_classes=65 if profile in ("keycode", "context", "pcen") else 53,
                    spelling_head=profile in ("keycode", "context", "pcen"), channel_normalization=profile == "pcen",
                    conformer=ConformerConfig(d_model=16, n_heads=2, n_layers=2, d_ff=24,
                                               conv_kernel=7, max_cache_len=5, repeat_last=profile == "loop"))).eval()
    if model.carrier is not None:
        torch.nn.init.normal_(model.carrier.out.weight, std=.03)
    if profile == "pcen":
        torch.nn.init.normal_(model.carrier.pcen.projection.weight, std=.05)
    if model.lookahead is not None:
        torch.nn.init.normal_(model.lookahead.value.weight, std=.03)
    wave = np.random.default_rng(11).normal(0, .15, cfg.hop_length * (540 if profile in ("loop", "keytrack", "keycode", "pcen") else 74) + 11).astype(np.float32)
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


def test_tempo_changes_duration_preserving_tuned_tone():
    from neural_decoder.hybrid_audio import carrier, change_tempo
    t = np.arange(16000) / 8000
    audio = (.3 * np.sin(2 * np.pi * 703 * t)).astype(np.float32)
    for speed in (.78, 1.27):
        warped = change_tempo(audio, speed, 8000)
        assert len(warped) == round(len(audio) / speed)
        assert abs(carrier(warped, 8000) - 703) < 8
        assert warped.std() > .18


def test_fusion_preserves_prosigns_boundaries_and_unsupported_copy():
    from neural_decoder.fusion import fuse, alternatives
    ids = encode_reference("EE <BT> K")
    path = [item for t in ids for item in (0, t, t, 0)]
    logp = np.full((len(path), 53), -12., np.float32)
    logp[np.arange(len(path)), path] = 0.
    assert fuse(alternatives(logp, "EE = K"), 7) == "EE <BT> K"
    assert fuse(alternatives(logp, "EE = @"), 7) == "EE <BT> @"


def test_extended_patterns_and_mark_ctc():
    from neural_decoder.element_loss import element_target
    from neural_decoder.field_data import decode_token
    ids = encode_reference("SN <SN> @", extended=True)
    assert "".join(decode_token(i) for i in ids).strip() == "SN <SN> @"
    assert element_target(encode_reference("E T")) == [1, 4, 2]


def test_weak_replay_budget_and_seed():
    from neural_decoder.weak_signal import waveform
    a, text, meta = waveform(12, 3.35, regime="combined", extended=True)
    b, _, _ = waveform(12, 3.35, regime="combined", extended=True)
    assert text.strip() and len(a) <= 3.35 * 8000
    assert -2 <= meta["snr_db"] <= 8
    np.testing.assert_array_equal(a, b)


def test_key_supervision_matches_padding_and_dot_locations():
    from neural_decoder.weak_signal import waveform
    from neural_decoder.carrier_encoder import supervision
    wave, _, meta = waveform(321, 6., alignment=True)
    marks, hz = meta["alignment"]
    assert len(marks) == len(wave)//80 + 1
    assert not marks[:18].any() and not marks[-30:].any() and marks.any()
    key = torch.zeros(1, len(marks), requires_grad=True)
    pitch = torch.zeros(1, len(marks), 112, requires_grad=True)
    loss = supervision(key, pitch, [(marks, hz)])
    loss.backward()
    assert torch.all(key.grad[0, marks] < 0) and torch.all(key.grad[0, ~marks] > 0)
    assert pitch.grad[0, ~marks].abs().max() == 0

def test_spelling_head_normalization_and_gradients():
    from neural_decoder.morse_head import MorseHead
    m = MorseHead(16, 65)
    x = torch.randn(2, 9, 16, requires_grad=True)
    logp = m(x)
    torch.testing.assert_close(logp.logsumexp(-1), torch.zeros(2,9), atol=1e-6, rtol=1e-6)
    target = encode_reference("E@", extended=True)
    torch.nn.functional.ctc_loss(logp.transpose(0,1), torch.tensor(target*2), [9,9], [4,4]).backward()
    assert m.spelling.predict[-1].weight.grad.abs().sum() > 0 and x.grad.isfinite().all()


def test_retimed_marks_preserve_carrier():
    from neural_decoder.hybrid_audio import carrier
    from neural_decoder.retime_marks import retime_marks
    t = np.arange(8000) / 8000
    gate = ((t > .1) & (t < .16)) | ((t > .24) & (t < .42))
    rng = np.random.default_rng(42)
    x = (gate*np.sin(2*np.pi*703*t) + .015*rng.normal(size=len(t))).astype(np.float32)
    warp = retime_marks(x,8000,{"pitch":703, "edges_ms":[[100,160],[240,420]]}, 1.5,rng)
    assert abs(carrier(warp,8000)-703)<10 and .55 < len(warp)/len(x) < .85


def test_expected_cer_backpropagates_on_acoustic_choices():
    from neural_decoder.sequence_risk import expected_cer
    logits = torch.zeros(12, 1, 53, requires_grad=True)
    rows = [(None, encode_reference("A"), "A")]
    loss = expected_cer(logits.log_softmax(-1), rows, [12], np.random.default_rng(15))
    loss.backward()
    assert loss.item() >= 0 and logits.grad.isfinite().all() and logits.grad.abs().sum() > 0


def test_neural_prior_survives_ctc_commit_and_chunk_boundaries():
    history = []
    def prior(context):
        history.append(context)
        return np.zeros(6)
    d = PrefixCTC(3, 2, prior, .35)
    p = np.full((14, 6), -20.)
    p[np.arange(len(p)), [1,1,0,2,2,0,3,0,4,0,2,0,5,0]] = 0
    out = d.feed(p[:7]) + d.feed(p[7:]) + d.flush()
    assert out == [1,2,3,4,2,5] and max(map(len,history)) >= 4


def test_acoustic_ensemble_matches_independent_members_and_streams():
    from neural_decoder.acoustic_ensemble import AcousticEnsemble
    torch.manual_seed(248)
    encoder = ConformerConfig(d_model=16, d_ff=24, n_heads=2, n_layers=2, conv_kernel=7, max_cache_len=5)
    nets = [CWFormer(CWFormerConfig(mel=mel_config(p), conformer=encoder, subsample_channels=4, num_classes=n))
            for p, n in (("dual", 53), ("context", 65))]
    model = AcousticEnsemble(nets, .3).eval()
    wave = torch.randn(1, 5230)
    with torch.inference_mode():
        f, _ = model.mel_frontend(wave)
        full, _ = model.forward_features(f)
        first = torch.nn.functional.pad(nets[0](wave)[0].exp(), (0, 12))
        second = nets[1](wave)[0].exp()
        torch.testing.assert_close(full.exp(), .7 * first + .3 * second)
        state = model.init_streaming_state()
        chunks = []
        for block in f.split(7, dim=1):
            out, state = model.forward_streaming(block, state)
            chunks.append(out)
        torch.testing.assert_close(full, torch.cat(chunks), atol=1e-4, rtol=1e-4)


def test_handoff_error_assignment_and_receiver_recovery():
    from neural_decoder.handoff_eval import error_positions, recovery_counts
    assert error_positions(list("ABCDEF"), list("ABCXEF")).tolist() == [0,0,0,1,0,0]
    assert error_positions(list("ABCDEF"), list("ABCXDEF")).tolist() == [0,0,0,1,0,0]
    turns = [dict(text=x) for x in ("ABC", "DEF", "GHJ")]
    assert recovery_counts(turns, "ABC J") == dict(no_matching_symbol=1, leading_unmatched_symbols=5)
