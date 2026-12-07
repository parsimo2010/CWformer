import io
import pathlib
from itertools import product
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from neural_decoder.carrier_encoder import CarrierEncoder
from neural_decoder.checkpoint_io import load_checkpoint, portable_args
from neural_decoder.conformer import ConformerConfig, ConformerEncoder
from neural_decoder.field_replay import aggregate, native_end, score_case
from neural_decoder.greedy_alignment import forced_path, greedy_margin
from neural_decoder.greedy_receiver import Replay, receive
from neural_decoder.mark_targets import word_gap_loss
from neural_decoder.sender_timing import empirical_elements


def test_read_training_path_list_from_a_posix_checkpoint(tmp_path):
    class OldTrainingPath:
        def __reduce__(self):
            return pathlib.PosixPath, ("runs", "new-40m", "train")

    checkpoint = tmp_path / "model.pt"
    torch.save({"step": 300, "args": {"session_labels": [OldTrainingPath()]}, "weight": torch.ones(1)}, checkpoint)
    loaded = load_checkpoint(checkpoint, mmap=True)
    assert loaded["args"] == {"session_labels": ["runs/new-40m/train"]}
    assert torch.equal(loaded["weight"], torch.ones(1))
    assert portable_args({"session_labels": [tmp_path]})["session_labels"] == [str(tmp_path)]


def test_resampled_review_can_round_up_only_unkeyed_eof_padding():
    info = SimpleNamespace(samplerate=44100, frames=6191104)
    case = {"id": "eof", "start": 138.1, "end": 140.38788, "characters": [{"end": 140.331}]}
    assert native_end(case, info) == (info.frames / info.samplerate, 2)
    assert native_end({**case, "end": None}, info) == (None, 0)
    with pytest.raises(ValueError):
        native_end({**case, "end": case["end"] + 0.002}, info)
    with pytest.raises(ValueError):
        native_end({**case, "characters": [{"end": case["end"]}]}, info)


@pytest.mark.parametrize("startup_ms", [0, 160])
def test_receiver_waits_for_last_sample_and_times_after_delivery(monkeypatch, startup_ms):
    from neural_decoder import greedy_receiver as rx

    clock = [0.0]
    monkeypatch.setattr(rx.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(rx.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))

    class FakeDecoder:
        def __init__(self, model, ms, *, beam, seeded_crop):
            assert ms == 120 and beam == 1 and seeded_crop == (startup_ms == 160)
            self.cfg = SimpleNamespace(sample_rate=1000)

        def feed(self, block):
            return "A" if len(block) else ""

        def flush(self):
            return "B"

    class Sink(io.StringIO):
        def flush(self):
            clock[0] += 0.006

    monkeypatch.setattr(rx, "OnlineCW", FakeDecoder)
    blocks = iter([np.zeros(120), np.zeros(37), np.empty(0)])
    model = SimpleNamespace(decoder_defaults={"startup_silence_ms": startup_ms})
    replay = receive(model, lambda _: next(blocks), 1000, Sink(), paced=True, record=True)
    assert replay.frames == 157
    np.testing.assert_allclose([e["wall_s"] for e in replay.events], [0.126, 0.163, 0.169])
    assert [e["eof"] for e in replay.events] == [False, False, True]


def test_ledger_separates_edits_spaces_prosigns_eof_and_short_handoffs():
    case = {
        "id": "case",
        "source": "capture",
        "start": 10.0,
        "text": "A <BT>B Z",
        "characters": [
            {"symbol": s, "end": t} for s, t in zip(["A", "<BT>", "B", "Z"], [10.1, 10.2, 10.3, 10.4])
        ],
        "handoffs": [2],
    }
    replay = Replay(
        events=[
            {"text": "A =", "wall_s": 0.5, "received_frames": 480, "eof": False},
            {"text": " Z", "wall_s": 0.65, "received_frames": 640, "eof": True},
        ],
        frames=640,
        seconds=0.64,
        elapsed=0.65,
    )
    row = score_case(case, replay)
    assert (row["edits"], row["characters"]) == (1, 9)
    assert row["handoffs"] == [
        {"index": 2, "expected": ["B", "Z"], "edits": 1, "prefix_length": 2, "exact": False}
    ]
    report = aggregate([row], True)
    assert report["statuses"] == {"timed": 2, "deletion": 1, "eof_only": 1}
    np.testing.assert_allclose(report["latency_ms_p50_p95_p99"], [350, 395, 399])


def test_timing_context_matches_full_history_after_learning():
    torch.manual_seed(42)
    carrier = CarrierEncoder(12, timing=True).eval()
    torch.nn.init.normal_(carrier.timing[-1].weight)
    x = torch.randn(1, 421, 264)
    with torch.inference_mode():
        full = carrier(x)[0]
        chunks, state = [], None
        for block in x.split(37, 1):
            y, _, _, state = carrier(block, state)
            chunks.append(y)
    torch.testing.assert_close(full, torch.cat(chunks, 1), atol=1e-5, rtol=1e-5)


def test_indistinguishable_repeats_follow_audio_time_without_a_latency_cutoff():
    case = {
        "id": "r",
        "source": "capture",
        "start": 0.0,
        "text": "EE",
        "characters": [
            {"symbol": "E", "start": 0.1, "end": 0.2},
            {"symbol": "E", "start": 1.6, "end": 1.7},
        ],
    }
    replay = Replay(
        events=[{"text": "E", "wall_s": 1.15, "received_frames": 250, "eof": False}],
        frames=2000,
        seconds=2.0,
        elapsed=2.0,
    )
    row = score_case(case, replay)
    assert row["edits"] == 1
    assert [m["status"] for m in row["ledger"]] == ["timed", "deletion"]
    np.testing.assert_allclose(row["ledger"][0]["latency_ms"], 950.0)


def test_intermediate_ctc_feedback_uses_only_available_audio():
    cfg = ConformerConfig(d_model=16, n_heads=2, d_ff=24, conv_kernel=5, n_layers=4, dropout=0.0)
    encoder = ConformerEncoder(cfg, intermediate_classes=7).eval()
    with torch.inference_mode():
        torch.nn.init.normal_(encoder.mid_feedback.weight, std=0.2)
        signal = torch.randn(1, 36, 16)
        whole = encoder(signal)[0]
        kv = [(torch.empty(1, 2, 0, 8), torch.empty(1, 2, 0, 8)) for _ in encoder.layers]
        conv = [torch.zeros(1, 16, 4) for _ in encoder.layers]
        chunks = []
        offset = 0
        for part in signal.split(7, 1):
            output, kv, conv = encoder(part, kv, conv, offset)
            chunks.append(output)
            offset += part.size(1)
        torch.testing.assert_close(whole, torch.cat(chunks, 1), atol=1e-5, rtol=1e-5)


def test_empirical_timings_preserve_spelling_and_source_gap_kinds():
    style = {".": [1.1], "-": [2.5], "element": [0.9], "letter": [3.1], "word": [5.3]}
    result = empirical_elements("TT AS", 1.0, style, np.random.default_rng(41))
    assert result[:4] == [(True, 2.5), (False, 3.1), (True, 2.5), (False, 5.3)]
    assert [d for on, d in result[4:] if on] == [1.1, 2.5, 1.1, 1.1, 1.1]
    assert all(d == 0.9 for on, d in result[4:] if not on)


def test_word_gap_auxiliary_uses_only_valid_frames():
    p = torch.tensor([0.2, 0.8, 0.95], requires_grad=True)
    logits = torch.stack(((1 - p).log(), p.log()), 1).unsqueeze(1)
    loss = word_gap_loss(logits, [2], [(0, 0, 2, 1), (0, 0, 0, 0)])
    torch.testing.assert_close(loss, -torch.tensor(0.8).log())
    loss.backward()
    assert p.grad[2] == 0 and p.grad[0] > 0 and p.grad[1] < 0


def test_forced_ctc_margin_respects_blank_between_repeated_symbols():
    scores = np.random.default_rng(21).normal(size=(5, 3)).astype("float32")
    ref = [1, 1, 2]
    path = forced_path(scores, ref)

    def collapse(p):
        return [v for i, v in enumerate(p) if v and (i == 0 or p[i - 1] != v)]

    legal = [p for p in product(range(3), repeat=5) if collapse(p) == ref]
    assert collapse(path) == ref
    np.testing.assert_allclose(
        scores[np.arange(5), path].sum(), max(scores[np.arange(5), p].sum() for p in legal)
    )
    logp = torch.tensor(scores[:, None, :], requires_grad=True)
    loss = greedy_margin(logp, [(None, ref, "")], [5])
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(logp.grad).all()
