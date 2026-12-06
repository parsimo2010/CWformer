import io

import numpy as np
import torch

from neural_decoder.carrier_encoder import CarrierEncoder
from neural_decoder.field_replay import aggregate, score_case
from neural_decoder.greedy_receiver import Replay, receive
from neural_decoder.mark_targets import word_gap_loss
from neural_decoder.sender_timing import empirical_elements


def test_receiver_waits_for_last_sample_and_times_after_delivery(monkeypatch):
    from neural_decoder import greedy_receiver as rx
    from types import SimpleNamespace

    clock = [0.]
    monkeypatch.setattr(rx.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(rx.time, "sleep", lambda s: clock.__setitem__(0, clock[0]+s))

    class FakeDecoder:
        def __init__(self, model, ms, *, beam, seeded_crop):
            assert ms == 120 and beam == 1 and not seeded_crop
            self.cfg = SimpleNamespace(sample_rate=1000)

        def feed(self, block):
            return "A" if len(block) else ""

        def flush(self):
            return "B"

    class Sink(io.StringIO):
        def flush(self):
            clock[0] += .006

    monkeypatch.setattr(rx, "OnlineCW", FakeDecoder)
    blocks = iter([np.zeros(120), np.zeros(37), np.empty(0)])
    replay = receive(None, lambda _: next(blocks), 1000, Sink(), paced=True, record=True)
    assert replay.frames == 157
    np.testing.assert_allclose([e["wall_s"] for e in replay.events], [.126,.163,.169])
    assert [e["eof"] for e in replay.events] == [False,False,True]


def test_ledger_separates_edits_spaces_prosigns_eof_and_short_handoffs():
    case = dict(id="case", source="capture", start=10., text="A <BT>B Z",
                characters=[dict(symbol=s,end=t) for s,t in zip(["A","<BT>","B","Z"],[10.1,10.2,10.3,10.4])],
                handoffs=[2])
    replay = Replay(events=[dict(text="A =", wall_s=.5,eof=False),dict(text=" Z",wall_s=.65,eof=True)],
                    seconds=.64,elapsed=.65)
    row = score_case(case, replay)
    assert (row["edits"],row["characters"]) == (1,9)
    assert row["handoffs"] == [dict(index=2, expected=["B","Z"], edits=1, prefix_length=2,exact=False)]
    report = aggregate([row],True)
    assert report["statuses"] == dict(timed=2,deletion=1,eof_only=1)
    np.testing.assert_allclose(report["latency_ms_p50_p95_p99"], [350,395,399])


def test_timing_context_matches_full_history_after_learning():
    torch.manual_seed(42)
    carrier = CarrierEncoder(12, timing=True).eval()
    torch.nn.init.normal_(carrier.timing[-1].weight)
    x = torch.randn(1,421,264)
    with torch.inference_mode():
        full = carrier(x)[0]
        chunks, state = [], None
        for block in x.split(37,1):
            y, _, _, state = carrier(block,state)
            chunks.append(y)
    torch.testing.assert_close(full,torch.cat(chunks,1), atol=1e-5,rtol=1e-5)


def test_empirical_timings_preserve_spelling_and_source_gap_kinds():
    style = {".":[1.1],"-":[2.5],"element":[.9],"letter":[3.1],"word":[5.3]}
    result = empirical_elements("TT AS", 1., style, np.random.default_rng(41))
    assert result[:4] == [(True,2.5),(False,3.1),(True,2.5),(False,5.3)]
    assert [d for on,d in result[4:] if on] == [1.1,2.5,1.1,1.1,1.1]
    assert all(d==.9 for on,d in result[4:] if not on)


def test_word_gap_auxiliary_uses_only_valid_frames():
    p = torch.tensor([.2,.8,.95],requires_grad=True)
    logits = torch.stack(((1-p).log(),p.log()),1).unsqueeze(1)
    loss = word_gap_loss(logits,[2],[(0,0,2,1),(0,0,0,0)])
    torch.testing.assert_close(loss,-torch.tensor(.8).log())
    loss.backward()
    assert p.grad[2] == 0 and p.grad[0]>0 and p.grad[1]<0
