import hashlib
import wave
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder import survey_context as ctx


def fixture(tmp_path, monkeypatch):
    raw = np.arange(1, 25001, dtype="<i2").tobytes()
    name = hashlib.sha256(b"8000/2/" + raw).hexdigest()
    folder = tmp_path / "blind" / "audio"
    folder.mkdir(parents=True)
    with wave.open(str(folder / (name + ".wav")), "wb") as f:
        f.setparams((1, 2, 8000, 25000, "NONE", "not compressed"))
        f.writeframes(raw)
    start, end = 10041, 22200
    segment = raw[2 * start : 2 * end]
    c = SimpleNamespace(
        id="cut",
        capture="station",
        start=start,
        end=end,
        frames=end - start,
        split="train",
        rate=8000,
        sha=hashlib.sha256(segment).hexdigest(),
    )
    ch = dict(bounds_48k=(0, 150000), survey="primary", review_id=name)
    monkeypatch.setattr(ctx, "sources", lambda: {})
    monkeypatch.setattr(ctx, "records", lambda *_: [(c, ch)])
    bank = SimpleNamespace(read=lambda *_: np.frombuffer(segment, "<i2").astype("f") / 32768)
    survey = SimpleNamespace(
        rows=[(folder, c, [1, 5, 5, 1, 7, 1])], identity="only-training", bank=bank
    )
    return survey, c, ch


def test_context_and_silence_supervise_identical_samples(tmp_path, monkeypatch):
    survey, c, _ = fixture(tmp_path, monkeypatch)
    out = tmp_path / "bank"
    ctx.build(survey, [tmp_path], out)
    bank = ctx.ContextBank(out, survey)
    seen = []

    def front(x, sr, field):
        assert sr == 8000 and not field
        seen.append(x.copy())
        return x[::80]

    u = Counter()
    a, b = [bank.draw(0, front, np.random.default_rng(88), u, history=h) for h in [True, False]]
    assert a[1:] == b[1:] and a[1] == (5, 5, 1, 7) and not a[-1]
    n = u["history_samples"]
    assert 4000 <= n <= c.start and n % 160 == 0
    assert a[2] == (n // 160 + 9, (n + c.frames + 159) // 160 + 9)
    np.testing.assert_array_equal(seen[0][n : n + c.frames], survey.bank.read(0, c))
    np.testing.assert_array_equal(seen[0][n : n + c.frames], seen[1][n : n + c.frames])
    assert seen[0][0] * 32768 == c.start - n + 1
    assert seen[0][n + c.frames] * 32768 == c.end + 1
    assert not seen[1][:n].any() and not seen[1][n + c.frames :].any()
    assert u["history_keyed"] == 6 and u["history_examples"] == 2


def test_bank_and_receiver_are_bound_to_the_training_inventory(tmp_path, monkeypatch):
    survey, c, ch = fixture(tmp_path, monkeypatch)
    out = tmp_path / "bank"
    c.split = "valid"
    with pytest.raises(ValueError, match="Unregistered"):
        ctx.build(survey, [tmp_path], out)
    c.split = "train"
    c.sha = "wrong"
    with pytest.raises(ValueError, match="differs"):
        ctx.build(survey, [tmp_path], out)
    assert not (out / "index.json").exists()
    c.sha = hashlib.sha256((survey.bank.read(0, c) * 32768).astype("<i2").tobytes()).hexdigest()
    ctx.build(survey, [tmp_path], out)
    with (out / "context.s16").open("r+b") as f:
        f.write(b"bad")
    with pytest.raises(ValueError, match="context"):
        ctx.ContextBank(out, survey)
    with pytest.raises(ValueError, match="folder"):
        ctx.open_window("../outside", ch["review_id"], 25000, [tmp_path])
    with pytest.raises(ValueError, match="clock"):
        ctx.open_window("primary", ch["review_id"], 24000, [tmp_path])
