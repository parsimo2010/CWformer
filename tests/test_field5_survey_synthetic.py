from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.field_data import encode_reference
from neural_decoder.sender_timing import CODES
from neural_decoder.survey_rhythm import faster_or_slower, rhythm
from neural_decoder.survey_synthetic import recorded_sender


def donor(split="train"):
    clip = SimpleNamespace(id="test0", split=split, sha="abc", wpm=12, frames=32000, text="AI E")
    evidence = dict(
        id=clip.id,
        pcm_sha256=clip.sha,
        guide=dict(
            relative=True,
            edges=[
                [(0.1, 0.2, "."), (0.3, 0.6, "-")],
                [(0.9, 1.0, "."), (1.1, 1.2, ".")],
                [(1.9, 2.0, ".")],
            ],
        ),
    )
    return clip, evidence


def test_keep_sender_mark_and_gap_ratios():
    result = rhythm(*donor())
    assert set(result) == {".", "-", "word", "letter", "element"}
    for k, v in {
        ".": [1, 1, 1, 1],
        "-": [3],
        "element": [1, 1],
        "word": [7],
        "letter": [3],
    }.items():
        assert result[k] == pytest.approx(v)
    for split in ["valid", "test", "guard"]:
        with pytest.raises(ValueError):
            rhythm(*donor(split))
    c, r = donor()
    r["guide"]["edges"][1][0] = (0.55, 0.75, ".")
    with pytest.raises(ValueError):
        rhythm(c, r)


def test_low_and_high_speed_donors():
    rng = np.random.default_rng(3847)
    speeds = np.array([faster_or_slower(rng, 27) for _ in range(1000)])
    assert 4.8 <= min(speeds) < 5.5
    assert 70 < max(speeds) <= 72
    assert 24 < np.median(speeds) < 31


def test_signal_challenges_match_known_clock():
    class Fake:
        def example(self, rng):
            return 29.5, rhythm(*donor())

    checks = set()
    noise = np.random.default_rng(482).standard_normal(61000).astype("f")
    for seed in range(40):
        x, label, m = recorded_sender(seed, noise_bank=[noise], timings=Fake())
        assert len(x) == 53520
        assert len(m["keys"]) == sum(y != 1 for y in encode_reference(label, extended=True))
        assert np.isfinite(x).all()
        assert 20 * np.log10(np.max(abs(x))) == pytest.approx(m["peak_dbfs"], abs=1e-4)
        assert label == "".join(
            (" " if k["word_before"] else "") + k["symbol"] for k in m["keys"]
        )
        previous = 0
        for k in m["keys"]:
            assert "".join(q[-1] for q in k["marks"]) == CODES[k["symbol"].strip("<>")]
            for a, b, _ in k["marks"]:
                assert previous < a < b < len(x)
                previous = b
        checks.update(k for k in ["qrm", "selective", "hand", "fading"] if m[k])
        if m["snr_db"] < 0:
            checks.add("weak")
        if m["noise_index"] == 0:
            checks.add("recorded")
    assert checks == {"qrm", "selective", "hand", "fading", "recorded", "weak"}
    y, copy, info = recorded_sender(seed, noise_bank=[noise], timings=Fake())
    np.testing.assert_array_equal(x, y)
    assert copy == label and info == m
