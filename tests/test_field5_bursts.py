from collections import Counter

import numpy as np

from neural_decoder.field5_audio import SR
from neural_decoder.field_data import encode_reference
from neural_decoder.sender_timing import CODES
from neural_decoder.survey_bursts import burst_sender


class Donors:
    def example(self, rng):
        return float(rng.choice([5, 23, 78])), {
            ".": [0.88, 1.15],
            "-": [3.23, 3.06, 2.51],
            "word": [6.8, 7.3],
            "letter": [3.2, 2.98],
        }


def test_variable_length_complete_keys():
    donors = Donors()
    seen = Counter()
    for seed in range(96):
        pcm, text, m = burst_sender(seed, timings=donors)
        assert pcm.dtype == np.float32 and 0 < np.max(np.abs(pcm)) < 1.0
        assert round(0.67 * SR) <= len(pcm) <= round(6.69 * SR)
        seen["short"] += len(pcm) < 2 * SR
        seen["weak"] += m["snr_db"] <= 0
        seen["slow"] += m["wpm"] < 10
        seen["fast"] += m["wpm"] > 60
        seen["pace"] += m["pace_changes"]
        seen["hesitations"] += m["hesitations"]
        seen["qrm"] += bool(m["qrm"])
        assert len(m["keys"]) == sum(y != 1 for y in encode_reference(text, extended=True)[1:-1])
        assert text == "".join((" " if k["word_before"] else "") + k["symbol"] for k in m["keys"])
        assert text.strip() == text
        end = 0
        for k in m["keys"]:
            assert CODES[k["symbol"].strip("<>")] == "".join(mark for _, _, mark in k["marks"])
            for a, b, _ in k["marks"]:
                assert end < a < b < len(pcm)
                end = b
    assert min(seen.values()) > 0, seen


def test_repeatable_and_receiver_noise():
    donors = Donors()
    noise = [np.random.default_rng(12).normal(size=SR * 7)]
    pairs = [burst_sender(seed, timings=donors, noise_bank=noise) for seed in range(8)]
    assert any(m["noise_index"] == 0 for _, _, m in pairs)
    for seed, (audio, label, info) in enumerate(pairs):
        x, y, m = burst_sender(seed, timings=donors, noise_bank=noise)
        assert np.array_equal(audio, x)
        assert (label, info) == (y, m)
