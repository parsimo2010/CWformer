from collections import defaultdict

import numpy as np
import pytest

from neural_decoder.field5_audio import MODES, SR, keyed_waveform, rescale_features
from neural_decoder.field_data import Features, encode_reference, mel_config
from neural_decoder.sender_timing import CODES


@pytest.mark.parametrize("wpm", [5, 29, 65])
@pytest.mark.parametrize("mode", MODES)
def test_clock_and_copy(wpm, mode):
    seed = 1958 + wpm + MODES.index(mode)
    first, label, info = keyed_waveform(seed, mode=mode, wpm=wpm)
    second, expected, again = keyed_waveform(seed, mode=mode, wpm=wpm)
    np.testing.assert_array_equal(first, second)
    assert len(first) == round(SR * 6.69)
    assert np.isfinite(first).all() and 0 < np.max(abs(first)) < 1
    assert label == expected and info == again
    assert np.isclose(20 * np.log10(np.max(abs(first))), info["peak_dbfs"], atol=1e-4)
    assert len(info["keys"]) == sum(tok != 1 for tok in encode_reference(label, extended=True))
    text = ""
    end = 0
    for k in info["keys"]:
        text += (" " if k["word_before"] else "") + k["symbol"]
        assert "".join(m[2] for m in k["marks"]) == CODES[k["symbol"].strip("<>")]
        for a, b, _ in k["marks"]:
            assert end < a < b
            end = b
    assert text == label and len(first) - end >= round(SR * 0.32)
    if mode == "weak":
        assert info["snr_db"] <= 5.5


def test_measured_donor_and_recorded_noise():
    class Timing:
        def draw(self, rng):
            return {".": [0.98, 1.11], "-": [3.35], "letter": [3.21], "word": [8.41]}

    bank = [np.random.default_rng(14).standard_normal(60500)]
    support = defaultdict(int)
    for seed in range(8):
        audio, _, meta = keyed_waveform(seed, noise_bank=bank, timings=Timing())
        assert np.isfinite(audio).all()
        support["training_noise"] += meta["noise_index"] == 0
        support["training_sender"] += meta["donor"]
    assert support["training_noise"] and support["training_sender"]


def test_power_domain_augmentation_preserves_floor_and_calibration():
    frontend = Features(mel_config("receiver"))
    x = np.random.default_rng(20).normal(0, 0.075, (4000,)).astype("f")
    y = frontend(x, SR)
    for db in (-40, -15, 0):
        observed = rescale_features(y, db)
        expected = frontend(x * np.float32(10 ** (db / 20)), SR)
        np.testing.assert_allclose(expected, observed, atol=0.0005)
        np.testing.assert_array_equal(observed[:10], y[:10])
