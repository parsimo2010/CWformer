"""Check training-only bank selection, exact int16 preservation and per-draw integrity."""

import hashlib
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.survey_cache import Bank, build


def test_bank(tmp_path):
    data = tmp_path / "audio"
    data.mkdir()
    samples = np.array([-32768, -2200, 0, 1, 3072, 32767], dtype="<i2")
    x = samples.tobytes()
    sha = hashlib.sha256(x).hexdigest()
    item = SimpleNamespace(id="a", split="train", frames=len(samples), sha=sha)
    with wave.open(str(data / "a.wav"), "wb") as f:
        f.setparams((1, 2, 8000, len(samples), "NONE", "not compressed"))
        f.writeframes(x)
    survey = SimpleNamespace(rows=[(tmp_path, item, [])], identity=sha, by_source={}, dropped={})
    out = tmp_path / "train"
    build(survey, out)
    build(survey, out)
    bank = Bank(out, sha, [item])
    np.testing.assert_array_equal(bank.read(0, item), samples.astype("f") / 32768)
    bank.preload()
    assert not bank.data.flags.writeable and not isinstance(bank.data, np.memmap)
    np.testing.assert_array_equal(bank.read(0, item), samples.astype("f") / 32768)
    with pytest.raises(ValueError, match="selection"):
        Bank(out, "different", [item])
    item.sha = "x"
    with pytest.raises(ValueError, match="PCM"):
        bank.read(0, item)
    item.sha = sha
    item.split = "valid"
    with pytest.raises(ValueError, match="PCM"):
        bank.read(0, item)
    with pytest.raises(ValueError, match="reserved"):
        build(survey, tmp_path / "reserved")
