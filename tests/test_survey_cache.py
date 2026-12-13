"""Check training-only bank selection, exact int16 preservation and per-draw integrity."""

import hashlib
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from neural_decoder.survey_cache import Bank, build


def test_bank(tmp_path, monkeypatch):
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
    monkeypatch.setenv("CWFORMER_PCM_MIRROR", str(tmp_path))
    mirrored = Bank(out, sha, [item])
    mirror = tmp_path / (mirrored.hash + ".s16")
    mirror.write_bytes(x[::-1])
    with pytest.raises(ValueError, match="hash mismatch"):
        mirrored.preload()
    assert isinstance(mirrored.data, np.memmap)
    mirror.write_bytes(x[:1])
    with pytest.raises(ValueError, match="length"):
        mirrored.preload()
    mirror.write_bytes(x)
    mirrored.preload()
    mirrored.preload()
    assert not mirrored.data.flags.writeable and mirrored.data.tobytes() == x
    monkeypatch.delenv("CWFORMER_PCM_MIRROR")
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
