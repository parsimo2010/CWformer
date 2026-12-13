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


def test_donors_share_one_native_training_bank(tmp_path):
    from neural_decoder.donor_cache import Donors

    data = tmp_path / "audio"
    data.mkdir()
    out = tmp_path / "bank"
    x = np.arange(-32, 200, dtype="<i2").tobytes()
    sha = hashlib.sha256(x).hexdigest()

    def clip(name="verified", split="train", rate=8000):
        return SimpleNamespace(
            id=name, split=split, capture="one", rate=rate, sha=sha, frames=len(x) // 2
        )

    train = clip()
    test = clip("test", "test")
    with wave.open(str(data / "verified.wav"), "wb") as f:
        f.setparams((1, 2, 8000, train.frames, "NONE", "not compressed"))
        f.writeframes(x)
    eligible = Donors(tmp_path, [test, train, clip("valid", "valid")])
    assert eligible.by_source == {"one": 1}
    with pytest.raises(ValueError, match="Not a training"):
        eligible.read(train)
    build(eligible, out)
    eligible.load(out)
    one = eligible.read(train)
    expected = np.frombuffer(x, dtype="<i2").astype("f") / 32768
    np.testing.assert_array_equal(one, expected)
    one *= 2
    np.testing.assert_array_equal(eligible.read(train), expected)
    for held_out in (test, clip(split="valid"), clip("unused")):
        with pytest.raises(ValueError, match="Not a training"):
            eligible.read(held_out)
    with pytest.raises(ValueError, match="Donor has changed"):
        eligible.read(clip(rate=48000))
    with pytest.raises(ValueError, match="native 8"):
        Donors(tmp_path, [test, clip(rate=48000)])
    with pytest.raises(ValueError, match="Duplicate"):
        Donors(tmp_path, [train, train])
