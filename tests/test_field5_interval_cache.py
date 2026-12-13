import hashlib
import json

import numpy as np
import pytest
import soundfile as sf

from neural_decoder.interval_cache import build, load_bank, registered


def setup_bank(tmp_path):
    audio = tmp_path / "blind"
    audio.mkdir()
    entries = {}
    for name in ("b", "a"):
        path = audio / f"{name}.wav"
        sf.write(path, np.arange(91 if name == "a" else 234, dtype=np.int16), 8000)
        entries[name] = dict(
            sha256="different", reader_sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    checks = registered([("band", tmp_path, entries, [])])
    bank = tmp_path / "bank"
    sha = build(bank, checks, 8000)
    return checks, bank, sha


def test_same_audio_including_read_only_mirror(tmp_path, monkeypatch):
    checks, folder, sha = setup_bank(tmp_path)
    assert [k.stem for k in checks] == ["a", "b"]
    for use_mirror in (False, True):
        if use_mirror:
            (folder / "audio.bin").rename(tmp_path / (sha + ".bin"))
            monkeypatch.setenv("CWFORMER_PCM_MIRROR", str(tmp_path))
        loaded = load_bank(folder, checks, 8000)
        for path, signal in loaded.items():
            assert not signal.flags.writeable
            assert np.array_equal(sf.read(path, dtype="float32")[0], signal)


@pytest.mark.parametrize(
    "change", ["oops", "extra", "metadata", "missing", "rate", "checksum", "swap", "truncate"]
)
def test_reject_changed_review(tmp_path, change):
    checks, folder, sha = setup_bank(tmp_path)
    metadata = folder / "index.json"
    index = json.loads(metadata.read_bytes())
    path = folder / "audio.bin"
    data = bytearray(path.read_bytes())
    if change == "swap":
        index["windows"].reverse()
    elif change == "extra":
        data += b"tail"
    elif change == "metadata":
        index["windows"][0][1] = -1
    elif change == "missing":
        checks.pop(next(iter(checks)))
    elif change == "oops":
        data[-1] ^= 1
        index["sha256"] = hashlib.sha256(data).hexdigest()
    elif change == "checksum":
        index["sha256"] = "1" * 64
    elif change == "truncate":
        data.pop()
    path.write_bytes(data)
    metadata.write_text(json.dumps(index))
    with pytest.raises(ValueError):
        load_bank(folder, checks, 48000 if change == "rate" else 8000)


def test_no_unreviewed_wavs(tmp_path):
    checks, folder, sha = setup_bank(tmp_path)
    with pytest.raises(ValueError, match="Changed training"):
        build(tmp_path / "new", dict.fromkeys(checks, "unknown"), 8000)
    with pytest.raises(ValueError, match="Duplicate"):
        registered([("x", tmp_path, {"f": {"sha256": sha}}, [])] * 2)
