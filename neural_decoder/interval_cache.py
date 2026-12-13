"""Pack verified training WAVs sequentially. Never cache unregistered windows."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path

import soundfile as sf


def registered(sources):
    checks = {}
    for _, folder, windows, _ in sources:
        for name, item in windows.items():
            path = folder / "blind" / (name + ".wav")
            if path in checks:
                raise ValueError(f"Duplicate review window {path}")
            checks[path] = item.get("reader_sha256", item["sha256"])
    if not checks:
        raise ValueError("No training windows")
    return dict(sorted(checks.items(), key=lambda entry: entry[0].as_posix()))


def verify(block, path, digest):
    if hashlib.sha256(block).hexdigest() != digest:
        raise ValueError(f"Changed training WAV {path}")


def decode(block, rate):
    signal, sr = sf.read(io.BytesIO(block), dtype="float32")
    if sr != rate or signal.ndim != 1:
        raise ValueError("Expected native-clock mono review WAV")
    signal.setflags(write=False)
    return signal


def build(folder, checks, rate):
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    windows = []
    with (folder / "audio.bin").open("xb") as f:
        for path, code in checks.items():
            block = path.read_bytes()
            verify(block, path, code)
            decode(block, rate)
            digest.update(block)
            f.write(block)
            windows.append([path.as_posix(), len(block), code])
    index = dict(sha256=digest.hexdigest(), windows=windows)
    with (folder / "index.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(index, f, indent=1, sort_keys=True)
        f.write("\n")
    return index["sha256"]


def load_bank(folder, checks, rate):
    index = json.loads((folder / "index.json").read_bytes())
    entries = index["windows"]
    if not checks or [(p, code) for p, _, code in entries] != [
        (p.as_posix(), code) for p, code in checks.items()
    ]:
        raise ValueError("Interval bank differs from current training partition")
    sha = index["sha256"]
    if (
        not isinstance(sha, str)
        or len(sha) != 64
        or any(c not in "0123456789abcdef" for c in sha)
    ):
        raise ValueError("Bad interval bank identifier")
    path = folder / "audio.bin"
    mirror = os.environ.get("CWFORMER_PCM_MIRROR")
    if mirror and (copy := Path(mirror) / (sha + ".bin")).is_file():
        path = copy
    loaded = {}
    digest = hashlib.sha256()
    with path.open("rb", buffering=4 << 20) as f:
        for key, (_, size, code) in zip(checks, entries, strict=True):
            if type(size) is not int or not 0 < size <= 128 << 20:
                raise ValueError(f"Bad size for training window {key}")
            block = f.read(size)
            if len(block) != size:
                raise ValueError(f"Short training WAV {key}")
            verify(block, key, code)
            digest.update(block)
            loaded[key] = decode(block, rate)
        if f.read(1) or digest.hexdigest() != sha:
            raise ValueError("Interval bank length or checksum changed")
    return loaded


if __name__ == "__main__":
    from neural_decoder.continuous_training import RATE, review_sources

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    options = parser.parse_args()
    expected = registered(review_sources(additional=True))
    print(len(expected), build(options.out, expected, RATE))
