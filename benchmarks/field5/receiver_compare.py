"""Replay identical original clips through the three unassisted receivers in 120 ms blocks."""

import argparse
import base64
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from neural_decoder import verified_cw as cw
from neural_decoder.field5_data import ROOT, read
from neural_decoder.field_data import read_clip
from neural_decoder.greedy_receiver import CHUNK_MS, acoustic_model, receive
from neural_decoder.listen_fusion import MorseDecode
from neural_decoder.rf_pairs import sha256
from neural_decoder.select_field5 import old_cohorts, tail_cohorts

V4 = Path("runs/greedy-risk/final/cwformer-field-greedy.pt")
FINAL = ROOT / "final/cwformer-field-greedy.pt"
V4_HASH = "a288eeadf4aaed74e9969eb0107af83085a79d4b897f14328e63329cee7ca023"
MORSE_HASH = "e7f54c701f04bca384f2de9882def423c4434608575421c7c97c71ad1cb8ede3"
SCORES = ROOT / "receivers"
CASES = {
    "confirmation": ("continuous-field/confirmation.json", "runs/continuous-field/originals"),
    "replication": (
        "receiver-views/replication.json",
        "runs/receiver-views/replication/originals",
    ),
    "rf-holdout": ("local-carriers/rf-reference.json", "runs/local-carriers/rf-holdout/audio"),
    "archive": ("greedy-field/archive.json", "runs/strict-field/sources"),
    "published-20m": ("greedy-risk/published-20m.json", "runs/field5/dec06"),
}


def write(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes((json.dumps(data, sort_keys=True, indent=2) + "\n").encode())
    tmp.replace(path)


def tests():
    result = {}
    for key, (f, root) in CASES.items():
        path = Path("benchmarks") / f
        ref = read(path)
        for r in ref["files"]:
            if sha256(Path(root) / r["path"]) != r["sha256"]:
                raise ValueError("Wrong test audio for " + key)
        result[key] = path, ref["cases"], Path(root)
    return result


def verified_release():
    if CHUNK_MS != 120:
        raise ValueError("Receiver chunk size changed")
    tag = sha256(FINAL)
    for name in ("rf", "replication", "confirmation"):
        lock = read(FINAL.parent / "frozen" / (name + "-lock.json"))
        if lock["checkpoint"] != tag:
            raise ValueError("Need a frozen final receiver")
    return tag


def material(phase):
    if phase == "development":
        return old_cohorts() | tail_cohorts(ROOT / "hdsdr")
    verified_release()
    return tests()


def samples(name, items, c):
    manifest, _, audio = items
    if audio is None:
        x = read_clip(manifest.parent, c)
        if name == "minus36":
            x *= np.float32(10 ** (-36 / 20))
        return c.id, x, c.rate
    with sf.SoundFile(audio / c["path"]) as f:
        rate = f.samplerate
        a = round(c["start"] * rate)
        b = round(c["end"] * rate) if c["end"] is not None else f.frames
        if not 0 <= a < b <= f.frames:
            raise ValueError("Invalid original audio bounds")
        f.seek(a)
        x = f.read(b - a, dtype="float32", always_2d=True)[:, c.get("channel", 0)]
        if len(x) != b - a or not np.isfinite(x).all():
            raise ValueError("Missing or invalid samples")
        return c["id"], x, rate


def run_cw(model, x, rate):
    position = 0

    def take(n):
        nonlocal position
        block = x[position : position + n]
        position += len(block)
        return block

    sink = io.StringIO()
    replay = receive(model, take, rate, sink)
    if replay.frames != len(x):
        raise ValueError("Lost input samples")
    return sink.getvalue()


def run_classic(worker, x, rate):
    # The subprocess consumes the full PCM. Its state is fresh only at case boundaries.
    worker.request(start=rate)
    size = round(rate * CHUNK_MS / 1000)
    for i in range(0, len(x), size):
        pcm = x[i : i + size].astype("<f4", copy=False).tobytes()
        worker.request(pcm=base64.b64encode(pcm).decode("ascii"))
    return worker.request(finish=True)


def receiver(key, md):
    if key == "morsedecode":
        code = sha256(md / "morse_decode/core/decoder.mjs")
        if code != MORSE_HASH:
            raise ValueError("Wrong MorseDecode implementation")
        return code, MorseDecode(md), run_classic
    if key == "v4":
        if sha256(V4) != V4_HASH:
            raise ValueError("Wrong prior release")
        return V4_HASH, acoustic_model(V4), run_cw
    return verified_release(), acoustic_model(FINAL), run_cw


def replay(phase, md, key, selected):
    sets = material(phase)
    code, model, decode = receiver(key, md)
    try:
        for name, items in sets.items():
            if selected and name not in selected:
                continue
            output = SCORES / key / (name + ".json")
            refs = cw.identity((k, v) for k, v, _, _ in cw.entries(items[1]))
            meta = dict(
                decoder=key,
                weights=code,
                suite=phase,
                cohort=name,
                reference=refs,
                manifest=sha256(items[0]),
                block_ms=CHUNK_MS,
                method=sha256(Path(__file__)),
            )
            if output.exists():
                saved = read(output)
                if saved["metadata"] != meta or len(saved["predictions"]) != len(items[1]):
                    raise ValueError("Stale comparison cached")
                continue
            predictions = {}
            frames = 0
            seconds = 0.0
            clocks = hashlib.sha256()
            for j, case in enumerate(items[1], 1):
                ident, x, rate = samples(name, items, case)
                frames += len(x)
                seconds += len(x) / rate
                clocks.update(json.dumps([ident, rate, len(x)]).encode())
                clocks.update(x.astype("<f4", copy=False).tobytes())
                predictions[ident] = decode(model, x, rate)
                if j % 100 == 0:
                    print(name, j, len(items[1]), flush=True)
            if len(predictions) != len(items[1]):
                raise ValueError("Duplicate reference ID")
            write(
                output,
                dict(
                    metadata=meta,
                    seconds=seconds,
                    frames=frames,
                    pcm=clocks.hexdigest(),
                    predictions=predictions,
                ),
            )
            print("complete", name, len(predictions), round(seconds, 1), flush=True)
    finally:
        if key == "morsedecode":
            model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("development", "test"))
    p.add_argument("decoder", choices=("morsedecode", "v4", "candidate"))
    p.add_argument("--md", type=Path)
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    if a.decoder == "morsedecode" and not a.md:
        p.error("Provide --md for the specified JavaScript receiver")
    replay(a.suite, a.md, a.decoder, a.only)
