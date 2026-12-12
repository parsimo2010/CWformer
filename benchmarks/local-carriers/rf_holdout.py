"""Acquire new independent receiver sessions and demodulate fixed unbroken audio streams."""

import argparse
import hashlib
import json
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "receiver-views"))
from survey_new_captures import RATE, candidates, choose, sha, tune


def write(path, data):
    path.write_bytes((json.dumps(data, indent=2) + "\n").encode())


def download(root, entry):
    dest = root / "originals" / (entry["id"] + ".wav")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        tmp = dest.with_suffix(".partial")
        request = Request(
            entry["url"], headers={"User-Agent": "CWformer radio research"}
        )
        with urlopen(request, timeout=60) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out, length=1024 * 1024)
        if tmp.stat().st_size != entry["bytes"]:
            raise ValueError("Incomplete published recording: " + entry["id"])
        tmp.replace(dest)
    if dest.stat().st_size != entry["bytes"]:
        raise ValueError("Published file length changed")
    if "md5" in entry:
        with dest.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != entry["md5"]:
                raise ValueError("The Zenodo file checksum does not match")
    return dest


def observe(root, row, src):
    original = sha(src)
    windows = {}
    surveys = []
    with sf.SoundFile(src) as source:
        rate = source.samplerate
        if source.channels != 2 or rate % RATE:
            raise ValueError("Expected stereo I/Q at a multiple of 48 kHz")
        frames = source.frames
        if frames <= rate * 180:
            spans = [(0, frames)]
        else:
            spans = [
                (round(frames * f) - rate * 45, round(frames * f) + rate * 45)
                for f in (0.25, 0.75)
            ]
        for i, j in spans:
            lead = min(i, rate)
            source.seek(i - lead)
            iq = source.read(j - i + lead, dtype="float32")
            z = iq[:, 0] + 1j * iq[:, 1]
            shift = row["survey_shift_hz"]
            if shift:
                z = z * np.exp(-2j * np.pi * shift * np.arange(len(z)) / rate)
            if rate != RATE:
                z = signal.resample_poly(z, 1, rate // RATE)
            guard = round(lead * RATE / rate)
            ranked = candidates(z[guard : guard + 45 * RATE].astype(np.complex64))
            selected = choose(ranked)
            surveys.append(dict(first=i, stop=j, ranked=ranked, selected=selected))
            for r in selected:
                code = f"{original}|{i}|{j}|{shift + r['hz']:.4f}|450"
                name = hashlib.sha256(code.encode()).hexdigest()[:16]
                segment, clipped = tune(z, r["hz"], 450, guard)
                native = root / "audio" / (name + ".wav")
                blind = root / "blind" / native.name
                sf.write(native, segment, RATE, subtype="PCM_16")
                pcm, _ = sf.read(native, dtype="float32")
                sf.write(blind, signal.resample_poly(pcm, 1, 6), 8000, subtype="PCM_16")
                windows[name] = dict(
                    source=row["id"],
                    original_sha256=original,
                    original_start_frame=i,
                    original_end_frame=j,
                    original_offset_hz=r["hz"] + shift,
                    source_rate=rate,
                    path=native.name,
                    channel=0,
                    start=0,
                    end=len(pcm) / RATE,
                    sha256=sha(blind),
                    native_sha256=sha(native),
                    clipped_frames=clipped,
                    selection=r["selection"],
                )
    return (
        dict(
            id=row["id"],
            original_sha256=original,
            frames=frames,
            rate=rate,
            surveys=surveys,
        ),
        windows,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/local-carriers/rf-holdout"))
    args = p.parse_args()
    root = args.out
    entries = json.loads((HERE / "rf-sessions.json").read_bytes())
    for name in ("audio", "blind"):
        (root / name).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        paths = list(pool.map(lambda e: download(root, e), entries))
    surveys, windows = [], {}
    for row, src in zip(entries, paths, strict=True):
        survey, mapping = observe(root, row, src)
        surveys.append(survey)
        windows.update(mapping)
        print(row["id"], len(mapping), survey["original_sha256"], flush=True)
    if len({r["original_sha256"] for r in surveys}) != len(entries):
        raise ValueError("Repeated RF original")
    for name, data in (("survey.json", surveys), ("map.json", windows)):
        dest = root / name
        registered = HERE / ("rf-" + name)
        if registered.exists() and json.loads(registered.read_bytes()) != data:
            raise ValueError(
                "Native RF or demodulated audio differs from the registered inputs"
            )
        if dest.exists() and json.loads(dest.read_bytes()) != data:
            raise ValueError("Previously measured radio evidence changed")
        write(dest, data)


if __name__ == "__main__":
    main()
