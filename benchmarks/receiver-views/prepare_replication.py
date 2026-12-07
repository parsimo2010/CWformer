"""Verify native recordings and reproduce anonymous mono review windows."""

import argparse
import hashlib
import json
import math
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    originals, blind = args.out / "originals", args.out / "blind"
    for directory in (originals, blind):
        directory.mkdir(parents=True, exist_ok=True)
    sources = json.loads(Path(__file__).with_name("replication-sources.json").read_bytes())
    mapping = {}
    for row in sources:
        path = originals / (row["id"] + ".mp3")
        if not path.exists():
            temp = path.with_suffix(".partial")
            request = urllib.request.Request(
                row["url"], headers={"User-Agent": "CWformer acoustic field research"}
            )
            with urllib.request.urlopen(request, timeout=60) as origin, temp.open("wb") as sink:
                shutil.copyfileobj(origin, sink, 1024 * 1024)
            if sha(temp) != row["sha256"]:
                raise ValueError(f"Downloaded recording differs: {row['id']}")
            temp.replace(path)
        if sha(path) != row["sha256"]:
            raise ValueError(f"Original changed: {path}")
        with sf.SoundFile(path) as audio:
            if (audio.samplerate, audio.channels, audio.frames) != (
                row["rate"],
                row["channels"],
                row["frames"],
            ):
                raise ValueError(f"Native format changed: {path}")
            for start, end in row["windows"]:
                first = round(start * audio.samplerate)
                stop = audio.frames if end is None else round(end * audio.samplerate)
                if not 0 <= first < stop <= audio.frames:
                    raise ValueError(f"Unusable sampling window: {row['id']} {start}")
                audio.seek(first)
                native = audio.read(stop - first, always_2d=True, dtype="float32")[:, 0]
                div = math.gcd(8000, audio.samplerate)
                mono = resample_poly(native, 8000 // div, audio.samplerate // div)
                name = hashlib.sha256(f"replication|{row['sha256']}|{first}".encode()).hexdigest()[:12]
                out = blind / (name + ".wav")
                sf.write(out, np.clip(mono, -1, 1), 8000, subtype="PCM_16")
                mapping[name] = {
                    "source": row["id"],
                    "start": start,
                    "end": stop / audio.samplerate,
                    "path": path.name,
                    "channel": 0,
                    "sha256": sha(out),
                }
    (args.out / "map.json").write_bytes((json.dumps(mapping, indent=2) + "\n").encode())
    print(len(mapping), sum(row["end"] - row["start"] for row in mapping.values()), flush=True)


if __name__ == "__main__":
    main()
