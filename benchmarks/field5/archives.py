"""Locate prior original receptions, preserve the confirmed event splits, and prepare finder inputs."""

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))
from neural_decoder.rf_pairs import sha256


def read(path):
    return json.loads((BASE / path).read_bytes())


def events():
    for name in ("contest", "replication"):
        for row in read(f"benchmarks/receiver-views/{name}-sources.json"):
            archive = "contests" if name == "contest" else name
            source = BASE / f"runs/receiver-views/{archive}/originals" / (row["id"] + ".mp3")
            yield archive, row["id"], source, row["sha256"], row.get("split", "test"), row
    for row in read("benchmarks/continuous-field/sources.json"):
        source = BASE / "runs/continuous-field/originals" / row["path"]
        split = {"train": "train", "development": "valid", "confirmation": "test"}[row["split"]]
        yield "conversations", row["id"], source, row["playback_sha256"], split, row
    for row in read("runs/strict-field/sources/render.json"):
        source = BASE / "runs/strict-field/sources" / (row["source"] + ".mp3")
        yield "archive", row["source"], source, row["mp3_sha256"], "test", {}
    locks = read("benchmarks/local-carriers/rf-reference-lock.json")["sources"]
    for row in read("benchmarks/local-carriers/rf-sessions.json"):
        source = BASE / "runs/local-carriers/rf-holdout/originals" / (row["id"] + ".wav")
        yield "quadrature", row["id"], source, locks[row["id"]], "test", row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--finder", type=Path, default=Path.home() / ".codex/skills/find-cw/scripts"
    )
    args = parser.parse_args()
    sys.path.insert(0, str(args.finder))
    from find_cw import identify, store_json

    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    for family, name, path, original, split, event in events():
        if sha256(path) != original:
            raise ValueError("Original changed " + path.name)
        target = args.out / (name + ".wav")
        if family == "quadrature":
            if not target.exists():
                import shutil

                shutil.copyfile(path, target)
            if sha256(target) != original:
                raise ValueError("Quadrature copy changed")
            row = identify(target, "iq", center=event.get("center_hz"))
            row.update(streams=[0])
        else:
            # Decode once. Avoid seeking at MP3 frame boundaries for resampled audio.
            x, rate = sf.read(path, dtype="float32", always_2d=True)
            if not len(x) or not np.isfinite(x).all():
                raise ValueError("Empty or nonfinite playback " + path.name)
            if event and (rate, x.shape[1]) != (event["rate"], event["channels"]):
                raise ValueError("Original clock changed " + path.name)
            # Avoid a date-stamped PEAK chunk. Sample identity is checked separately.
            if not target.exists():
                size = x.nbytes
                width = 4 * x.shape[1]
                with target.open("wb") as output:
                    output.write(
                        struct.pack(
                            "<4sI4s4sIHHIIHH4sI",
                            b"RIFF",
                            size + 36,
                            b"WAVE",
                            b"fmt ",
                            16,
                            3,
                            x.shape[1],
                            rate,
                            width * rate,
                            width,
                            32,
                            b"data",
                            size,
                        )
                    )
                    x.astype("<f4", copy=False).tofile(output)
            audio, clock = sf.read(target, dtype="float32", always_2d=True)
            if clock != rate or not np.array_equal(x, audio):
                raise ValueError("Changed PCM render")
            row = identify(target, "audio")
            same = x.shape[1] == 2 and np.array_equal(x[:, 0], x[:, 1])
            row.update(
                streams=[0] if same else list(range(x.shape[1])),
                identical_stereo=same,
                pcm_sha256=hashlib.sha256(x.astype("<f4", copy=False).tobytes()).hexdigest(),
            )
            if event and len(x) != event["frames"]:
                row["original_reported_frames"] = event["frames"]
            del x, audio
        row.update(
            family=family,
            event=name,
            original_path=path.relative_to(BASE).as_posix(),
            original_sha256=original,
            partition=[[0, row["frames"], split]],
        )
        rows.append(row)
        print(family, name, split, row["frames"], row.get("original_reported_frames"), flush=True)
    if len(rows) != 41 or len({r["original_sha256"] for r in rows}) != len(rows):
        raise ValueError("Unexpected archive inventory")
    store_json(args.out.parent / "external-captures.json", rows)
    print(len(rows), sum(r["frames"] / r["rate"] for r in rows))


if __name__ == "__main__":
    main()
