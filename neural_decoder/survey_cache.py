"""Pack signed 16-bit training audio for random access from ROCm or CPU workers.

Keep only eligible training examples. The portable ledger records the sealed
review and clip order. Each draw checks the original signed-PCM SHA-256.
"""

import argparse
import hashlib
import json
import os
import wave
from pathlib import Path

import numpy as np
from filelock import FileLock


class Bank:
    def __init__(self, folder, identity, clips):
        meta = json.loads((folder / "index.json").read_bytes())
        if meta["identity"] != identity or meta["clips"] != len(clips) or meta["rate"] != 8000:
            raise ValueError("Cache and training selection differ")
        offsets = np.cumsum([0] + [c.frames for c in clips], dtype=np.int64)
        if (
            int(offsets[-1]) != meta["samples"]
            or (folder / "audio.s16").stat().st_size != int(offsets[-1]) * 2
        ):
            raise ValueError("Cache length changed")
        self.data = np.memmap(folder / "audio.s16", dtype="<i2", mode="r")
        self.offsets = offsets
        self.hash = meta["sha256"]

    def preload(self):
        """Read the train-only file sequentially before shuffled access across a mount."""
        if isinstance(self.data, np.memmap):
            path = Path(self.data.filename)
            mirror = os.environ.get("CWFORMER_PCM_MIRROR")
            if mirror:
                candidate = Path(mirror) / (self.hash + ".s16")
                if candidate.is_file():
                    path = candidate
            if path.stat().st_size != self.data.nbytes:
                raise ValueError("Cache length changed")
            # A single bulk read avoids random page faults across a WSL mount.
            data = np.fromfile(path, dtype="<i2")
            if data.nbytes != self.data.nbytes or hashlib.sha256(data).hexdigest() != self.hash:
                raise ValueError("Cache file hash mismatch")
            data.flags.writeable = False
            self.data = data
        else:
            self.verify()

    def read(self, i, c):
        x = self.data[self.offsets[i] : self.offsets[i + 1]]
        if c.split != "train" or c.frames != len(x) or hashlib.sha256(x).hexdigest() != c.sha:
            raise ValueError("Wrong training PCM at " + str(i))
        return np.asarray(x, dtype="f") / 32768

    def verify(self):
        if hashlib.sha256(self.data).hexdigest() != self.hash:
            raise ValueError("Cache file hash mismatch")


def build(survey, out, reuse=None):
    out.mkdir(exist_ok=True, parents=True)
    clips = [c for _, c, _ in survey.rows]
    with FileLock(str(out / "write.lock"), timeout=0):
        if (out / "index.json").exists():
            bank = Bank(out, survey.identity, clips)
            bank.verify()
            return
        h = hashlib.sha256()
        tmp = out / "audio.partial"
        frames = 0
        with tmp.open("wb") as dst:
            for i, (directory, c, _) in enumerate(survey.rows, 1):
                if c.split != "train":
                    raise ValueError("Training bank cannot contain reserved recordings")
                if reuse and c.sha in reuse:
                    bank, index = reuse[c.sha]
                    a, b = bank.offsets[index : index + 2]
                    data = bank.data[a:b].tobytes()
                else:
                    with wave.open(str(directory / "audio" / (c.id + ".wav")), "rb") as src:
                        if (
                            src.getnchannels(),
                            src.getsampwidth(),
                            src.getframerate(),
                            src.getnframes(),
                        ) != (1, 2, 8000, c.frames):
                            raise ValueError(c.id)
                        data = src.readframes(c.frames)
                if len(data) != c.frames * 2 or hashlib.sha256(data).hexdigest() != c.sha:
                    raise ValueError(c.id)
                h.update(data)
                dst.write(data)
                frames += c.frames
                if i % 5000 == 0:
                    print(i, frames, flush=True)
        tmp.replace(out / "audio.s16")
        meta = dict(
            rate=8000,
            clips=len(clips),
            samples=frames,
            sha256=h.hexdigest(),
            identity=survey.identity,
            by_source=dict(survey.by_source),
            removed=dict(survey.dropped),
        )
        tmp = out / "index.partial"
        tmp.write_bytes((json.dumps(meta, indent=2, sort_keys=True) + "\n").encode())
        tmp.replace(out / "index.json")
        Bank(out, survey.identity, clips).verify()
        print(len(clips), h.hexdigest(), flush=True)


def main():
    from neural_decoder.field5_data import ROOT, SurveyAudio
    from neural_decoder.field_data import catalog

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("surveys", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--withhold", type=Path)
    ap.add_argument(
        "--reuse-mixed", type=Path, help="Prior hdsdr + historical PCM cache without exclusions"
    )
    ap.add_argument("--catalog", type=Path, default=ROOT / "dec06/corpus.json")
    args = ap.parse_args()
    clips, _ = catalog(args.catalog)
    survey = SurveyAudio(
        args.surveys,
        586132,
        (c.sha for c in clips if c.split in {"train", "valid"}),
        withhold=args.withhold,
    )
    survey.plan(0)
    print(len(survey.rows), len(survey.batches), dict(survey.dropped), flush=True)
    reuse = {}
    if args.reuse_mixed:
        original = SurveyAudio(
            [ROOT / "hdsdr", ROOT / "historical"],
            586132,
            (c.sha for c in clips if c.split in {"train", "valid"}),
        )
        original.use_bank(args.reuse_mixed)
        original.bank.verify()
        reuse = {c.sha: (original.bank, i) for i, (_, c, _) in enumerate(original.rows)}
    build(survey, args.out, reuse)


if __name__ == "__main__":
    main()
